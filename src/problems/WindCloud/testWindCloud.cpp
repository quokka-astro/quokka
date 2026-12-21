//==============================================================================
// TwoMomentRad - a radiation transport library for patch-based AMR codes
// Copyright 2020 Benjamin Wibking.
// Released under the MIT license. See LICENSE file included in the GitHub repo.
//==============================================================================
/// \file testWindCloud.cpp
/// \brief Defines a wind-cloud problem with Spitzer thermal conduction.
///
#include "AMReX.H"
#include "AMReX_BLassert.H"
#include "AMReX_MultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParReduce.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_SPACE.H"
#include "AMReX_TagBox.H"
#include "hydro/hydro_system.hpp"
#include "math/interpolate.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <string>

#include "QuokkaSimulation.hpp"
#include "radiation/radiation_system.hpp"
#include "util/BC.hpp"
#include "util/fextract.hpp"
#include "util/richardson.hpp"

/** Wind-cloud problem with thermal conduction, set up to replicate the anisotropic-conduction runs of Brueggen et al. (2023):
Mach 3.5 wind, density contrast chi0 = 1000, Tcloud = 1e4 K and Twind = 1e7 K in pressure balance (constant mu = 0.6,
c_s,wind = 480 km/s), cloud radius 100 pc with a tanh edge (steepness 10) and mean density 1 cm^-3 inside R0. */



using amrex::Real;

constexpr double seconds_in_year = 3.1536e7;

const double Tcloud  = 1.e4; // temperature at the cloud centre
const double chi0 = 1000.0; // cloud-to-wind density contrast, rho_cloud / rho_wind
// The wind temperature is not an input: it is set in problem_main() so that the wind is in pressure balance with the
// cloud centre, P(rho_wind, Twind) = P(rho_cloud, Tcloud). With the constant-mu EOS this is Twind = chi0 * Tcloud = 1e7 K.
AMREX_GPU_MANAGED double Twind = NAN;
AMREX_GPU_MANAGED double Mach = 3.5; // Mach number of the wind; overridden via ParmParse in problem_main()
const double R0 = 100 * C::parsec; // radius of the cloud
// Mean cloud density (n = rho / m_p), averaged over the volume r < R0 of the tanh profile below. The central density
// rho_cloud is set in problem_main() so that this mean comes out exactly.
const double n_cloud_mean = 1.0; // cm^-3
// Smooth cloud edge: rho(r) = rho_wind + (rho_cloud - rho_wind) / 2 * [1 - tanh(steepness * (r / R0 - 1))]
const double cloud_profile_steepness = 10.0;
AMREX_GPU_MANAGED double rho_cloud = NAN; // central cloud density (g/cm^3), set in problem_main()
AMREX_GPU_MANAGED double P_eq = NAN;	  // uniform initial pressure, P(rho_cloud, Tcloud), set in problem_main()
// initial cloud centre (0, 0, z_cloud): at the origin, 4 R0 from the inflow boundary and 8 R0 from the outflow
// boundary, as in FLASH's KHblob (where the cloud starts at y = 0 in a domain y = -4R .. 8R)
const double z_cloud = 0.0;
const double Tracer = 1.; // tracer content per volume

// frame-tracking globals (set inside problem_main() / computeAfterTimestep())
bool do_frame_shift = true;			      // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED Real v_wind = NAN;		      // wind speed (z direction)
AMREX_GPU_MANAGED Real rho_wind = NAN;		      // wind density, rho_cloud / chi0, set in problem_main()
AMREX_GPU_MANAGED Real cloud_crushing_time = NAN;    // t_cc, estimated from R0 and v_wind
AMREX_GPU_MANAGED Real delta_vz = 0;		      // cumulative center-of-mass frame velocity offset

// cloud centroid used by refineGrid() (set in problem_main(), updated in computeAfterTimestep()). As FLASH's KHblob
// sim_blobx / sim_bloby: averages over dense cloud gas (rho >= rho_cloud / 3, |x| <= 3 R0), weighted by tracer mass.
// N.B. never leave blob_x at 0 or NaN: refineGrid() clears all tags with r > 9 blob_x.
AMREX_GPU_MANAGED Real blob_x = NAN; // mass-weighted mean |x| (FLASH sim_blobx; |x| only, as FLASH, even in 3D)
AMREX_GPU_MANAGED Real blob_z = NAN; // mass-weighted mean z, absolute (FLASH sim_bloby)

// Anisotropic conduction runs along the magnetic field, so MHD (and the magnetic field inputs
// windcloud.B_uG and windcloud.field_orientation) is enabled only when conduction is anisotropic.
constexpr bool anisotropic_conduction = true; // set true to test anisotropic conduction along a uniform magnetic field

// magnetic field (set inside problem_main(); only used when anisotropic_conduction == true)
// The field is uniform, oriented either parallel (along z) or perpendicular (along x) to the wind direction. Its strength
// is set either by windcloud.beta (the plasma beta of the wind, beta = P_wind / (B0^2 / 2)), which takes precedence, or
// otherwise by windcloud.B_uG (in microgauss); if both are given, B_uG is ignored. Quokka stores B' = B_Gauss / sqrt(4 pi) (E_mag = B'^2 / 2), so
// B0 = B_uG * 1e-6 / sqrt(4 pi); e.g. 0.1 uG -> B0 = 2.82e-8.
enum class FieldOrientation { parallel, perpendicular };
AMREX_GPU_MANAGED Real B0 = 0.0;						    // field strength, in code units (E_mag = B0^2 / 2); set in problem_main()
AMREX_GPU_MANAGED FieldOrientation field_orientation = FieldOrientation::parallel; // field direction relative to the wind

struct WindCloudProblem {
};

template <> struct quokka::EOS_Traits<WindCloudProblem> {
	static constexpr double gamma = 5./3.;
	// Ideal gas with a constant mean molecular weight mu = 0.6 (fully ionised), as in Brueggen et al. (2023): with it,
	// pressure balance gives Twind = chi0 * Tcloud = 1e7 K exactly and c_s(1e7 K) = 480 km/s.
	static constexpr double mean_molecular_weight = 0.6 * C::m_u;
	// Look the Cloudy cooling rate up at this EOS's (mu = 0.6) temperature, not at the table's own e_int <-> T relation.
	static constexpr bool cooling_uses_hydro_temperature = true;
};

template <> struct HydroSystem_Traits<WindCloudProblem> {
	static constexpr bool reconstruct_eint = false;
};

template <> struct Physics_Traits<WindCloudProblem> : DefaultPhysicsTraits {
	// cell-centred
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_mhd_enabled = anisotropic_conduction;
	static constexpr int numMassScalars = 0;		     // number of mass scalars
	static constexpr int numPassiveScalars = numMassScalars + 2; // cloud tracer + wind tracer
	static constexpr ConductionModel conduction_model = ConductionModel::spitzer; // kappa = prefactor * T^2.5
	static constexpr ConductionGeometry conduction_geometry =
	    anisotropic_conduction ? ConductionGeometry::anisotropic : ConductionGeometry::isotropic; // anisotropic: conduction along/across B
};

// Temperature at which gas of density rho has pressure P, from the EOS (bisection in log T; P increases with
// T at fixed rho). Used for the pressure-balanced initial state.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto TgasForPressure(Real rho, Real P) -> Real
{
	using EOS_t = quokka::EOS<WindCloudProblem>;
	Real lo = std::log(10.0);
	Real hi = std::log(1.0e10);
	for (int iter = 0; iter < 100; ++iter) {
		const Real mid = 0.5 * (lo + hi);
		const Real P_mid = EOS_t::ComputePressure(rho, EOS_t::ComputeEintFromTgas(rho, std::exp(mid)));
		if (P_mid < P) {
			lo = mid;
		} else {
			hi = mid;
		}
		if ((hi - lo) < 1.0e-12) {
			break;
		}
	}
	return std::exp(0.5 * (lo + hi));
}

template <> void QuokkaSimulation<WindCloudProblem>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	// initialize a WindCloud problem using parameters from

	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const dx = grid_elem.dx_;
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const prob_lo = grid_elem.prob_lo_;
	const amrex::Box &indexRange = grid_elem.indexRange_;

	const amrex::Array4<double> &state_cc = grid_elem.array_;
	// loop over the grid and set the initial condition
	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
		const amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
		const amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];

		const double R = std::sqrt((x)*(x) + (y)*(y) + (z-z_cloud)*(z-z_cloud));
		// smooth tanh profile; f = 1 at the cloud centre, 0 far out in the wind
		const amrex::Real f = 0.5 * (1.0 - std::tanh(cloud_profile_steepness * (R / R0 - 1.0)));
		const amrex::Real rho = ::rho_wind + (::rho_cloud - ::rho_wind) * f; // g/cm^3
		// pressure balance everywhere: T(r) such that P(rho(r), T) = P_eq (Tcloud at the centre, Twind in the wind)
		const amrex::Real T = TgasForPressure(rho, ::P_eq);
		const amrex::Real vz = ::v_wind * (1.0 - f); // cloud at rest, wind at v_wind (set in problem_main())
		const amrex::Real cloudTracer = Tracer * f;		// dimensionless concentration, independent of rho
		const amrex::Real windTracer = Tracer * (1.0 - f);
		const amrex::Real Eint = quokka::EOS<WindCloudProblem>::ComputeEintFromTgas(rho, T);
		const amrex::Real Emag = 0.5 * ::B0 * ::B0; // uniform field
		const amrex::Real cs = quokka::EOS<WindCloudProblem>::ComputeSoundSpeed(rho, quokka::EOS<WindCloudProblem>::ComputePressure(rho, Eint));
		/*-------------------------------------------------*/

		for (int n = 0; n < state_cc.nComp(); ++n) {
			state_cc(i, j, k, n) = 0.; // zero fill all components
		}
		if (i == 0 && j == 0 && k == 0) {
			AMREX_DEVICE_PRINTF("Initial conditions at cell (0,0,0): rho = %g, T = %g, Eint = %g, cs = %g, vz = %g\n", rho, T, Eint, cs, vz);
		}
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::x3Momentum_index) = rho * vz;
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::energy_index) = Eint + 0.5 * (rho * vz * vz) + Emag;
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::internalEnergy_index) = Eint;
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::scalar0_index) = rho * cloudTracer; // 1/vol
		state_cc(i, j, k, HydroSystem<WindCloudProblem>::scalar0_index + 1) = rho * windTracer; // 1/vol
	});
}


template <> void QuokkaSimulation<WindCloudProblem>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const quokka::direction dir = grid_elem.dir_;

	// uniform field: along z (the wind direction) if parallel, along x if perpendicular
	const bool is_parallel = (::field_orientation == FieldOrientation::parallel);
	const amrex::Real bx = is_parallel ? 0.0 : ::B0;
	const amrex::Real by = 0.0;
	const amrex::Real bz = is_parallel ? ::B0 : 0.0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		if (dir == quokka::direction::x) {
			state_fc(i, j, k, Physics_Indices<WindCloudProblem>::mhdFirstIndex) = bx;
		} else if (dir == quokka::direction::y) {
			state_fc(i, j, k, Physics_Indices<WindCloudProblem>::mhdFirstIndex) = by;
		} else if (dir == quokka::direction::z) {
			state_fc(i, j, k, Physics_Indices<WindCloudProblem>::mhdFirstIndex) = bz;
		}
	});
}


// Refinement criterion of FLASH 4.3's KHblob (Simulation/SimulationMain/KHblob/gr_markRefineDerefine.F90, called once per
// refinement variable by Grid/GridMain/paramesh/Grid_markRefineDerefine.F90), with FLASH's default thresholds
// (refine_cutoff_1/2, derefine_cutoff_1/2, refine_filter_1/2 in Grid/GridMain/paramesh/Config; flash.par does not set them).
constexpr Real lohner_refine_cutoff = 0.8;   // FLASH refine_cutoff: refine a leaf block where E > this
constexpr Real lohner_derefine_cutoff = 0.2; // FLASH derefine_cutoff: a block may coarsen only if its E and its parent's E are <= this
constexpr Real lohner_filter = 0.01;	     // FLASH refine_filter: ignores small ripples on a large background value
constexpr int lohner_nghost = 2;	     // the estimator reads cells up to 2 away along each axis
// FLASH's KHblob build (object_simp/Flash.h) has NXB = NYB = NZB = 8 cells per block and NGUARD = 4 guard cells. A block's
// error is the maximum over its own cells and the NGUARD - 2 = 2 guard-cell layers around it (inside the domain).
constexpr int flash_block_size = 8;
constexpr int flash_error_halo = 2;

/// \brief Löhner (1987) error estimator E in [0, 1] of component \p n of \p q at cell (i, j, k), as FLASH's
///        gr_markRefineDerefine with uniform cell sizes (where the dx factors cancel):
///          D_d u(c) = u(c + e_d) - u(c - e_d),  E = sqrt( sum_{p,d} [D_d u(c + e_p) - D_d u(c - e_p)]^2 /
///              sum_{p,d} [|D_d u(c + e_p)| + |D_d u(c - e_p)| + filter * (|u| at the 4 points used)]^2 ).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto LohnerError(amrex::Array4<const Real> const &q, int i, int j, int k, int n) -> Real
{
	Real num = 0.0;
	Real den = 0.0;
	for (int p = 0; p < AMREX_SPACEDIM; ++p) {
		const int pi = (p == 0) ? 1 : 0;
		const int pj = (p == 1) ? 1 : 0;
		const int pk = (p == 2) ? 1 : 0;
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			const int di = (d == 0) ? 1 : 0;
			const int dj = (d == 1) ? 1 : 0;
			const int dk = (d == 2) ? 1 : 0;
			// u at c + e_p +- e_d and at c - e_p +- e_d
			const Real u_pp = q(i + pi + di, j + pj + dj, k + pk + dk, n);
			const Real u_pm = q(i + pi - di, j + pj - dj, k + pk - dk, n);
			const Real u_mp = q(i - pi + di, j - pj + dj, k - pk + dk, n);
			const Real u_mm = q(i - pi - di, j - pj - dj, k - pk - dk, n);
			const Real D_plus = u_pp - u_pm;  // D_d u(c + e_p)
			const Real D_minus = u_mp - u_mm; // D_d u(c - e_p)
			num += (D_plus - D_minus) * (D_plus - D_minus);
			const Real den_pd =
			    std::abs(D_plus) + std::abs(D_minus) + lohner_filter * (std::abs(u_pp) + std::abs(u_pm) + std::abs(u_mp) + std::abs(u_mm));
			den += den_pd * den_pd;
		}
	}
	// num > 0 implies den > 0, so den == 0 only for a constant u, where FLASH also returns 0
	return (den > 0.0) ? std::sqrt(num / den) : 0.0;
}

/// \brief Error of each FLASH block of a level, from its cell-centred \p state (with flash_error_halo + lohner_nghost filled
///        ghost cells): max over refinement variables (FLASH refine_var_1 = dens, refine_var_2 = temp) and over the block's
///        cells and the flash_error_halo cells around it that lie inside the domain, as FLASH's error(lb).
///        Returns one cell per block, on the level's BoxArray coarsened by flash_block_size.
auto ComputeBlockError(amrex::MultiFab const &state, amrex::Geometry const &geom) -> amrex::MultiFab
{
	constexpr int ng_err = flash_error_halo;
	constexpr int ng_vars = flash_error_halo + lohner_nghost;
	AMREX_ALWAYS_ASSERT(state.nGrow() >= ng_vars);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.boxArray().coarsenable(flash_block_size),
					 "WindCloud refinement: every grid must be a whole number of 8^3-cell FLASH blocks (amr.blocking_factor = 16).");

	// refinement variables
	constexpr int irho = 0;
	constexpr int itemp = 1;
	amrex::MultiFab vars(state.boxArray(), state.DistributionMap(), 2, ng_vars);
	{
		auto const &cons = state.const_arrays();
		auto const &v = vars.arrays();
		amrex::ParallelFor(vars, amrex::IntVect(ng_vars), [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			const Real rho = cons[bx](i, j, k, HydroSystem<WindCloudProblem>::density_index);
			// auxiliary internal energy, so the MHD (anisotropic) build needs no face-centred B field here
			const Real Eint = cons[bx](i, j, k, HydroSystem<WindCloudProblem>::internalEnergy_index);
			v[bx](i, j, k, irho) = rho;
			v[bx](i, j, k, itemp) = quokka::EOS<WindCloudProblem>::ComputeTgasFromEint(rho, Eint);
		});
	}

	// cell error, including the halo cells
	amrex::MultiFab err(state.boxArray(), state.DistributionMap(), 1, ng_err);
	{
		auto const &v = vars.const_arrays();
		auto const &e = err.arrays();
		amrex::ParallelFor(err, amrex::IntVect(ng_err), [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			e[bx](i, j, k) = amrex::max(LohnerError(v[bx], i, j, k, irho), LohnerError(v[bx], i, j, k, itemp));
		});
	}

	// block maximum
	amrex::BoxArray block_ba = state.boxArray();
	block_ba.coarsen(flash_block_size);
	amrex::MultiFab block_err(block_ba, state.DistributionMap(), 1, 0);
	{
		const auto dlo = amrex::lbound(geom.Domain());
		const auto dhi = amrex::ubound(geom.Domain());
		auto const &e = err.const_arrays();
		auto const &b = block_err.arrays();
		amrex::ParallelFor(block_err, [=] AMREX_GPU_DEVICE(int bx, int bi, int bj, int bk) noexcept {
			constexpr int nb = flash_block_size;
			constexpr int nh = flash_error_halo;
			// FLASH leaves out the halo on sides that are physical boundaries
			const int ilo = amrex::max(bi * nb - nh, dlo.x);
			const int ihi = amrex::min(bi * nb + nb - 1 + nh, dhi.x);
			const int jlo = amrex::max(bj * nb - nh, dlo.y);
			const int jhi = amrex::min(bj * nb + nb - 1 + nh, dhi.y);
			const int klo = amrex::max(bk * nb - nh, dlo.z);
			const int khi = amrex::min(bk * nb + nb - 1 + nh, dhi.z);
			Real emax = 0.0;
			for (int k = klo; k <= khi; ++k) {
				for (int j = jlo; j <= jhi; ++j) {
					for (int i = ilo; i <= ihi; ++i) {
						emax = amrex::max(emax, e[bx](i, j, k));
					}
				}
			}
			b[bx](bi, bj, bk) = emax;
		});
	}
	amrex::Gpu::streamSynchronize(); // vars and err are freed on return
	return block_err;
}

/// \brief Inputs of FLASH KHblob's position rules (gr_markRefineDerefine.F90). Flow along z here (FLASH: y).
struct BlobRegionParams {
	Real R;	      // initial cloud radius (FLASH sim_blobradius)
	Real z_cloud; // initial cloud centre along the flow (FLASH: y = 0)
	Real blob_x;  // mass-weighted mean |x| of dense cloud gas (FLASH sim_blobx)
	Real blob_z;  // mass-weighted mean z of dense cloud gas (FLASH sim_bloby)
	Real time;
	Real t_cc; // FLASH sim_tcc
};

/// \brief FLASH's two position rules that force derefinement of the block centred at (x, y, z) (r = FLASH xdist,
///        z - z_cloud = FLASH ydist): far from the flow axis, or off axis and far up/downstream of both the initial
///        cloud centre and the current centroid.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto ForcedDerefine(Real x, Real y, Real z, BlobRegionParams const &p) -> bool
{
	const Real r = std::sqrt(x * x + y * y);
	const Real dz = z - p.z_cloud;
	const Real dz_blob = z - p.blob_z;
	const bool far_from_axis = (r > 3.0 * p.R) || (r > 9.0 * p.blob_x);
	const bool off_axis_far_along_flow = ((r > p.R) || (r > 3.0 * p.blob_x)) &&
					     (((dz < -3.0 * p.R) && (dz_blob < -3.0 * p.R)) || ((dz > 3.0 * p.R) && (dz_blob > 3.0 * p.R)));
	return far_from_axis || off_axis_far_along_flow;
}

/// \brief FLASH's two position rules that force refinement of the block centred at (x, y, z); they are applied after,
///        and override, ForcedDerefine: around the initial cloud until t_cc, and around the current centroid.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto ForcedRefine(Real x, Real y, Real z, BlobRegionParams const &p) -> bool
{
	const Real r = std::sqrt(x * x + y * y);
	const Real dz = z - p.z_cloud;
	const Real dz_blob = z - p.blob_z;
	const bool initial_cloud = (r < 1.5 * p.R) && (std::abs(dz) < 1.5 * p.R) && (p.time <= p.t_cc);
	const bool current_cloud = (r < p.R) && (std::abs(dz_blob) < p.R);
	return initial_cloud || current_cloud;
}

template <> void QuokkaSimulation<WindCloudProblem>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real time, int /*ngrow*/)
{
	// FLASH KHblob refinement, with the flow along z instead of FLASH's y, and Quokka level lev = FLASH lrefine lev + 1.
	// FLASH decides per 8^3-cell block. With amr.blocking_factor = 16 and refinement ratio 2, AMReX also refines in whole
	// 8^3 blocks of level lev, aligned with the domain as FLASH's are, so each block B of level lev is tagged or cleared
	// as a whole: tagged <=> level lev+1 exists over B after the regrid, i.e. B is a FLASH parent block. Following
	// Grid_markRefineDerefine (refine/derefine/stay start false, then gr_markRefineDerefine for dens, then temp):
	//  - B a leaf (not covered by level lev+1): FLASH refines B if E_B > refine_cutoff for either variable. The position
	//    rules at B's centre then override that: ForcedDerefine clears it, then ForcedRefine sets it.
	//  - B a parent (covered by level lev+1): FLASH removes B's 8 children only if every child C is marked for
	//    derefinement. C is marked if E_C <= derefine_cutoff and E_B <= derefine_cutoff (FLASH's error_par) for both
	//    variables; then ForcedDerefine at C's centre marks it and ForcedRefine at C's centre unmarks it. B's own
	//    position rules do not apply (FLASH clears the flags of non-leaf blocks).
	// Combining the variables this way equals using E = max(E_dens, E_temp), as the cutoffs are the same for both.
	// Differences that remain: a child that has children of its own cannot be derefined in FLASH, which AMReX
	// enforces only for the children it keeps (proper nesting), so AMReX can remove two levels in one regrid where FLASH
	// removes one; and AMReX's proper-nesting buffer (amr.n_proper) differs from PARAMESH's 2:1 level balance.
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nErrorBufVect(lev) == amrex::IntVect(0),
					 "WindCloud: set amr.n_error_buf = 0; the FLASH error halo is applied in refineGrid(), and a tag buffer "
					 "would leak tags into blocks that FLASH's position rules derefine.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE((refRatio(lev) == amrex::IntVect(2)) && (blockingFactor(lev + 1) == amrex::IntVect(2 * flash_block_size)),
					 "WindCloud: FLASH-block refinement needs amr.ref_ratio = 2 and amr.blocking_factor = 16.");

	constexpr int ncomp_cc = Physics_Indices<WindCloudProblem>::nvarTotal_cc;
	constexpr int ng_state = flash_error_halo + lohner_nghost;
	constexpr int nb = flash_block_size;

	// copies, so the lambdas capture values rather than managed-memory globals
	const BlobRegionParams region{.R = R0, .z_cloud = z_cloud, .blob_x = ::blob_x, .blob_z = ::blob_z, .time = time, .t_cc = ::cloud_crushing_time};

	// error of each block B of this level (state_new_cc_'s own ghost cells are not kept current between steps, so fill a copy)
	amrex::MultiFab block_err;
	{
		amrex::MultiFab state(grids[lev], dmap[lev], ncomp_cc, ng_state);
		FillPatch(lev, time, state, 0, ncomp_cc, quokka::centering::cc, quokka::direction::na, FillPatchType::fillpatch_function);
		block_err = ComputeBlockError(state, geom[lev]);
	}

	// For each block B of this level that level lev+1 covers, from its 8 children C (blocks of level lev+1):
	//   comp 0: 1 (B is covered)
	//   comp 1: some child is kept whatever E_B is: ForcedRefine(C), or E_C > derefine_cutoff and not ForcedDerefine(C)
	//   comp 2: some child is kept if E_B > derefine_cutoff: not ForcedDerefine(C)
	amrex::iMultiFab children(block_err.boxArray(), block_err.DistributionMap(), 3, 0);
	children.setVal(0);
	if (lev < finest_level) {
		amrex::MultiFab fine_state(grids[lev + 1], dmap[lev + 1], ncomp_cc, ng_state);
		FillPatch(lev + 1, time, fine_state, 0, ncomp_cc, quokka::centering::cc, quokka::direction::na, FillPatchType::fillpatch_function);
		amrex::MultiFab const child_err = ComputeBlockError(fine_state, geom[lev + 1]);

		// one cell per parent block, on level lev+1's distribution (fine grids are whole parent blocks, by the blocking factor)
		amrex::BoxArray parent_ba = child_err.boxArray();
		parent_ba.coarsen(2);
		amrex::iMultiFab children_fine(parent_ba, child_err.DistributionMap(), 3, 0);
		auto const &ce = child_err.const_arrays();
		auto const &out = children_fine.arrays();
		auto const prob_lo = geom[lev + 1].ProbLoArray();
		auto const dx = geom[lev + 1].CellSizeArray();
		amrex::ParallelFor(children_fine, [=] AMREX_GPU_DEVICE(int bx, int bi, int bj, int bk) noexcept {
			bool kept_always = false;
			bool kept_if_parent_err = false;
			for (int ck = 2 * bk; ck <= 2 * bk + 1; ++ck) {
				for (int cj = 2 * bj; cj <= 2 * bj + 1; ++cj) {
					for (int ci = 2 * bi; ci <= 2 * bi + 1; ++ci) {
						// child block centre
						const Real x = prob_lo[0] + (ci * nb + 0.5 * nb) * dx[0];
						const Real y = prob_lo[1] + (cj * nb + 0.5 * nb) * dx[1];
						const Real z = prob_lo[2] + (ck * nb + 0.5 * nb) * dx[2];
						const bool forced_refine = ForcedRefine(x, y, z, region);
						const bool forced_derefine = ForcedDerefine(x, y, z, region);
						kept_always = kept_always || forced_refine || (!forced_derefine && (ce[bx](ci, cj, ck) > lohner_derefine_cutoff));
						kept_if_parent_err = kept_if_parent_err || !forced_derefine;
					}
				}
			}
			out[bx](bi, bj, bk, 0) = 1;
			out[bx](bi, bj, bk, 1) = kept_always ? 1 : 0;
			out[bx](bi, bj, bk, 2) = kept_if_parent_err ? 1 : 0;
		});
		children.ParallelCopy(children_fine);
	}

	// decision for each block B of this level
	amrex::iMultiFab refine_block(block_err.boxArray(), block_err.DistributionMap(), 1, 0);
	{
		auto const &be = block_err.const_arrays();
		auto const &ch = children.const_arrays();
		auto const &out = refine_block.arrays();
		auto const prob_lo = geom[lev].ProbLoArray();
		auto const dx = geom[lev].CellSizeArray();
		amrex::ParallelFor(refine_block, [=] AMREX_GPU_DEVICE(int bx, int bi, int bj, int bk) noexcept {
			const Real E_B = be[bx](bi, bj, bk);
			bool refine = false;
			if (ch[bx](bi, bj, bk, 0) == 1) {
				// parent: keep the children unless all of them are derefined
				refine = (ch[bx](bi, bj, bk, 1) == 1) || ((E_B > lohner_derefine_cutoff) && (ch[bx](bi, bj, bk, 2) == 1));
			} else {
				// leaf: Löhner test, then the position rules at the block centre
				const Real x = prob_lo[0] + (bi * nb + 0.5 * nb) * dx[0];
				const Real y = prob_lo[1] + (bj * nb + 0.5 * nb) * dx[1];
				const Real z = prob_lo[2] + (bk * nb + 0.5 * nb) * dx[2];
				refine = E_B > lohner_refine_cutoff;
				if (ForcedDerefine(x, y, z, region)) {
					refine = false;
				}
				if (ForcedRefine(x, y, z, region)) {
					refine = true;
				}
			}
			out[bx](bi, bj, bk) = refine ? 1 : 0;
		});
	}

	// tag every cell of each block (the domain starts at index 0, so i / nb is the block index)
	auto const tag = tags.arrays();
	auto const &rb = refine_block.const_arrays();
	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		tag[bx](i, j, k) = (rb[bx](i / nb, j / nb, k / nb) == 1) ? amrex::TagBox::SET : amrex::TagBox::CLEAR;
	});

	// Previous criterion: tag the cloud/wind mixing layer, 0.1 < C < 0.9 with C = scalar0 / rho the cloud fraction.
	// It tags nothing at t = 0 (C is exactly 0 or 1), never tags the cloud core or shocks in pure wind, and never
	// forces coarsening. Kept for comparison; to use it, comment out everything above in this function.
	// auto const tag = tags.arrays();
	// auto const &state = state_new_cc_[lev].const_arrays();
	//
	// const amrex::Real C_lo = 0.1;   // lowest cloud fraction counted as tail
	// const amrex::Real C_hi = 0.9;      // above this = core, don't tag
	//
	// amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
	//     amrex::Real const rho = state[bx](i, j, k, HydroSystem<WindCloudProblem>::density_index);
	//     amrex::Real const C = state[bx](i, j, k, HydroSystem<WindCloudProblem>::scalar0_index) / rho;
	//
	//     if (C > C_lo && C < C_hi) {
	//         tag[bx](i, j, k) = amrex::TagBox::SET;
	//     }
	// });

	// Static refinement: tag all cells with |x| < 2 kpc
	// const amrex::Real x_refine = 2.0e3 * C::parsec;
	// auto const prob_lo = geom[lev].ProbLoArray();
	// auto const dx = geom[lev].CellSizeArray();

	// amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
	// 	const amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
	// 	if (std::abs(x) < x_refine) {
	// 		tag[bx](i, j, k) = amrex::TagBox::SET;
	// 	}
	// });
	amrex::Gpu::streamSynchronize();
}


template <>
void QuokkaSimulation<WindCloudProblem>::ComputeDerivedVar(int /*lev*/, std::string const &dname, amrex::MultiFab &mf, const int ncomp_in,
								   amrex::MultiFab const &state_cc,
								   amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc) const
{
	// compute derived variables and save in 'mf'
	if (dname == "temperature") {
		const int ncomp = ncomp_in;
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			// fill ghost cells too: plotfiles and DiagFramePlane slices are built with ghost cells,
			// and a slice lying on a box face interpolates across into them
			const amrex::Box &indexRange = iter.fabbox();
			auto const &output = mf.array(iter);
			auto const &state = state_cc.const_array(iter);
			std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
			if constexpr (Physics_Traits<WindCloudProblem>::is_mhd_enabled) {
				cons_fc = {AMREX_D_DECL(state_fc[0].const_array(iter), state_fc[1].const_array(iter), state_fc[2].const_array(iter))};
			}
			amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				Real const rho = state(i, j, k, HydroSystem<WindCloudProblem>::density_index);
				// subtracts kinetic and magnetic energy from the total energy
				Real const Eint = HydroSystem<WindCloudProblem>::ComputeInternalEnergy(state, i, j, k, &cons_fc);
				output(i, j, k, ncomp) = quokka::EOS<WindCloudProblem>::ComputeTgasFromEint(rho, Eint);
			});
		}
	}
}

template <> void QuokkaSimulation<WindCloudProblem>::computeAfterTimestep()
{
	const Real dt_coarse = dt_[0];
	const Real time = tNew_[0];

	// perform Galilean transformation (velocity shift to center-of-mass frame)
	// N.B. the wind flows along z here, so we track/shift the z-momentum (cf. testShockCloud.cpp,
	// which tracks x-momentum). t_cc is only used for diagnostics below, not to gate the shift,
	// since (unlike ShockCloud) the wind is already interacting with the cloud from t=0.
	if (::do_frame_shift) {

		// N.B. must weight by the cloud tracer, since the wind also carries momentum!
		// scalar0 is conserved, i.e. scalar0 = rho * C (C = cloud mass fraction), so it is already the cloud
		// mass density. Weight by C (not by scalar0), so that vz_cm is the cloud's true (mass-weighted) centre-of-mass
		// velocity: vz_cm = sum(C * rho * vz) / sum(C * rho) = sum(scalar0 * vz) / sum(scalar0).
		// (Weighting the momentum by scalar0 instead would weight vz by rho^2 C, over-weighting the slow dense core.)
		// Level 0 holds averaged-down data and has uniform cell volume, so no dV factor is needed.
		int const nc = 1; // number of components in temporary MF
		int const ng = 0; // number of ghost cells in temporary MF
		amrex::MultiFab temp_mf(boxArray(0), DistributionMap(0), nc, ng);

		// compute cloud z-momentum: C * (rho vz) = scalar0 * (rho vz) / rho
		amrex::MultiFab::Copy(temp_mf, state_new_cc_[0], HydroSystem<WindCloudProblem>::x3Momentum_index, 0, nc, ng);
		amrex::MultiFab::Multiply(temp_mf, state_new_cc_[0], HydroSystem<WindCloudProblem>::scalar0_index, 0, nc, ng);
		amrex::MultiFab::Divide(temp_mf, state_new_cc_[0], HydroSystem<WindCloudProblem>::density_index, 0, nc, ng);
		const Real zmom = temp_mf.sum(0);

		// compute cloud mass within simulation box: sum of scalar0 (= C * rho)
		const Real cloud_mass = state_new_cc_[0].sum(HydroSystem<WindCloudProblem>::scalar0_index);

		// compute center-of-mass velocity of the cloud
		const Real vz_cm = zmom / cloud_mass;

		// save cumulative position, velocity offsets in simulationMetadata_
		const Real delta_x_prev = simulationMetadata_["delta_x"].as<Real>();
		const Real delta_vz_prev = simulationMetadata_["delta_vz"].as<Real>();
		const Real delta_x = delta_x_prev + dt_coarse * delta_vz_prev;
		const Real delta_vz = delta_vz_prev + vz_cm;
		simulationMetadata_["delta_x"] = delta_x;
		simulationMetadata_["delta_vz"] = delta_vz;
		::delta_vz = delta_vz;

		amrex::Print() << "[Cloud Tracking] Delta z = " << (delta_x / C::parsec) << " pc,"
			       << " Delta vz = " << (delta_vz / 1.0e5) << " km/s,"
			       << " Inflow velocity = " << ((::v_wind - delta_vz) / 1.0e5) << " km/s,"
			       << " t/t_cc = " << (time / ::cloud_crushing_time) << "\n";

		// If we are moving faster than the wind, we should abort the simulation.
		// (otherwise, the boundary conditions become inconsistent.)
		AMREX_ALWAYS_ASSERT(delta_vz < ::v_wind);

		// subtract center-of-mass z-velocity on each level
		// N.B. must update both z-momentum *and* energy!
		for (int lev = 0; lev <= finest_level; ++lev) {
			auto const &mf = state_new_cc_[lev];
			auto const &state = state_new_cc_[lev].arrays();
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
				Real const rho = state[box](i, j, k, HydroSystem<WindCloudProblem>::density_index);
				Real const xmom = state[box](i, j, k, HydroSystem<WindCloudProblem>::x1Momentum_index);
				Real const ymom = state[box](i, j, k, HydroSystem<WindCloudProblem>::x2Momentum_index);
				Real const zmom = state[box](i, j, k, HydroSystem<WindCloudProblem>::x3Momentum_index);
				Real const E = state[box](i, j, k, HydroSystem<WindCloudProblem>::energy_index);
				Real const KE = 0.5 * (xmom * xmom + ymom * ymom + zmom * zmom) / rho;
				Real const Eint = E - KE; // N.B. includes magnetic energy, which the frame shift leaves unchanged
				Real const new_zmom = zmom - rho * vz_cm;
				Real const new_KE = 0.5 * (xmom * xmom + ymom * ymom + new_zmom * new_zmom) / rho;

				state[box](i, j, k, HydroSystem<WindCloudProblem>::x3Momentum_index) = new_zmom;
				state[box](i, j, k, HydroSystem<WindCloudProblem>::energy_index) = Eint + new_KE;
			});
		}
		amrex::Gpu::streamSynchronizeAll();
	}

	// Update the cloud centroid used by refineGrid(), as FLASH KHblob's IO_writeIntegralQuantities.F90 (sim_blobx,
	// sim_bloby), which FLASH calls every step (wr_integrals_freq = 1) before regridding. In the simulation frame, i.e.
	// after this step's frame shift (FLASH's frame shift changes velocities only, as here, so positions are unaffected).
	// Over leaf cells (cells not covered by a finer level) of dense cloud gas, rho >= rho_cloud / 3 and |x| <= 3 R0,
	// weighted by tracer mass scalar0 * dV (FLASH: BLOB mass scalar * dens * dvol). As in FLASH, the cut and the mean
	// use |x| only, even in 3D.
	{
		const Real rho_min = rho_cloud / 3.0;
		const Real x_max = 3.0 * R0;
		std::array<Real, 3> sums = {0.0, 0.0, 0.0};
		for (int lev = 0; lev <= finest_level; ++lev) {
			// 1 where this level holds the finest data, 0 under the next finer level
			amrex::iMultiFab leaf;
			if (lev < finest_level) {
				leaf = amrex::makeFineMask(grids[lev], dmap[lev], grids[lev + 1], refRatio(lev), 1, 0);
			} else {
				leaf.define(grids[lev], dmap[lev], 1, 0);
				leaf.setVal(1);
			}
			auto const &state = state_new_cc_[lev].const_arrays();
			auto const &is_leaf = leaf.const_arrays();
			auto const prob_lo = geom[lev].ProbLoArray();
			auto const dx = geom[lev].CellSizeArray();
			const Real dV = AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
			const amrex::GpuTuple<Real, Real, Real> local_sums = amrex::ParReduce(
			    amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>{}, amrex::TypeList<Real, Real, Real>{},
			    state_new_cc_[lev], amrex::IntVect(0),
			    [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept -> amrex::GpuTuple<Real, Real, Real> {
				    const Real rho = state[box](i, j, k, HydroSystem<WindCloudProblem>::density_index);
				    const Real x = prob_lo[0] + (i + 0.5) * dx[0];
				    if ((is_leaf[box](i, j, k) == 0) || (rho < rho_min) || (std::abs(x) > x_max)) {
					    return {0.0, 0.0, 0.0};
				    }
				    const Real z = prob_lo[2] + (k + 0.5) * dx[2];
				    const Real w = state[box](i, j, k, HydroSystem<WindCloudProblem>::scalar0_index) * dV;
				    return {w, w * std::abs(x), w * z};
			    });
			sums[0] += amrex::get<0>(local_sums);
			sums[1] += amrex::get<1>(local_sums);
			sums[2] += amrex::get<2>(local_sums);
		}
		amrex::ParallelDescriptor::ReduceRealSum(sums.data(), static_cast<int>(sums.size()));

		// no dense cloud gas left: keep the previous centroid
		if (sums[0] > 0.0) {
			::blob_x = sums[1] / sums[0];
			::blob_z = sums[2] / sums[0];
		}
		simulationMetadata_["blob_x"] = ::blob_x;
		simulationMetadata_["blob_z"] = ::blob_z;

		amrex::Print() << "[Cloud Tracking] blob_x / R0 = " << (::blob_x / R0) << ", (blob_z - z_cloud) / R0 = " << ((::blob_z - z_cloud) / R0)
			       << (sums[0] > 0.0 ? "" : " (no gas above rho_cloud / 3; kept previous values)") << "\n";
	}
}


// Implement User-defined diode BC
template <>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<WindCloudProblem>::setCustomBoundaryConditions(const amrex::IntVect &iv, amrex::Array4<Real> const &consVar, int /*dcomp*/, int /*numcomp*/,
                             amrex::GeometryData const &geom, const Real /*time*/, const amrex::BCRec * /*bcr*/, int /*bcomp*/,
                             int /*orig_comp*/)
{
    auto [i, j, k] = iv.dim3();
    amrex::Box const &box = geom.Domain();
    const auto &domain_lo = box.loVect3d();
    const int klo = domain_lo[2];

    // This is called only for the ext_dir boundaries: z-lo (inflow) and z-hi (MHD diode outflow); x and y are foextrap.
    // z-hi: diode outflow (outflow extrapolated, inflow reflected). setDiodeBCHi<2> only writes ghost cells above the
    // domain; the face-centred field and the ghost total energy there are then made consistent by applyMHDDiodeBC
    // (isMHDDiodeBoundary below).
    setDiodeBCHi<2>(iv, consVar, geom);

    // z-lo: wind inflow
    if (k >= klo) {
        return;
    }
    double rho_edge = NAN;
    double x1Mom_edge = NAN;
    double x2Mom_edge = NAN;
    double x3Mom_edge = NAN;
    double etot_edge = NAN;
    double eint_edge = NAN;

    // N.B. subtract the accumulated center-of-mass frame velocity offset (::delta_vz), so the
    // injected wind stays consistent with the shifted frame (cf. testShockCloud.cpp's use of ::delta_vx).
    rho_edge = ::rho_wind; // g/cm^3, rho_cloud / chi0 (set in problem_main())
    const double vz_edge = ::v_wind - ::delta_vz;
    x3Mom_edge = rho_edge * vz_edge;
    eint_edge = quokka::EOS<WindCloudProblem>::ComputeEintFromTgas(rho_edge, Twind);
    etot_edge = eint_edge + 0.5 * (x3Mom_edge * x3Mom_edge) / rho_edge + 0.5 * ::B0 * ::B0; // uniform field
    
    consVar(i, j, k, HydroSystem<WindCloudProblem>::density_index) = rho_edge;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::x1Momentum_index) = 0.0;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::x2Momentum_index) = 0.0;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::x3Momentum_index) = x3Mom_edge;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::energy_index) = etot_edge;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::internalEnergy_index) = eint_edge;
    consVar(i, j, k, HydroSystem<WindCloudProblem>::scalar0_index) = 0.0; // wind boundary carries no cloud tracer
    consVar(i, j, k, HydroSystem<WindCloudProblem>::scalar0_index + 1) = rho_edge * Tracer; // wind boundary carries wind tracer
}

// MHD diode at z-hi (dir 2, side 1): applyMHDDiodeBC fills the ghost face-centred field there with div B = 0 and corrects the
// ghost total energy so the ghost pressure equals its source cell's (plain foextrap does neither for MHD). Only used when MHD is
// enabled (anisotropic_conduction == true).
template <> auto AMRSimulation<WindCloudProblem>::isMHDDiodeBoundary(int dir, int side) -> bool { return dir == 2 && side == 1; }


// Magnetic field BC: the uniform field B0 (along z if parallel, along x if perpendicular) is held fixed on the inflow
// (z-lo) boundary; every other boundary is outflow (foextrap, set in problem_main()).
// setConstantDirichletBCFaceVarLo<2, dir, 3> picks the right faces: for z-faces (the normal component) it sets the
// domain face k = klo and the ghost faces below it, and for x- and y-faces (tangential components) the ghost faces
// k < klo. The value for each face direction is {Bx, By, Bz}.
template <>
template <quokka::direction dir>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<WindCloudProblem>::setCustomBoundaryConditionsFaceVar(const amrex::IntVect &iv, amrex::Array4<Real> const &consVar_fc, int /*dcomp*/,
								     int /*numcomp*/, amrex::GeometryData const &geom, const Real /*time*/,
								     const amrex::BCRec * /*bcr*/, int /*bcomp*/, int /*orig_comp*/)
{
	const bool is_parallel = (::field_orientation == FieldOrientation::parallel);
	const amrex::GpuArray<Real, 3> B_inflow = {is_parallel ? 0.0 : ::B0, 0.0, is_parallel ? ::B0 : 0.0};
	setConstantDirichletBCFaceVarLo<2, dir, 3>(iv, consVar_fc, geom, B_inflow);
}


auto problem_main() -> int
{
	// read problem-specific parameters
	amrex::ParmParse const pp("windcloud");
	pp.query("mach", ::Mach);

	// magnetic field: strength set by the wind's plasma beta (windcloud.beta, primary) or else by windcloud.B_uG
	// (microgauss), and orientation relative to the wind ("parallel" or "perpendicular")
	// (only read for anisotropic conduction, which needs MHD)
	std::string field_orientation;
	Real B_uG = NAN;
	Real beta = NAN;
	const bool use_beta = pp.contains("beta");
	if constexpr (anisotropic_conduction) {
		if (use_beta) {
			// beta needs P_wind, so B0 is computed below once the wind state is known (before setInitialConditions())
			pp.get("beta", beta);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(beta > 0.0, "windcloud.beta must be > 0.");
			if (pp.contains("B_uG")) {
				amrex::Print() << "WARNING: windcloud.beta is set, so windcloud.B_uG is ignored; the field strength is set from beta."
					       << std::endl;
			}
		} else {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(pp.contains("B_uG"), "set windcloud.beta (preferred) or windcloud.B_uG for the magnetic field strength.");
			pp.get("B_uG", B_uG);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(B_uG > 0.0, "windcloud.B_uG must be > 0.");
			::B0 = B_uG * 1.0e-6 / std::sqrt(4.0 * M_PI); // Gauss -> code units (B' = B / sqrt(4 pi))
		}
		pp.get("field_orientation", field_orientation);
		if (field_orientation == "parallel") {
			::field_orientation = FieldOrientation::parallel;
		} else if (field_orientation == "perpendicular") {
			::field_orientation = FieldOrientation::perpendicular;
		} else {
			amrex::Abort("windcloud.field_orientation must be \"parallel\" or \"perpendicular\".");
		}
	} else {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!use_beta && !pp.contains("B_uG") && !pp.contains("field_orientation"),
						 "windcloud.beta / windcloud.B_uG / windcloud.field_orientation are set, but conduction is isotropic (no magnetic field). "
						 "Set anisotropic_conduction = true in testWindCloud.cpp to use them.");
	}

	// do frame shifting to follow cloud center-of-mass?
	amrex::ParmParse const pp_global; // top-level, unprefixed
	int do_frame_shift = 1;
	pp_global.query("do_frame_shift", do_frame_shift);
	::do_frame_shift = do_frame_shift == 1;

	// boundary conditions
	constexpr int ncomp_cc = Physics_Indices<WindCloudProblem>::nvarTotal_cc;
	amrex::Vector<amrex::BCRec> BCs_cc(ncomp_cc);

	for (int n = 0; n < ncomp_cc; ++n) {
	for (int i = 0; i < AMREX_SPACEDIM; ++i) {
		// diode boundary conditions
		if (i == 2) {
			BCs_cc[n].setLo(i, amrex::BCType::ext_dir); // inflow
			BCs_cc[n].setHi(i, amrex::BCType::ext_dir); // diode outflow (setDiodeBCHi<2> in setCustomBoundaryConditions)
		} else {
			BCs_cc[n].setLo(i, amrex::BCType::foextrap); // outflow
			BCs_cc[n].setHi(i, amrex::BCType::foextrap); // outflow
		}
	}
	} 

	// face-centred (magnetic field) boundary conditions, same as the gas; empty when MHD is disabled.
	// z-lo: inflow, B fixed at the uniform wind field (setCustomBoundaryConditionsFaceVar); elsewhere: outflow.
	constexpr int ncomp_fc = Physics_Indices<WindCloudProblem>::nvarTotal_fc;
	amrex::Vector<amrex::BCRec> BCs_fc(ncomp_fc);
	for (int n = 0; n < ncomp_fc; ++n) {
		for (int i = 0; i < AMREX_SPACEDIM; ++i) {
			if (i == 2) {
				BCs_fc[n].setLo(i, amrex::BCType::ext_dir); // inflow
				BCs_fc[n].setHi(i, amrex::BCType::foextrap); // placeholder, overwritten by applyMHDDiodeBC (MHD diode)
			} else {
				BCs_fc[n].setLo(i, amrex::BCType::foextrap);
				BCs_fc[n].setHi(i, amrex::BCType::foextrap);
			}
		}
	}

	// Problem initialization
	QuokkaSimulation<WindCloudProblem> sim(BCs_cc, BCs_fc);

	// Wind density and speed from the EOS that is evolved (ideal gas, mu = 0.6).
	// Cloud and wind densities: central density from the mean density inside R0, rho = rho_cloud * [1/chi0 + (1 - 1/chi0) f],
	// so <rho>(r < R0) = rho_cloud * [1/chi0 + (1 - 1/chi0) <f>], with <f> = 3 int_0^1 f(x) x^2 dx (Simpson's rule).
	{
		const int nseg = 20000; // even
		Real sum = 0.0;
		for (int n = 0; n <= nseg; ++n) {
			const Real xr = static_cast<Real>(n) / nseg;
			const Real w = (n == 0 || n == nseg) ? 1.0 : ((n % 2 == 1) ? 4.0 : 2.0);
			sum += w * 0.5 * (1.0 - std::tanh(cloud_profile_steepness * (xr - 1.0))) * xr * xr;
		}
		const Real f_mean = 3.0 * sum / (3.0 * nseg);
		::rho_cloud = n_cloud_mean * C::m_p / (1.0 / chi0 + (1.0 - 1.0 / chi0) * f_mean);
		amrex::Print() << "rho_cloud (centre) = " << ::rho_cloud << " g/cm^3 (n = " << (::rho_cloud / C::m_p) << " cm^-3; mean n inside R0 = "
			       << n_cloud_mean << " cm^-3, <f> = " << f_mean << "), tanh steepness = " << cloud_profile_steepness << std::endl;
	}
	::rho_wind = ::rho_cloud / chi0;

	// Pressure balance: the whole initial state has the cloud-centre pressure P_eq; the wind temperature follows from it.
	using EOS_t = quokka::EOS<WindCloudProblem>;
	auto pressure_at = [](Real rho, Real T) { return EOS_t::ComputePressure(rho, EOS_t::ComputeEintFromTgas(rho, T)); };
	const Real P_cloud = pressure_at(::rho_cloud, Tcloud);
	::P_eq = P_cloud;
	::Twind = TgasForPressure(::rho_wind, P_cloud);
	amrex::Print() << "Twind = " << ::Twind << " K (pressure balance with the cloud centre)" << std::endl;
	const Real rho_wind = ::rho_wind;
	const Real Eint_wind = EOS_t::ComputeEintFromTgas(rho_wind, Twind);
	const Real P_wind = EOS_t::ComputePressure(rho_wind, Eint_wind);
	const Real cs_wind = EOS_t::ComputeSoundSpeed(rho_wind, P_wind);
	::v_wind = ::Mach * cs_wind;
	// effective mean molecular weights implied by the table (P = rho k T / (mu m_u))
	const Real mu_cloud = rho_cloud * C::k_B * Tcloud / (P_cloud * C::m_u);
	const Real mu_wind = rho_wind * C::k_B * Twind / (P_wind * C::m_u);
	amrex::Print() << "mu_cloud = " << mu_cloud << ", mu_wind = " << mu_wind << std::endl;
	amrex::Print() << "P_cloud = " << P_cloud << ", P_wind = " << P_wind << " erg/cm^3 (P_wind/P_cloud = " << (P_wind / P_cloud) << ")"
		       << std::endl;
	amrex::Print() << "rho_wind = " << rho_wind << " g/cm^3" << std::endl;
	amrex::Print() << "cs_wind = " << (cs_wind / 1.0e5) << " km/s" << std::endl;
	amrex::Print() << "v_wind = " << (::v_wind / 1.0e5) << " km/s" << std::endl;

	// field strength from the wind's plasma beta, if given: beta = P_wind / (B0^2 / 2) -> B0 = sqrt(2 P_wind / beta)
	// then report the field and the resulting plasma beta of the wind
	if constexpr (anisotropic_conduction) {
		if (use_beta) {
			::B0 = std::sqrt(2.0 * P_wind / beta);
			B_uG = ::B0 * std::sqrt(4.0 * M_PI) * 1.0e6; // code units -> microgauss
		}
		amrex::Print() << "B = " << B_uG << " uG = " << ::B0 << " (code units), " << field_orientation
			       << " to the wind; plasma beta of the wind = " << (P_wind / (0.5 * ::B0 * ::B0)) << std::endl;
	} else {
		amrex::Print() << "no magnetic field (isotropic conduction)" << std::endl;
	}

	// estimate cloud-crushing time: t_cc = sqrt(chi) * R_cloud / v_wind, chi = rho_cloud / rho_wind
	const Real chi = rho_cloud / rho_wind;
	::cloud_crushing_time = std::sqrt(chi) * R0 / ::v_wind;
	amrex::Print() << "chi = " << chi << std::endl;
	amrex::Print() << "t_cc = " << (::cloud_crushing_time / (1.0e6 * seconds_in_year)) << " Myr" << std::endl;

	// set metadata used by computeAfterTimestep() for center-of-mass frame tracking
	sim.simulationMetadata_["delta_x"] = static_cast<Real>(0.0);
	sim.simulationMetadata_["delta_vz"] = static_cast<Real>(0.0);
	sim.simulationMetadata_["t_cc"] = ::cloud_crushing_time;

	// cloud centroid for refineGrid(); must be set before the initial grid is built (by setInitialConditions()).
	// Uniform sphere: mean |x| = 3 R0 / 8, mean z = z_cloud. These are the values FLASH computes from the initial
	// state (IO_outputInitial) and uses from its first regrid on; FLASH's initial refinement itself runs with
	// sim_blobx, sim_bloby never set (in practice 0), which clears all Löhner refinement outside the forced-refine
	// regions, so FLASH's initial grid can be slightly smaller than this one around the cloud edge.
	::blob_x = 3.0 * R0 / 8.0;
	::blob_z = z_cloud;
	sim.simulationMetadata_["blob_x"] = ::blob_x;
	sim.simulationMetadata_["blob_z"] = ::blob_z;

	// initialize
	sim.setInitialConditions();

	// On restart, setInitialConditions() has read the checkpoint's metadata: restore the globals that the boundary
	// conditions and refineGrid() use from it (on a fresh start this leaves them unchanged).
	::delta_vz = sim.simulationMetadata_["delta_vz"].as<Real>();
	::blob_x = sim.simulationMetadata_["blob_x"].as<Real>();
	::blob_z = sim.simulationMetadata_["blob_z"].as<Real>();

	// evolve
	sim.evolve();

	// Cleanup and exit
	amrex::Print() << "Finished." << '\n';
	return 0;
}
