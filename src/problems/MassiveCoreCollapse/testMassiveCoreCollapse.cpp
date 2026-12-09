// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testMassiveCoreCollapse.cpp
/// \brief Collapse of a rotating, laminar massive pre-stellar core with radiating star particles: the setup of run
/// LamFLD of Rosen et al. (2016, MNRAS 463, 2553), with implicit grey flux-limited diffusion (FLD) radiation.
///
/// A core of mass M_c and radius R_c with density rho ~ r^-k_rho, temperature T_c and solid-body rotation is in
/// pressure equilibrium with a hot ambient medium of 1/100 of the density at the core edge. Star particles form in
/// Jeans-unstable cells on the finest level, accrete, and follow the ORION2 protostellar model (Offner et al. 2009);
/// their luminosity is added to the radiation energy around them. The opacities are the Rosseland and Planck means
/// of Semenov et al. (2003). The radiation is solved implicitly over the whole AMR hierarchy each step, with the
/// Levermore-Pomraning flux limiter, the O(v/c) terms (radiation enthalpy advection, work, and radiation force), and a
/// Marshak boundary condition with a blackbody bath of temperature core.radiation_temperature on every face.
///
/// Differences from run LamFLD (and from the FLD of ORION2, src/Radiation/RadLevel.cpp, as its massive-core problems
/// set it up):
/// - the opacity is carried by a passive-scalar tracer of the core (dusty) gas, as ORION2's radiation.tracer, so the
///   ambient medium is transparent while core gas evacuated by radiation pressure keeps its opacity;
/// - no line cooling of gas above the dust sublimation temperature, and no sink particle merging;
/// - all AMR levels advance with the same time step, and the radiation is one implicit solve over the composite
///   hierarchy, where ORION2 subcycles and solves level by level with coarse/fine synchronization solves;
/// - the radiation, the gas-radiation exchange, and the O(v/c) terms are one Newton-Krylov solve to a residual of
///   fld.nonlinear_tolerance (1e-6). ORION2 iterates a linear diffusion solve and a cellwise gas energy update
///   (Picard) to a relative change of 1e-2, and applies the radiation force and enthalpy advection explicitly after
///   the implicit solve;
/// - the Planck and Rosseland means are interpolated in the opacity table at each Newton iterate's temperature
///   (with their derivatives in the Jacobian); ORION2 evaluates them at the temperature of the start of the step;
/// - the flux limiter's R is lagged from the start of the step; ORION2 recomputes it from the current radiation energy in
///   every iteration;
/// - the diffusion coefficient on a face is the harmonic mean of the cells' Levermore-Pomraning lambda(R)/sigma; ORION2
///   uses a face opacity between the harmonic and arithmetic means and floored at 4/(3 dx);
/// - the Rosseland mean free path is at most the box size (fld.min_optical_depth = 1); ORION2 floors the Rosseland
///   opacity at 1.62e-20 cm^-1 (a mean free path of about 20 pc).

#include <algorithm>
#include <cmath>
#include <map>
#include <string>

#include "AMReX.H"
#include "AMReX_Array4.H"
#include "AMReX_BCRec.H"
#include "AMReX_BC_TYPES.H"
#include "AMReX_Box.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_MFIter.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_TagBox.H"
#include "AMReX_Vector.H"

#include "QuokkaSimulation.hpp"
#include "SimulationData.hpp"
#include "hydro/EOS.hpp"
#include "hydro/hydro_system.hpp"
#include "particles/deuterium_stellar_model.hpp"
#include "particles/particle_types.hpp"
#include "particles/star_particle_indices.H"
#include "radiation/radiation_system.hpp"
#include "util/BC.hpp"
#include "util/DataTable.hpp"
#include "util/fundamental_constants.hpp"
#include "util/time_units.hpp"

struct CoreCollapse {};

constexpr double gamma_gas = 5. / 3.;
constexpr double mu_gas = 2.33 * C::m_p; // mean mass per particle of molecular gas of solar composition

constexpr int opacity_rosseland_idx = 0; // outputs of the opacity table
constexpr int opacity_planck_idx = 1;

// Used inside GPU kernels by the opacity and boundary functions, which are static and cannot read userData_.
AMREX_GPU_MANAGED quokka::DataTableGpuConst<2, 2> g_opacity_table{}; // NOLINT

template <> struct quokka::EOS_Traits<CoreCollapse> {
	static constexpr double mean_molecular_weight = mu_gas;
	static constexpr double gamma = gamma_gas;
};

template <> struct HydroSystem_Traits<CoreCollapse> {
	static constexpr bool reconstruct_eint = true;
};

template <> struct Physics_Traits<CoreCollapse> : DefaultPhysicsTraits {
	// cell-centred
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_radiation_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr int nGroups = 1; // grey radiation
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
	// one passive scalar: the core (dusty) gas tracer, rho X with X = 1 in the core and 0 in the ambient medium
	static constexpr int numMassScalars = 0;
	static constexpr int numPassiveScalars = 1;
};

template <> struct RadSystem_Traits<CoreCollapse> {
	static constexpr bool use_fld = true; // implicit flux-limited diffusion
	static constexpr double c_hat_over_c = 1.0;
	static constexpr double Erad_floor = C::a_rad * 1.0; // radiation energy density of a 1 K blackbody
	static constexpr int beta_order = 1;
};

template <> struct Particle_Traits<CoreCollapse> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::Star;
	using stellar_model = quokka::Orion2StellarModel;
};

template <> struct SimulationData<CoreCollapse> {
	// core
	amrex::Real mass = 150.0 * C::M_solar;	     // core mass M_c [g]
	amrex::Real radius = 0.1 * C::parsec;	     // core radius R_c [cm]
	amrex::Real temperature = 20.0;		     // core temperature T_c [K]
	amrex::Real density_exponent = 1.5;	     // k_rho of rho ~ r^-k_rho
	amrex::Real rotational_energy_ratio = 0.04;  // E_rot / |E_grav|
	amrex::Real ambient_density_contrast = 0.01; // ambient density / density at the core edge
	amrex::Real radiation_temperature = 20.0;    // temperature of the initial and boundary radiation field [K]
	// refinement
	amrex::Real jeans_number = 0.125;		 // maximum cell size in Jeans lengths (Truelove et al. 1997)
	amrex::Real radiation_gradient_threshold = 0.15; // maximum relative change of the radiation energy across a cell
	// derived
	amrex::Real center_offset = NAN;    // position of the core centre relative to the centre of the box, in x, y and z [cm]
	amrex::Real edge_density = NAN;	    // density at the core edge [g cm^-3]
	amrex::Real angular_velocity = NAN; // of the solid-body rotation about the z axis [s^-1]

	quokka::DataTable<2, 2> opacity_table; // (density, temperature) -> (Rosseland mean, Planck mean) [cm^2 g^-1]
};

/// Mean opacity of Semenov et al. (2003) in cm^2 per gram of dusty gas. Densities and temperatures outside the table
/// are clamped to its edges. The table is interpolated linearly in log(rho) and with a monotone cubic (C1) in log(T):
/// across dust sublimation the FLD Newton iteration stalls at the kinks a linear interpolant has at the table's
/// temperatures. In the FLD solver it is weighted by the core-gas fraction (ComputeOpacityWeight).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto tableOpacity(const double rho, const double Tgas, const int output_idx) -> amrex::Real
{
	amrex::Real unused = 0.0;
	return g_opacity_table.interpolate_single_smooth({rho, Tgas}, 1, output_idx, unused);
}

/// The fraction of the gas that carries the opacity: the mass fraction of the core-gas tracer, clamped to [0, 1]. The
/// ambient medium (X = 0) is transparent; core gas keeps its opacity however much radiation pressure evacuates it.
template <>
AMREX_GPU_HOST_DEVICE auto RadSystem<CoreCollapse>::ComputeOpacityWeight(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> amrex::Real
{
	const amrex::Real rho = cons(i, j, k, HydroSystem<CoreCollapse>::density_index);
	const amrex::Real X = cons(i, j, k, HydroSystem<CoreCollapse>::scalar0_index) / rho;
	return amrex::Clamp(X, 0.0, 1.0);
}

template <> AMREX_GPU_HOST_DEVICE auto RadSystem<CoreCollapse>::ComputePlanckOpacity(const double rho, const double Tgas) -> amrex::Real
{
	return tableOpacity(rho, Tgas, opacity_planck_idx);
}

template <> AMREX_GPU_HOST_DEVICE auto RadSystem<CoreCollapse>::ComputeEnergyMeanOpacity(const double rho, const double Tgas) -> amrex::Real
{
	return tableOpacity(rho, Tgas, opacity_planck_idx);
}

template <> AMREX_GPU_HOST_DEVICE auto RadSystem<CoreCollapse>::ComputeFluxMeanOpacity(const double rho, const double Tgas) -> amrex::Real
{
	return tableOpacity(rho, Tgas, opacity_rosseland_idx);
}

template <> void QuokkaSimulation<CoreCollapse>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = grid_elem.prob_hi_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;

	const amrex::Real R_c = userData_.radius;
	const amrex::Real T_c = userData_.temperature;
	const amrex::Real k_rho = userData_.density_exponent;
	const amrex::Real rho_edge = userData_.edge_density;
	const amrex::Real offset = userData_.center_offset;
	const amrex::Real Omega = userData_.angular_velocity;
	const amrex::Real rho_ambient = userData_.ambient_density_contrast * rho_edge;
	const amrex::Real T_ambient = T_c / userData_.ambient_density_contrast; // pressure equilibrium at the core edge
	const amrex::Real Erad = C::a_rad * std::pow(userData_.radiation_temperature, 4);

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
		// position relative to the core centre
		const amrex::Real x = prob_lo[0] + (i + static_cast<amrex::Real>(0.5)) * dx[0] - 0.5 * (prob_lo[0] + prob_hi[0]) - offset;
		const amrex::Real y = prob_lo[1] + (j + static_cast<amrex::Real>(0.5)) * dx[1] - 0.5 * (prob_lo[1] + prob_hi[1]) - offset;
		const amrex::Real z = prob_lo[2] + (k + static_cast<amrex::Real>(0.5)) * dx[2] - 0.5 * (prob_lo[2] + prob_hi[2]) - offset;
		// the density diverges at the centre: use the density at half a cell from it
		const amrex::Real r = std::max(std::sqrt(x * x + y * y + z * z), 0.5 * dx[0]);

		amrex::Real rho = rho_ambient;
		amrex::Real Tgas = T_ambient;
		amrex::Real vx = 0.0;
		amrex::Real vy = 0.0;
		amrex::Real X = 0.0; // core-gas fraction
		if (r < R_c) {
			X = 1.0;
			rho = rho_edge * std::pow(r / R_c, -k_rho);
			Tgas = T_c;
			vx = -Omega * y;
			vy = Omega * x;
		}
		const amrex::Real Eint = quokka::EOS<CoreCollapse>::ComputeEintFromTgas(rho, Tgas);

		state_cc(i, j, k, RadSystem<CoreCollapse>::gasDensity_index) = rho;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x1GasMomentum_index) = rho * vx;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x2GasMomentum_index) = rho * vy;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x3GasMomentum_index) = 0.0;
		state_cc(i, j, k, RadSystem<CoreCollapse>::gasEnergy_index) = Eint + 0.5 * rho * (vx * vx + vy * vy);
		state_cc(i, j, k, RadSystem<CoreCollapse>::gasInternalEnergy_index) = Eint;
		state_cc(i, j, k, HydroSystem<CoreCollapse>::scalar0_index) = rho * X;
		state_cc(i, j, k, RadSystem<CoreCollapse>::radEnergy_index) = Erad;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x1RadFlux_index) = 0.0;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x2RadFlux_index) = 0.0;
		state_cc(i, j, k, RadSystem<CoreCollapse>::x3RadFlux_index) = 0.0;
	});
}

/// Refinement criteria of Rosen et al. (2016), Section 2.4. Cells around star particles are tagged by
/// QuokkaSimulation::ErrorEst; set amr.n_error_buf to choose how many.
template <> void QuokkaSimulation<CoreCollapse>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	const amrex::Real dx = geom[lev].CellSizeArray()[0];
	const amrex::Real rho_edge = userData_.edge_density;
	const amrex::Real erad_threshold = userData_.radiation_gradient_threshold;
	// rho_J / cs^2, with the Jeans density rho_J = pi J^2 cs^2 / (G dx^2) and the isothermal sound speed cs
	const amrex::Real jeans_density_over_cs2 = M_PI * userData_.jeans_number * userData_.jeans_number / (Gconst_ * dx * dx);

	for (amrex::MFIter mfi(state_new_cc_[lev]); mfi.isValid(); ++mfi) {
		const amrex::Box &box = mfi.validbox();
		const auto state = state_new_cc_[lev].const_array(mfi);
		const auto tag = tags.array(mfi);
		const auto lo = amrex::lbound(box);
		const auto hi = amrex::ubound(box);

		amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			const amrex::Real rho = state(i, j, k, RadSystem<CoreCollapse>::gasDensity_index);

			// (i) the whole core is refined to level 1
			bool refine = (lev == 0) && (rho >= rho_edge);

			// (ii) Jeans length
			const amrex::Real pressure = HydroSystem<CoreCollapse>::ComputePressure(state, i, j, k);
			refine = refine || (rho * rho > jeans_density_over_cs2 * pressure);

			// (iv) change of the radiation energy density across one cell (one-sided at the edges of the grid)
			const int n = RadSystem<CoreCollapse>::radEnergy_index;
			const amrex::Real Erad = state(i, j, k, n);
			const amrex::Real del_x =
			    std::max(std::abs(state(std::min(i + 1, hi.x), j, k, n) - Erad), std::abs(Erad - state(std::max(i - 1, lo.x), j, k, n)));
			const amrex::Real del_y =
			    std::max(std::abs(state(i, std::min(j + 1, hi.y), k, n) - Erad), std::abs(Erad - state(i, std::max(j - 1, lo.y), k, n)));
			const amrex::Real del_z =
			    std::max(std::abs(state(i, j, std::min(k + 1, hi.z), n) - Erad), std::abs(Erad - state(i, j, std::max(k - 1, lo.z), n)));
			refine = refine || (std::max({del_x, del_y, del_z}) > erad_threshold * Erad);

			if (refine) {
				tag(i, j, k) = amrex::TagBox::SET;
			}
		});
	}
}

/// Quantities written to the statistics file every 'statistics_interval' steps.
template <> auto QuokkaSimulation<CoreCollapse>::ComputeStatistics() -> std::map<std::string, amrex::Real>
{
	std::map<std::string, amrex::Real> stats;

	amrex::Real max_density = 0.0;
	amrex::Real max_Erad = 0.0;
	for (int lev = 0; lev <= finestLevel(); ++lev) {
		max_density = std::max(max_density, state_new_cc_[lev].max(RadSystem<CoreCollapse>::gasDensity_index));
		max_Erad = std::max(max_Erad, state_new_cc_[lev].max(RadSystem<CoreCollapse>::radEnergy_index));
	}
	stats["max_gas_density"] = max_density;
	stats["max_radiation_temperature"] = std::pow(max_Erad / C::a_rad, 0.25);

	// the particle data are returned on the I/O rank only (empty elsewhere), as [x, y, z, real components...]
	const auto [ids, real_data, int_data] = particleRegister_.getParticleDescriptor(quokka::ParticleType::Star)->getParticleDataAtAllLevels();
	amrex::Real n_stars = 0.0;
	amrex::Real total_mass = 0.0;
	amrex::Real max_mass = 0.0;
	amrex::Real max_mass_mdot = 0.0; // accretion rate of the most massive star over its last step [g s^-1]
	amrex::Real total_luminosity = 0.0;
	for (const auto &particle : real_data) {
		const amrex::Real mass = particle[AMREX_SPACEDIM + quokka::StarParticleMassIdx];
		n_stars += 1.0;
		total_mass += mass;
		if (mass > max_mass) {
			max_mass = mass;
			max_mass_mdot = particle[AMREX_SPACEDIM + quokka::StarParticleMdotIdx];
		}
		total_luminosity += particle[AMREX_SPACEDIM + quokka::StarParticleLumIdx];
	}
	amrex::ParallelDescriptor::ReduceRealSum(n_stars);
	amrex::ParallelDescriptor::ReduceRealSum(total_mass);
	amrex::ParallelDescriptor::ReduceRealMax(max_mass);
	amrex::ParallelDescriptor::ReduceRealSum(max_mass_mdot); // the particle data are on one rank only
	amrex::ParallelDescriptor::ReduceRealSum(total_luminosity);
	stats["number_of_stars"] = n_stars;
	stats["total_stellar_mass_Msun"] = total_mass / C::M_solar;
	stats["max_stellar_mass_Msun"] = max_mass / C::M_solar;
	stats["most_massive_star_mdot_Msun_per_yr"] = max_mass_mdot * quokka::yr_in_s / C::M_solar;
	stats["total_stellar_luminosity_Lsun"] = total_luminosity / quokka::StellarPhysics::L_solar;

	return stats;
}

/// Derived plotfile variables (listed in derived_vars): gas_temperature [K], from the internal energy as the FLD
/// solver computes it (total minus kinetic energy), and radiation_temperature [K], (E_rad / a_r)^(1/4).
template <>
void QuokkaSimulation<CoreCollapse>::ComputeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, const int ncomp, amrex::MultiFab const &state_cc,
						       amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const & /*state_fc*/) const
{
	(void)lev;
	using Hydro = HydroSystem<CoreCollapse>;
	using EOS = quokka::EOS<CoreCollapse>;
	if (dname == "gas_temperature") {
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &box = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &cons = state_cc.const_array(iter);
			amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real rho = cons(i, j, k, Hydro::density_index);
				const amrex::Real Eint =
				    EOS::ComputeEintFromEgas(rho, cons(i, j, k, Hydro::x1Momentum_index), cons(i, j, k, Hydro::x2Momentum_index),
							     cons(i, j, k, Hydro::x3Momentum_index), cons(i, j, k, Hydro::energy_index), 0.0);
				const auto massScalars = RadSystem<CoreCollapse>::ComputeMassScalars(cons, i, j, k);
				output(i, j, k, ncomp) = EOS::ComputeTgasFromEint(rho, Eint, massScalars);
			});
		}
	} else if (dname == "radiation_temperature") {
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			const amrex::Box &box = iter.validbox();
			auto const &output = mf.array(iter);
			auto const &cons = state_cc.const_array(iter);
			amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real Erad = amrex::max(cons(i, j, k, RadSystem<CoreCollapse>::radEnergy_index), 0.0);
				output(i, j, k, ncomp) = std::pow(Erad / C::a_rad, 0.25);
			});
		}
	}
}

auto problem_main() -> int
{
	// Outflow for all variables. The FLD solver applies its own (Marshak) boundary condition to the radiation, so the
	// ghost cells of the radiation variables are not used.
	const int ncomp_cc = Physics_Indices<CoreCollapse>::nvarTotal_cc;
	amrex::Vector<amrex::BCRec> BCs_cc(ncomp_cc);
	for (int n = 0; n < ncomp_cc; ++n) {
		for (int i = 0; i < AMREX_SPACEDIM; ++i) {
			BCs_cc[n].setLo(i, amrex::BCType::foextrap);
			BCs_cc[n].setHi(i, amrex::BCType::foextrap);
		}
	}

	QuokkaSimulation<CoreCollapse> sim(BCs_cc);
	auto &core = sim.userData_;

	// problem parameters
	amrex::Real mass_Msun = core.mass / C::M_solar;
	amrex::Real radius_pc = core.radius / C::parsec;
	amrex::Real stop_time_tff = 0.87; // in units of the free-fall time at the mean density of the core
	std::string opacity_table_file = "../extern/data/opacity/semenov2003_nrm_h_s.csv";
	const amrex::ParmParse pp("core");
	pp.query("mass_Msun", mass_Msun);
	pp.query("radius_pc", radius_pc);
	pp.query("temperature", core.temperature);
	pp.query("density_exponent", core.density_exponent);
	pp.query("rotational_energy_ratio", core.rotational_energy_ratio);
	pp.query("ambient_density_contrast", core.ambient_density_contrast);
	pp.query("radiation_temperature", core.radiation_temperature);
	pp.query("jeans_number", core.jeans_number);
	pp.query("radiation_gradient_threshold", core.radiation_gradient_threshold);
	pp.query("stop_time_tff", stop_time_tff);
	pp.query("opacity_table", opacity_table_file);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!pp.contains("opacity_min_density"),
					 "core.opacity_min_density was removed: the opacity now follows a tracer of the core gas");
	core.mass = mass_Msun * C::M_solar;
	core.radius = radius_pc * C::parsec;
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(core.density_exponent >= 0.0 && core.density_exponent < 2.5, "core.density_exponent must be in [0, 2.5)");

	// For rho ~ r^-k inside R_c:
	//   rho_edge = (3 - k) M / (4 pi R^3),  |E_grav| = (3 - k) / (5 - 2k) G M^2 / R,  I_z = (2/3) (3 - k) / (5 - k) M R^2,
	// and E_rot = I_z Omega^2 / 2 for solid-body rotation about the z axis.
	const amrex::Real k_rho = core.density_exponent;
	const amrex::Real mean_density = 3.0 * core.mass / (4.0 * M_PI * std::pow(core.radius, 3));
	const amrex::Real E_grav = (3.0 - k_rho) / (5.0 - 2.0 * k_rho) * C::Gconst * core.mass * core.mass / core.radius;
	const amrex::Real I_z = (2.0 / 3.0) * (3.0 - k_rho) / (5.0 - k_rho) * core.mass * core.radius * core.radius;
	const amrex::Real t_ff = std::sqrt(3.0 * M_PI / (32.0 * C::Gconst * mean_density));
	core.edge_density = (3.0 - k_rho) / 3.0 * mean_density;
	// The box centre is a corner of eight cells, which would all have the same, highest density, and each would form
	// a star particle. Put the core centre at the centre of a cell of the finest level instead.
	core.center_offset = 0.5 * sim.Geom(sim.maxLevel()).CellSize(0);
	core.angular_velocity = std::sqrt(2.0 * core.rotational_energy_ratio * E_grav / I_z);

	// opacities
	core.opacity_table = quokka::DataTable<2, 2>::CSVReader(opacity_table_file, quokka::TransformType::log);
	g_opacity_table = core.opacity_table.const_tables();
	// Marshak boundary condition on every face: a blackbody bath at the initial radiation temperature
	sim.fldBathEnergy_.fill(C::a_rad * std::pow(core.radiation_temperature, 4));

	sim.stopTime_ = stop_time_tff * t_ff;

	amrex::Print() << "Massive core collapse:\n"
		       << "  mean density = " << mean_density << " g cm^-3, density at the core edge = " << core.edge_density << " g cm^-3\n"
		       << "  free-fall time = " << t_ff / quokka::kyr_in_s << " kyr, stop time = " << sim.stopTime_ / quokka::kyr_in_s << " kyr\n"
		       << "  rotation period = " << 2.0 * M_PI / core.angular_velocity / quokka::kyr_in_s << " kyr\n"
		       << "  ambient density = " << core.ambient_density_contrast * core.edge_density
		       << " g cm^-3, ambient temperature = " << core.temperature / core.ambient_density_contrast << " K\n"
		       << "  opacity: carried by the core-gas tracer (the ambient medium is transparent)\n";

	sim.setInitialConditions();
	sim.evolve();

	return 0;
}
