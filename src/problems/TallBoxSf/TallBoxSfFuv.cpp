/// \file TallBoxSfFuv.cpp
/// \brief The TallBoxSf galactic patch with stellar FUV and Lyman-Werner radiation.
///
/// Same problem as testTallBoxSf.cpp, with two radiation groups: FUV (6-11.2 eV) and LW (11.2-13.6 eV).
/// StochasticStellarPop particles radiate with luminosities interpolated from a slug2 table
/// (particles.rad_table, e.g. src/problems/TallBoxSf/slug-fuv.csv). Both groups are dust-absorption-only
/// bands: dust absorbs them and they push on the gas, but they do not heat the gas thermally. Both bands drive
/// cell-by-cell photoelectric heating with efficiency 0.05 * Z_dust. The dust opacity also scales with Z_dust
/// (Z / Z_sun: 1 in the TallBoxSfFuv executable, 0.2 in TallBoxSfFuvZ02).
///
/// The intended use is to restart a hydro-only TallBoxSf checkpoint (restartfile=<chk>). The radiation
/// variables are then set to the floor and the particle luminosities to zero; the luminosity table fills
/// the luminosities from the next step on.
///

#include <cmath>
#include <iostream>
#include <utility>

#include "AMReX.H"
#include "AMReX_BC_TYPES.H"
#include "AMReX_BLassert.H"
#include "AMReX_MultiFab.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_Random.H"
#include "AMReX_SPACE.H"
#include "util/BC.hpp"

#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "io/projection.hpp"
#include "math/interpolate.hpp"
#include "radiation/radiation_system.hpp"
#include "util/DataTable.hpp"
#include "util/fundamental_constants.hpp"

constexpr double mu = 1.0 * C::m_p;

constexpr int n_groups = 2; // FUV and LW
// Dust absorption opacity at the group boundaries 6, 11.2 and 13.6 eV, from the Milky Way R_V = 3.1 model of Weingartner & Draine
// (2001), renormalized following Draine (2003) (file https://www.astro.princeton.edu/~draine/dust/extcurvs/kext_albedo_WD_MW_3.1_60_D03.all).
// We take the table row nearest to each boundary, without interpolation:
//
//   lambda (micron)  albedo   <cos>  C_ext/H    K_abs     <cos^2>
//   2.08930E-01     0.5082  0.5644 1.275E-21 4.486E+04 0.58806    (6 eV: lambda = 0.2066 micron)
//   1.10000E-01     0.3232  0.6591 1.703E-21 8.246E+04 0.67949    (11.2 eV: lambda = 0.1107 micron)
//   9.12011E-02     0.2386  0.6619 2.406E-21 1.310E+05 0.69469    (13.6 eV: lambda = 0.09116 micron)
//
// "K_abs = absorption cross section per mass of dust (cm^2/gram)"
// "1.653E+02 = M_gas/M_dust for this dust model (assuming He/H=0.096)"
constexpr double gas_to_dust_mass_ratio = 1.653e2;					  // M_gas / M_dust
constexpr amrex::GpuArray<double, n_groups + 1> K_abs_dust = {4.486e4, 8.246e4, 1.310e5}; // cm^2 per g of dust
// Dust abundance relative to the Milky Way model above, taken equal to the metallicity Z / Z_sun. The dust-to-gas ratio, and with
// it the dust opacity and the photoelectric heating rate per H, scale linearly with it. It is a compile-time constant: the
// TallBoxSfFuvZ02 target sets it to 0.2 (see CMakeLists.txt).
#ifndef TALLBOXSFFUV_ZDUST
#define TALLBOXSFFUV_ZDUST 1.0
#endif
constexpr double Z_dust = TALLBOXSFFUV_ZDUST;
constexpr amrex::GpuArray<double, n_groups + 1> kappa_dust = {Z_dust * K_abs_dust.arr[0] / gas_to_dust_mass_ratio,
							      Z_dust * K_abs_dust.arr[1] / gas_to_dust_mass_ratio,
							      Z_dust * K_abs_dust.arr[2] / gas_to_dust_mass_ratio}; // cm^2 per g of gas
constexpr double Erad_floor = 1.0e-25; // erg cm^-3, ~1e-12 of the Habing field energy density
constexpr double chat_over_c = 1.0e-2; // reduced speed of light

struct TallBoxSfFuv {};

template <> struct SimulationData<TallBoxSfFuv> {
	Real initial_scalar_density = NAN; // scalar density in cgs units

	Real refine_parameter = 1.0; // placeholder for refinement control
	std::string stars_file;	     // default: no stars
	std::string IC_file;	     // Initial disk vertical structure

	// Initial conditions table: z -> (g_1, g_ext, phi_tot)
	quokka::DataTable<1, 3, quokka::OutOfBounds::clamp> ic_table;

	// Galaxy parameters (default is solar neighborhood)
	Real rho01 = 4.320441e-24; // 2.58 m_p/cm^3
	Real sigma1 = 700000.0;

	// hot and warm gas definitions
	Real hot_T = 1.0e6;  // K
	Real warm_T = 2.0e4; // K
	Real cold_T = 200.0; // K
};

template <> struct Particle_Traits<TallBoxSfFuv> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::StochasticStellarPop;
};

template <> struct HydroSystem_Traits<TallBoxSfFuv> {
	static constexpr bool reconstruct_eint = true; // need to reconstruct temperature
};

template <> struct quokka::EOS_Traits<TallBoxSfFuv> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = mu;
	using EOSBackend = quokka::EOSTabulated<TallBoxSfFuv>;
};

template <> struct Physics_Traits<TallBoxSfFuv> : DefaultPhysicsTraits {
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_chemistry_enabled = false;
	static constexpr int numPassiveScalars = numMassScalars + 1; // number of passive scalars
	static constexpr bool is_radiation_enabled = true;
	static constexpr int nGroups = n_groups;
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
};

template <> struct RadSystem_Traits<TallBoxSfFuv> {
	static constexpr double c_hat_over_c = chat_over_c;
	static constexpr double Erad_floor = ::Erad_floor;
	static constexpr double energy_unit = C::ev2erg;
	static constexpr amrex::GpuArray<double, n_groups + 1> thermalRadBoundaries = {6.0, 11.2, 13.6}; // eV
	static constexpr int beta_order = 1;
	static constexpr OpacityModel opacity_model = OpacityModel::PPL_opacity_fixed_slope_spectrum;
	// dust absorbs the bands and they exert radiation force, but the absorbed energy does not heat the gas
	static constexpr bool dust_absorption_only = true;
	// cell-by-cell photoelectric heating from the local FUV and LW field (Bate & Keto 2015, Eq. 26); this replaces
	// use_sfh_based_pe_heating, which must be off. The rate coefficient is calibrated for Milky Way dust and does not use kappa,
	// so the efficiency carries the dust abundance Z_dust.
	static constexpr amrex::GpuArray<double, n_groups> pe_heating_efficiency = {0.05 * Z_dust, 0.05 * Z_dust};
};

template <>
AMREX_GPU_HOST_DEVICE auto RadSystem<TallBoxSfFuv>::DefineOpacityExponentsAndLowerValues(amrex::GpuArray<double, n_groups + 1> rad_boundaries,
											 const double /*rho*/, const double /*Tgas*/)
    -> amrex::GpuArray<amrex::GpuArray<double, n_groups + 1>, 2>
{
	// Piecewise power law in photon energy through the opacities at the group boundaries. For each group, the exponent is the
	// slope between its two boundaries and the value is the opacity at its lower boundary; the last entry holds the opacity at
	// the upper boundary of the last group.
	// kappa_dust has no device storage, so copy it to a local before indexing it with a runtime index
	const amrex::GpuArray<double, n_groups + 1> kappa = kappa_dust;
	amrex::GpuArray<amrex::GpuArray<double, n_groups + 1>, 2> exponents_and_values{};
	for (int g = 0; g < n_groups; ++g) {
		exponents_and_values[0][g] = std::log(kappa[g + 1] / kappa[g]) / std::log(rad_boundaries[g + 1] / rad_boundaries[g]);
		exponents_and_values[1][g] = kappa[g];
	}
	exponents_and_values[0][n_groups] = 0.0;
	exponents_and_values[1][n_groups] = kappa[n_groups];
	return exponents_and_values;
}

template <> void QuokkaSimulation<TallBoxSfFuv>::createInitialStochasticStellarPopParticles()
{
	if (userData_.stars_file.empty()) {
		amrex::Print() << "No stars file specified. Skipping particle creation.\n";
		return;
	}

	// Read particles from ASCII file. Note that this only read real components and not integer components, therefore we need to use
	// InitSetPhyParticles to set the integer components
	const int nreal_extra = 7; // mass vx vy vz birth_time death_time lum
	StochasticStellarPopParticles->SetVerbose(1);
	StochasticStellarPopParticles->InitFromAsciiFile(userData_.stars_file, nreal_extra, nullptr);

	// Using a for loop from lev = 0 to StochasticStellarPopParticles->maxLevel() won't work because not all levels necessarily have particles, and when
	// some levels do not have particles, StochasticStellarPopParticles->GetParticles(lev) will result in a Segfault. Therefore, we loop over the actual
	// particle container. See https://github.com/AMReX-Codes/amrex/issues/4896
	for (auto &kv : StochasticStellarPopParticles->GetParticles()) {
		for (auto &ikv : kv) {
			auto &particle_array = ikv.second.GetArrayOfStructs();
			const int np = particle_array.numParticles();

			if (np == 0) {
				continue;
			}

			auto *pdata = particle_array().data();

			// Launch GPU kernel to set integer components
			amrex::ParallelFor(np, [=] AMREX_GPU_DEVICE(int i) {
				auto &p = pdata[i]; // NOLINT
				p.idata(0) = static_cast<int>(quokka::StellarEvolutionStage::SNProgenitor);
			});
		}
	}

	// Ensure GPU operations are complete
	amrex::Gpu::streamSynchronize();
}

template <> void QuokkaSimulation<TallBoxSfFuv>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	// geometrical refinement
	// tag cells within the cylinder defined by R < Rmax and abs(z) < zmax
	amrex::ParmParse const pp("problem");
	std::vector<amrex::Real> refine_zmax_list;
	pp.queryarr("refine_zmax", refine_zmax_list);

	// If no list is provided or level exceeds list size, skip refinement
	if (refine_zmax_list.empty() || std::cmp_greater_equal(lev, refine_zmax_list.size())) {
		return;
	}

	const amrex::Real refine_zmax = refine_zmax_list[lev];

	const auto prob_lo = geom[lev].ProbLoArray();
	const auto dx = geom[lev].CellSizeArray();
	const auto tag = tags.arrays();

	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		amrex::Real const z = prob_lo[2] + ((k + 0.5) * dx[2]);

		if (std::abs(z) < refine_zmax) {
			tag[bx](i, j, k) = amrex::TagBox::SET;
		}
	});
	amrex::Gpu::streamSynchronize();
}

template <> void QuokkaSimulation<TallBoxSfFuv>::preCalculateInitialConditions()
{
	static bool isSamplingDone = false;
	if (!isSamplingDone) {
		// Read initial conditions from file if specified
		if (!userData_.IC_file.empty()) {
			amrex::Print() << "Reading initial conditions from: " << userData_.IC_file << "\n";
			// Read CSV file with linear spacing for outputs
			userData_.ic_table = quokka::DataTable<1, 3, quokka::OutOfBounds::clamp>::CSVReader(userData_.IC_file, quokka::TransformType::linear);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(userData_.ic_table.is_initialized(), "Initial conditions table failed to load.");
			amrex::Print() << "Initial conditions table loaded successfully.\n";
		} else {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(false, "No IC file specified. Please specify problem.IC_file in the input file.");
		}

		isSamplingDone = true;
	}
}

template <> void QuokkaSimulation<TallBoxSfFuv>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{

	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;

	// Capture galaxy parameters from userData_ for GPU kernel
	const Real sigma1_ic = userData_.sigma1;
	const Real sigma2_ic = 10.0 * sigma1_ic;
	const Real rho01_ic = userData_.rho01;
	const Real rho02_ic = 1.0e-5 * rho01_ic;

	// Create GPU const tables for initial conditions if available
	const auto &ic_table = userData_.ic_table.const_tables();

	const amrex::Real initial_scalar_density = userData_.initial_scalar_density;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		amrex::Real const z = prob_lo[2] + ((k + static_cast<amrex::Real>(0.5)) * dx[2]);

		// Use DataTable to interpolate initial conditions from file
		// Table provides: [rho, g_z, Phi] as functions of z
		std::array<amrex::Real, 1> const point = {std::abs(z)};
		auto const ic_values = ic_table.interpolate(point);

		// Extract values: ic_values[0] = g_1, ic_values[1] = g_ext, ic_values[2] = phi_tot
		const double phi_tot = ic_values[2];
		const double rho1 = rho01_ic * std::exp(-phi_tot / (sigma1_ic * sigma1_ic));
		const double rho2 = rho02_ic * std::exp(-phi_tot / (sigma2_ic * sigma2_ic));
		const double rho = rho1 + rho2;

		const double P = rho1 * sigma1_ic * sigma1_ic + rho2 * sigma2_ic * sigma2_ic;

		AMREX_ASSERT(!std::isnan(rho));

		// const double Tgas = P / (rho / mu * C::k_B);

		const auto gamma = quokka::EOS_Traits<TallBoxSfFuv>::gamma;

		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::x1Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::x2Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::internalEnergy_index) = P / (gamma - 1.);
		state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::energy_index) = P / (gamma - 1.);

		for (int g = 0; g < n_groups; ++g) {
			state_cc(i, j, k, RadSystem<TallBoxSfFuv>::radEnergy_index + Physics_NumVars::numRadVarsPerGroup * g) = Erad_floor / n_groups;
			state_cc(i, j, k, RadSystem<TallBoxSfFuv>::x1RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0;
			state_cc(i, j, k, RadSystem<TallBoxSfFuv>::x2RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0;
			state_cc(i, j, k, RadSystem<TallBoxSfFuv>::x3RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0;
		}

		const auto initial_scalar_density_d = initial_scalar_density;

		// Initialize passive scalar field
		if constexpr (Physics_Traits<TallBoxSfFuv>::numPassiveScalars > 0) {
			state_cc(i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index) = initial_scalar_density_d;
		}
	});
}

template <>
void QuokkaSimulation<TallBoxSfFuv>::ComputeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, const int ncomp_in,
						       amrex::MultiFab const &state_cc,
						       amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const & /*state_fc*/) const
{
	const int ncomp = ncomp_in;
	auto const &output = mf.arrays();
	auto const &state = state_cc.const_arrays();

	if (dname == "gpot") {
		auto const &phi_arr = phi[lev].const_arrays();
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept { output[bx](i, j, k, ncomp) = phi_arr[bx](i, j, k); });
		amrex::Gpu::streamSynchronize();
	} else if (dname == "temperature") {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coolingTableType_ == "resampled", "diagnostics require resampled cooling tables.");
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
			Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
			output[bx](i, j, k, ncomp) = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
		});
	} else if (dname == "T_times_rho") {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coolingTableType_ == "resampled", "diagnostics require resampled cooling tables.");
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
			Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
			Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
			output[bx](i, j, k, ncomp) = Tgas * rho;
		});
	} else if (dname == "c_s") {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coolingTableType_ == "resampled", "diagnostics require resampled cooling tables.");
		auto tables = resampledTables_.const_tables();
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
			Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
			output[bx](i, j, k, ncomp) = quokka::ResampledCooling::ComputeSoundSpeedFromRhoEint(rho, Eint, tables) / 1.0e5; // km/s
		});
	} else if (dname == "scalar0_z_outflow_rate") {
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
			Real const vz = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) / rho;
			Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
			output[bx](i, j, k, ncomp) = scalar0 * vz;
		});
	} else {
		Real const hot_T = userData_.hot_T;
		Real const warm_T = userData_.warm_T;
		Real const cold_T = userData_.cold_T;
		if (dname == "true_hot_gas") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas > hot_T) ? rho : 0.0;
			});
		} else if (dname == "true_warm_gas") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas > warm_T && Tgas <= hot_T) ? rho : 0.0;
			});
		} else if (dname == "true_cool_gas") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas > cold_T && Tgas <= warm_T) ? rho : 0.0;
			});
		} else if (dname == "true_cold_gas") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas <= cold_T) ? rho : 0.0;
			});
		} else if (dname == "true_hot_scalar0") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > hot_T) ? scalar0 : 0.0;
			});
		} else if (dname == "true_warm_scalar0") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > warm_T && Tgas <= hot_T) ? scalar0 : 0.0;
			});
		} else if (dname == "true_cool_scalar0") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > cold_T && Tgas <= warm_T) ? scalar0 : 0.0;
			});
		} else if (dname == "true_cold_scalar0") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas <= cold_T) ? scalar0 : 0.0;
			});
		} else if (dname == "true_hot_gas_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas > hot_T) ? state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) : 0.0;
			});
		} else if (dname == "true_warm_gas_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) =
				    (Tgas > warm_T && Tgas <= hot_T) ? state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) : 0.0;
			});
		} else if (dname == "true_cool_gas_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) =
				    (Tgas > cold_T && Tgas <= warm_T) ? state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) : 0.0;
			});
		} else if (dname == "true_cold_gas_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				output[bx](i, j, k, ncomp) = (Tgas <= cold_T) ? state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) : 0.0;
			});
		} else if (dname == "true_hot_scalar0_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const vz = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) / rho;
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > hot_T) ? scalar0 * vz : 0.0;
			});
		} else if (dname == "true_warm_scalar0_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const vz = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) / rho;
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > warm_T && Tgas <= hot_T) ? scalar0 * vz : 0.0;
			});
		} else if (dname == "true_cool_scalar0_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const vz = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) / rho;
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas > cold_T && Tgas <= warm_T) ? scalar0 * vz : 0.0;
			});
		} else if (dname == "true_cold_scalar0_z_outflow_rate") {
			amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real const rho = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
				Real const Eint = HydroSystem<TallBoxSfFuv>::ComputeInternalEnergy(state[bx], i, j, k, nullptr);
				Real const Tgas = quokka::EOS<TallBoxSfFuv>::ComputeTgasFromEint(rho, Eint);
				Real const vz = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) / rho;
				Real const scalar0 = state[bx](i, j, k, HydroSystem<TallBoxSfFuv>::scalar0_index);
				output[bx](i, j, k, ncomp) = (Tgas <= cold_T) ? scalar0 * vz : 0.0;
			});
		}
	}
	amrex::Gpu::streamSynchronizeAll();
}

// Add Strang Split Source Term for External Fixed Potential Here
template <> void QuokkaSimulation<TallBoxSfFuv>::addStrangSplitSources(amrex::MultiFab &mf, int lev, amrex::Real time, amrex::Real dt_lev) // NOLINT
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = geom[lev].ProbLoArray();
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &dx = geom[lev].CellSizeArray();
	const Real dt = dt_lev;

	// Create GPU const tables for initial conditions if available
	const auto &ic_table = userData_.ic_table.const_tables();

	for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
		const amrex::Box &indexRange = iter.validbox();
		auto const &state = mf.array(iter);

		amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> posvec;  // NOLINT
			amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> GradPhi; // NOLINT
			double x1mom_new = NAN;
			double x2mom_new = NAN;
			double x3mom_new = NAN;

			const Real rho = state(i, j, k, HydroSystem<TallBoxSfFuv>::density_index);
			const Real x1mom = state(i, j, k, HydroSystem<TallBoxSfFuv>::x1Momentum_index);
			const Real x2mom = state(i, j, k, HydroSystem<TallBoxSfFuv>::x2Momentum_index);
			const Real x3mom = state(i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index);
			const Real Egas = state(i, j, k, HydroSystem<TallBoxSfFuv>::energy_index);

			static_assert(!Physics_Traits<TallBoxSfFuv>::is_mhd_enabled, "MHD is enabled; pass magnetic_energy instead of 0.0");
			const Real Eint = quokka::EOS<TallBoxSfFuv>::ComputeEintFromEgas(rho, x1mom, x2mom, x3mom, Egas, 0.0);

			posvec[0] = prob_lo[0] + (i + 0.5) * dx[0];
			posvec[1] = prob_lo[1] + (j + 0.5) * dx[1];
			posvec[2] = prob_lo[2] + (k + 0.5) * dx[2];

			// Calculate gradient of fixed potential using captured parameters
			double const z = posvec[2];

			std::array<amrex::Real, 1> const point = {std::abs(z)};
			auto const ic_values = ic_table.interpolate(point);
			// ic_values[0] = g_1, ic_values[1] = g_ext, ic_values[2] = phi_tot
			const double g_ext = ic_values[1];

			GradPhi[0] = 0.0;
			GradPhi[1] = 0.0;
			// g_ext is the gravitational acceleration (g_z) at z > 0 (it is negative)
			// GradPhi = -g (vector)
			// For z > 0, GradPhi_z = -g_ext (positive)
			// For z < 0, g_z = -g_ext (positive), GradPhi_z = -g_z = g_ext (negative)
			// This is equivalent to GradPhi_z = -g_ext * sign(z)
			GradPhi[2] = -g_ext * std::copysign(1.0, z);
			AMREX_ASSERT(!std::isnan(GradPhi[2]));

			x1mom_new = x1mom + dt * (-rho * GradPhi[0]);
			x2mom_new = x2mom + dt * (-rho * GradPhi[1]);
			x3mom_new = x3mom + dt * (-rho * GradPhi[2]);

			AMREX_ASSERT(!std::isnan(x1mom_new));
			AMREX_ASSERT(!std::isnan(x2mom_new));
			AMREX_ASSERT(!std::isnan(x3mom_new));

			// State momentum values need to be updated this way.
			state(i, j, k, HydroSystem<TallBoxSfFuv>::x1Momentum_index) = x1mom_new;
			state(i, j, k, HydroSystem<TallBoxSfFuv>::x2Momentum_index) = x2mom_new;
			state(i, j, k, HydroSystem<TallBoxSfFuv>::x3Momentum_index) = x3mom_new;

			static_assert(!Physics_Traits<TallBoxSfFuv>::is_mhd_enabled, "MHD is enabled; pass magnetic_energy instead of 0.0");
			const Real Egas_new = quokka::EOS<TallBoxSfFuv>::ComputeEgasFromEint(rho, x1mom_new, x2mom_new, x3mom_new, Eint, 0.0);
			AMREX_ASSERT(!std::isnan(Egas_new));

			state(i, j, k, HydroSystem<TallBoxSfFuv>::energy_index) = Egas_new;
		});
	}
}

// Implement User-defined diode BC
// Diode BC: allows outflow, prevents inflow by reflecting the z-momentum
template <>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<TallBoxSfFuv>::setCustomBoundaryConditions(const amrex::IntVect &iv, amrex::Array4<Real> const &consVar, int /*dcomp*/, int /*numcomp*/,
							 amrex::GeometryData const &geom, const Real /*time*/, const amrex::BCRec * /*bcr*/, int /*bcomp*/,
							 int /*orig_comp*/)
{
	// Apply diode boundary conditions in z-direction (direction 2)
	setDiodeBCLo<2>(iv, consVar, geom);
	setDiodeBCHi<2>(iv, consVar, geom);
}

// Print the total radiation energy of each group, the total stellar luminosity of each group, and the number of radiating stars
void printRadiationSummary(QuokkaSimulation<TallBoxSfFuv> &sim, std::string const &label)
{
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &dx0 = sim.geom[0].CellSizeArray();
	amrex::Real const vol = AMREX_D_TERM(dx0[0], *dx0[1], *dx0[2]);
	const amrex::Real time = sim.tNew_[0];

	// gathered on the IO processor; the first AMREX_SPACEDIM entries of each record are the particle position
	const auto [ids, real_data, int_data] =
	    sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::StochasticStellarPop)->getParticleDataAtAllLevels();
	amrex::ignore_unused(ids, int_data);
	constexpr int lum0 = AMREX_SPACEDIM + quokka::StochasticStellarPopParticleLumIdx;
	constexpr int birth = AMREX_SPACEDIM + quokka::StochasticStellarPopParticleBirthTimeIdx;
	constexpr int death = AMREX_SPACEDIM + quokka::StochasticStellarPopParticleDeathTimeIdx;

	std::array<amrex::Real, n_groups> L_total{};
	std::array<amrex::Real, n_groups> L_alive{}; // only stars with birth_time <= t < death_time deposit radiation
	int n_radiating = 0;
	int n_alive_radiating = 0;
	for (const auto &rdata : real_data) {
		const bool alive = time >= rdata[birth] && time < rdata[death];
		bool radiating = false;
		for (int g = 0; g < n_groups; ++g) {
			L_total[g] += rdata[lum0 + g];
			L_alive[g] += alive ? rdata[lum0 + g] : 0.0;
			radiating = radiating || (rdata[lum0 + g] > 0.0);
		}
		n_radiating += radiating ? 1 : 0;
		n_alive_radiating += (radiating && alive) ? 1 : 0;
	}
	amrex::Print() << std::format("[{}] t = {:.6e} s, particles = {}, with nonzero luminosity = {} (alive: {})\n", label, time, real_data.size(),
				      n_radiating, n_alive_radiating);

	for (int g = 0; g < n_groups; ++g) {
		const int erad_comp = RadSystem<TallBoxSfFuv>::radEnergy_index + Physics_NumVars::numRadVarsPerGroup * g;
		const amrex::Real Erad_total = sim.state_new_cc_[0].sum(erad_comp) * vol;
		const amrex::Real Erad_min = sim.state_new_cc_[0].min(erad_comp);
		const amrex::Real Erad_max = sim.state_new_cc_[0].max(erad_comp);
		amrex::Print() << std::format("[{}] group {}: L_particles = {:.6e} erg/s (alive stars: {:.6e} erg/s), E_rad total = {:.6e} erg, "
					      "E_rad min/max = {:.6e} / {:.6e} erg/cm^3\n",
					      label, g, L_total[g], L_alive[g], Erad_total, Erad_min, Erad_max);
	}
}

auto problem_main() -> int
{
	// set random state
	const int rank = amrex::ParallelDescriptor::MyProc();
	const int seed = 42 + rank;
	amrex::InitRandom(seed, 1);

	// Problem initialization
	QuokkaSimulation<TallBoxSfFuv> sim;

	amrex::ParmParse const pp("problem");
	pp.query("stars_file", sim.userData_.stars_file);
	pp.query("IC_file", sim.userData_.IC_file);
	pp.query("rho01", sim.userData_.rho01);
	pp.query("sigma1", sim.userData_.sigma1);
	pp.query("initial_scalar_density", sim.userData_.initial_scalar_density);
	pp.query("hot_T", sim.userData_.hot_T);
	pp.query("warm_T", sim.userData_.warm_T);
	if constexpr (Physics_Traits<TallBoxSfFuv>::numPassiveScalars > 0) {
		AMREX_ALWAYS_ASSERT(!std::isnan(sim.userData_.initial_scalar_density));
	}

	// Z_dust is fixed at compile time; problem.Z_dust (optional) guards against running an input file with the wrong executable
	double Z_dust_input = Z_dust;
	pp.query("Z_dust", Z_dust_input);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(Z_dust_input - Z_dust) < 1.0e-12,
					 "problem.Z_dust differs from the Z_dust of this executable (TallBoxSfFuv: 1, TallBoxSfFuvZ02: 0.2)");
	amrex::Print() << "Dust abundance Z_dust = " << Z_dust << " (dust opacity and photoelectric heating scaled by it)\n";

	// particles.scalar_yield_per_SN must be set as well, and it should be greater than (initial_scalar_density * (128 pc)^3),
	// so that the SN ejected metal density in SN remnant is greater than the background density.
	amrex::ParmParse const pp_particles("particles");
	double scalar_yield_per_SN = NAN;
	pp_particles.query("scalar_yield_per_SN", scalar_yield_per_SN);
	AMREX_ALWAYS_ASSERT(!std::isnan(scalar_yield_per_SN));
	const Real SNR_volume = std::pow(128.0 * C::parsec, 3);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(scalar_yield_per_SN > sim.userData_.initial_scalar_density * SNR_volume,
					 "particles.scalar_yield_per_SN must be greater than (initial_scalar_density * (128 pc)^3)");

	// preCalculate must be explicitly called here to ensure
	// ic_table is initialized even when restarting from checkpoint
	sim.preCalculateInitialConditions();

	// initialize (this will parse particle parameters and load luminosity table)
	sim.setInitialConditions();

	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &dx0 = sim.geom[0].CellSizeArray();
	amrex::Real const vol = AMREX_D_TERM(dx0[0], *dx0[1], *dx0[2]);

	const amrex::Real total_gas_energy_init = sim.state_new_cc_[0].sum(HydroSystem<TallBoxSfFuv>::energy_index) * vol;
	const amrex::Real total_energy_init = total_gas_energy_init;

	// set force finest level to true for test particles
	// sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::StochasticStellarPop)->setForceFinestLevel(true);

	printRadiationSummary(sim, "initial");

	sim.evolve();

	printRadiationSummary(sim, "final");

	const amrex::Real total_gas_energy = sim.state_new_cc_[0].sum(HydroSystem<TallBoxSfFuv>::energy_index) * vol;
	const amrex::Real total_energy_final = total_gas_energy;

	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::Print() << "Total gas energy (initial): " << total_gas_energy_init << "\n";
		amrex::Print() << "Total gas energy (final): " << total_gas_energy << "\n";
		amrex::Print() << "Change of total energy: " << total_energy_final - total_energy_init << "\n";
		amrex::Print() << "Relative change of total energy: " << (total_energy_final - total_energy_init) / total_energy_init << "\n";
	}

	return 0;
}
