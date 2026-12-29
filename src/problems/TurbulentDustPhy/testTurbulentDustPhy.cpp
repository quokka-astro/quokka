// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include "AMReX_GpuBuffer.H"
#include "AMReX_ParmParse.H"
#include "QuokkaSimulation.hpp"
#include "turbulence/TurbulentDriving.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <string>

struct TurbulentDustPhy {
};

template <> struct Physics_Traits<TurbulentDustPhy> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr int nDustGroups = 1;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double gravitational_constant = 1.0;
};

template <> struct quokka::EOS_Traits<TurbulentDustPhy> {
	static constexpr double gamma = 1.0;
	static constexpr double cs_isothermal = 1.0;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct HydroSystem_Traits<TurbulentDustPhy> {
	static constexpr bool reconstruct_eint = false;
};

namespace
{
constexpr amrex::Real gas_density = 1.0;
constexpr amrex::Real dust_to_gas = 0.01;
constexpr amrex::Real grain_density = 1.0; // grain material density
constexpr amrex::Real sound_speed = quokka::EOS_Traits<TurbulentDustPhy>::cs_isothermal;

// Set once before the first drag evaluation on each rank.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED amrex::Real grain_radius = 0.0;
} // namespace

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<TurbulentDustPhy>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return ComputeReciprocalStoppingTimeKwok(state.rhoGas, state.rhoDust, state.relativeVelocityMagnitude, state.soundSpeed, {grain_radius},
						 {grain_density},
						 /*enable_supersonic_correction=*/true);
}

template <> void QuokkaSimulation<TurbulentDustPhy>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	using Hydro = HydroSystem<TurbulentDustPhy>;
	auto const state = grid_elem.array_;
	amrex::ParallelFor(grid_elem.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < Physics_Indices<TurbulentDustPhy>::nvarTotal_cc; ++n) {
			state(i, j, k, n) = 0.0;
		}
		state(i, j, k, Hydro::density_index) = gas_density;
		state(i, j, k, Hydro::dustDensity_index) = dust_to_gas * gas_density;
	});
}

template <> auto QuokkaSimulation<TurbulentDustPhy>::ComputeStatistics() -> std::map<std::string, amrex::Real>
{
	auto const sigma = quokka::turbulence::calculate_dispersion<TurbulentDustPhy>(state_new_cc_[0]).volume_dispersion;
	return {{"Mach_V", std::hypot(sigma[0], sigma[1], sigma[2]) / sound_speed}};
}

auto problem_main() -> int
{
	amrex::Real alpha_hl = 0.0;
	amrex::ParmParse const pp("problem");
	pp.get("alpha_hl", alpha_hl);
	if (!std::isfinite(alpha_hl) || alpha_hl <= 0.0) {
		amrex::Abort("problem.alpha_hl must be finite and positive.");
	}
	// Hopkins & Lee (2016), Eq. (3), for a unit box with fixed initial mean gas density.
	grain_radius = alpha_hl * gas_density / grain_density;

	QuokkaSimulation<TurbulentDustPhy> sim;

	// Probe the same drag callback used by the solver at zero and sonic drift.
	using Dust = DustSources<TurbulentDustPhy>;
	amrex::Gpu::Buffer<amrex::Real> rates(2);
	auto *const rate = rates.data();
	amrex::ParallelFor(2, [=] AMREX_GPU_DEVICE(int n) {
		Dust::DustCoefficientState const state{gas_density, {dust_to_gas * gas_density}, {n * sound_speed}, sound_speed};
		rate[n] = Dust::ComputeReciprocalStoppingTime(state)[0];
	});
	rates.copyToHost();
	auto const ts0 = std::sqrt(std::numbers::pi / 8.0) * alpha_hl / sound_speed;
	auto const sonic_factor = std::sqrt(1.0 + 9.0 * std::numbers::pi / 128.0);
	constexpr double tolerance = std::max(1.e-12, 32.0 * std::numeric_limits<amrex::Real>::epsilon());
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(rates[0] * ts0 - 1.0) < tolerance && std::abs(rates[1] * ts0 - sonic_factor) < tolerance,
					 "Inconsistent Kwok stopping time at zero or sonic drift.");
	amrex::Print() << "alpha_hl = " << alpha_hl << ", grain radius = " << grain_radius << ", grain density = " << grain_density
		       << ", initial dust/gas = " << dust_to_gas << "\n"
		       << "Initial stopping time = " << 1.0 / rates[0] << " (expected " << ts0 << ")\n"
		       << "GIRK = " << quokka::dust::girkSchemeName(sim.dustGirkScheme_)
		       << ", coefficient iteration = " << sim.dustCoefficientIteration_.enabled << "\n";

	sim.setInitialConditions();
	sim.evolve();

	auto const &state = sim.state_new_cc_[0];
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.is_finite(0, state.nComp()), "Non-finite final gas or dust state.");
	return 0;
}
