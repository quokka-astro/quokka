// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include "QuokkaSimulation.hpp"
#include <cmath>

struct DustVacuum {
};
template <> struct Physics_Traits<DustVacuum> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr int nDustGroups = 2;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1;
};
template <> struct quokka::EOS_Traits<DustVacuum> {
	static constexpr double mean_molecular_weight = 1;
	static constexpr double gamma = 5. / 3.;
};
namespace
{
using DustHydro = HydroSystem<DustVacuum>;
using Indices = Physics_Indices<DustVacuum>;
constexpr int dust = Indices::dustFirstIndex;
constexpr int stride = Indices::numDustVarsPerGroup;
static_assert(stride == 4);
} // namespace

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustVacuum>::ComputeReciprocalStoppingTime([[maybe_unused]] DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	// A finite drag coefficient must not make an empty group affect the gas.
	return {1000, 1};
}

template <> void QuokkaSimulation<DustVacuum>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	int scenario = 0;
	amrex::ParmParse("problem").get("scenario", scenario);
	auto const u = grid_elem.array_;
	auto const dx = Geom(0).CellSizeArray();
	auto const lo = Geom(0).ProbLoArray();
	amrex::ParallelFor(grid_elem.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < Indices::nvarTotal_cc; ++n) {
			u(i, j, k, n) = 0;
		}
		amrex::Real velocity = 0.5;
		if (scenario == 3) {
			velocity = 0;
		} else if (scenario == 2) {
			velocity = 1;
		}
		u(i, j, k, DustHydro::density_index) = 1;
		u(i, j, k, DustHydro::x1Momentum_index) = velocity;
		u(i, j, k, DustHydro::internalEnergy_index) = 1.5;
		u(i, j, k, DustHydro::energy_index) = 1.5 + 0.5 * velocity * velocity;
		amrex::Real const x = lo[0] + (i + 0.5) * dx[0];
		amrex::Real const rho = (scenario == 1 || (scenario == 2 && x >= 0.25 && x < 0.5)) ? 1 : 0;
		u(i, j, k, dust + stride) = rho;
		u(i, j, k, dust + stride + 1) = rho * (scenario == 1 ? -0.5 : 1);
	});
}

auto problem_main() -> int
{
	int scenario = 0;
	amrex::ParmParse("problem").get("scenario", scenario);
	amrex::Real floor = 0;
	amrex::ParmParse("dust").get("density_floor", floor);
	QuokkaSimulation<DustVacuum> sim;
	sim.setInitialConditions();
	const auto &initial = sim.getNewMF_cc()[0];
	amrex::Real const mass = initial.sum(dust + stride);
	amrex::Real const momentum = initial.sum(DustHydro::x1Momentum_index) + initial.sum(dust + stride + 1);

	// Check invalid conserved states without evolving them or applying a density floor.
	amrex::MultiFab invalid(initial.boxArray(), initial.DistributionMap(), initial.nComp(), 0);
	amrex::MultiFab flags(initial.boxArray(), initial.DistributionMap(), 1, 0);
	amrex::MultiFab::Copy(invalid, initial, 0, 0, initial.nComp(), 0);
	auto const bad = invalid.arrays();
	auto const f = flags.arrays();
	amrex::ParallelFor(flags, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		bad[b](i, j, k, dust) = 0;
		bad[b](i, j, k, dust + 1) = 1;
		int errors = static_cast<int>(DustHydro::isStateValid(bad[b], i, j, k));
		bad[b](i, j, k, dust) = -1;
		bad[b](i, j, k, dust + 1) = 0;
		errors += static_cast<int>(DustHydro::isStateValid(bad[b], i, j, k));
		f[b](i, j, k, 0) = errors;
	});
	int failures = static_cast<int>(flags.norm0(0) != 0);
	sim.evolve();
	auto const &state = sim.getNewMF_cc()[0];
	auto const u = state.const_arrays();
	amrex::Real const time = sim.tNew_[0];
	amrex::Real const decay = std::exp(-2 * time);
	amrex::MultiFab checks(state.boxArray(), state.DistributionMap(), 3, 0);
	auto const out = checks.arrays();
	auto const dx = sim.Geom(0).CellSizeArray();
	auto const lo = sim.Geom(0).ProbLoArray();
	amrex::ParallelFor(checks, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		int errors = static_cast<int>(!DustHydro::isStateValid(u[b], i, j, k));
		for (int n = 0; n < Indices::nvarTotal_cc; ++n) {
			errors += static_cast<int>(!std::isfinite(u[b](i, j, k, n)));
		}
		errors += static_cast<int>(u[b](i, j, k, dust) != floor);
		amrex::Real error = 0;
		for (int d = 1; d <= 3; ++d) {
			errors += static_cast<int>(u[b](i, j, k, dust + d) != 0);
		}
		if (scenario == 0 || scenario == 3) {
			errors += static_cast<int>(u[b](i, j, k, dust + stride) != floor);
			for (int d = 1; d <= 3; ++d) {
				errors += static_cast<int>(u[b](i, j, k, dust + stride + d) != 0);
			}
		}
		if (scenario != 2) {
			amrex::Real gasVelocity = 0.5;
			amrex::Real gasEnergy = 1.625;
			if (scenario == 1) {
				gasVelocity = 0.5 * decay;
				gasEnergy = 1.75 - 0.125 * decay * decay;
			} else if (scenario == 3) {
				gasVelocity = 0;
				gasEnergy = 1.5;
			}
			error += std::abs(u[b](i, j, k, DustHydro::density_index) - 1);
			error += std::abs(u[b](i, j, k, DustHydro::x1Momentum_index) - gasVelocity);
			error += std::abs(u[b](i, j, k, DustHydro::energy_index) - gasEnergy);
			error += std::abs(u[b](i, j, k, dust + stride) - (scenario == 1 ? 1 : floor));
			error += std::abs(u[b](i, j, k, dust + stride + 1) - (scenario == 1 ? -0.5 * decay : 0));
		}
		amrex::Real const x = lo[0] + (i + 0.5) * dx[0];
		out[b](i, j, k, 0) = errors;
		out[b](i, j, k, 1) = error;
		out[b](i, j, k, 2) = x >= 0.5 ? u[b](i, j, k, dust + stride) : 0;
	});
	failures += static_cast<int>(checks.norm0(0) != 0 || checks.norm0(1) > 1.e-6);
	if (scenario != 3) {
		failures += static_cast<int>(std::abs(state.sum(dust + stride) - mass) > 1.e-10 * std::max(static_cast<amrex::Real>(1), mass));
		failures += static_cast<int>(std::abs(state.sum(DustHydro::x1Momentum_index) + state.sum(dust + stride + 1) - momentum) >
					     1.e-10 * std::max(static_cast<amrex::Real>(1), std::abs(momentum)));
	}
	if (scenario == 2) {
		failures += static_cast<int>(checks.sum(2) <= 0);
	}
	amrex::Print() << "Dust vacuum scenario=" << scenario << " error=" << checks.norm0(1) << " failures=" << failures << '\n';
	return failures == 0 ? 0 : 1;
}
