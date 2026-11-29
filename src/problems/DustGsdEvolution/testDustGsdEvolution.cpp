// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include "QuokkaSimulation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numbers>

struct DustGsdEvolution {
};
template <> struct Physics_Traits<DustGsdEvolution> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr bool is_dust_gsd_enabled = true;
	static constexpr int nDustGroups = 6;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1;
};
template <> struct DustGsdTraits<DustGsdEvolution> {
	static constexpr int nMaterials = 2;
	static constexpr std::array<int, 2> binsPerMaterial{3, 3};
};
template <> struct quokka::EOS_Traits<DustGsdEvolution> {
	static constexpr double mean_molecular_weight = 1;
	static constexpr double gamma = 5. / 3.;
};

// Runtime input shared with GPU source callbacks.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED amrex::Real dragStrength = 0;
template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGsdEvolution>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	auto alpha = ComputeReciprocalStoppingTimeKwokGsd(state, true);
	for (auto &rate : alpha) {
		rate *= dragStrength;
	}
	return alpha;
}

namespace
{
using Indices = Physics_Indices<DustGsdEvolution>;
using Sources = DustGsdSources<DustGsdEvolution>;
using Real = amrex::Real;
constexpr int dust = Indices::dustFirstIndex;
constexpr int stride = Indices::numDustVarsPerGroup;

// Compute volume-averaged quantities for the conservation checks.
auto Totals(amrex::MultiFab const &state) -> std::array<Real, 9>
{
	amrex::MultiFab values(state.boxArray(), state.DistributionMap(), 9, 0);
	auto const u = state.const_arrays();
	auto const out = values.arrays();
	amrex::ParallelFor(values, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		for (int n = 0; n < 9; ++n) {
			out[b](i, j, k, n) = 0;
		}
		out[b](i, j, k, 6) = u[b](i, j, k, HydroSystem<DustGsdEvolution>::energy_index);
		out[b](i, j, k, 8) = u[b](i, j, k, HydroSystem<DustGsdEvolution>::x1Momentum_index);
		out[b](i, j, k, 7) = u[b](i, j, k, HydroSystem<DustGsdEvolution>::internalEnergy_index);
		for (int g = 0; g < 6; ++g) {
			int const c = dust + stride * g;
			Real const rho = u[b](i, j, k, c);
			out[b](i, j, k, g / 3) += rho;
			out[b](i, j, k, 2 + g / 3) += u[b](i, j, k, c + 4);
			out[b](i, j, k, 4 + g / 3) += u[b](i, j, k, c + 1);
			if (rho > 0) {
				for (int d = 0; d < 3; ++d) {
					Real const p = u[b](i, j, k, c + 1 + d);
					out[b](i, j, k, 6) += 0.5 * p * (p / rho);
				}
			}
		}
	});
	std::array<Real, 9> totals{};
	Real const cells = static_cast<Real>(state.boxArray().numPts());
	for (int n = 0; n < 9; ++n) {
		totals[n] = values.sum(n) / cells;
	}
	return totals;
}

} // namespace

template <> void QuokkaSimulation<DustGsdEvolution>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	auto const state = grid_elem.array_;
	amrex::ParallelFor(grid_elem.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < Indices::nvarTotal_cc; ++n) {
			state(i, j, k, n) = 0;
		}
		state(i, j, k, HydroSystem<DustGsdEvolution>::density_index) = 1;
		state(i, j, k, HydroSystem<DustGsdEvolution>::energy_index) = 1.5;
		state(i, j, k, HydroSystem<DustGsdEvolution>::internalEnergy_index) = 1.5;
		for (int s = 0; s < 2; ++s) {
			for (int bin = 1; bin < 3; ++bin) {
				int const c = dust + stride * (3 * s + bin);
				Real const mass = bin == 1 ? 2 : 16;
				Real const velocity = bin == 1 ? 0.3 : -0.2;
				state(i, j, k, c) = 0.01;
				state(i, j, k, c + 1) = 0.01 * velocity;
				state(i, j, k, c + 4) = 0.01 / mass;
			}
		}
	});
}

auto problem_main() -> int
{
	amrex::ParmParse("problem").query("drag", dragStrength);
	QuokkaSimulation<DustGsdEvolution> sim;
	sim.setInitialConditions();
	int failures = 0;
	namespace gsd = quokka::dust::gsd;
	auto const spectrum =
	    gsd::ReconstructBin({.number_ = 1, .density_ = 3.75, .momentum_ = {}}, {.lower_ = 1, .upper_ = 2, .grainDensity_ = 3 / (4 * gsd::pi)});
	gsd::BinMoments moments{};
	if (spectrum.status_ != gsd::Status::success || gsd::ComputeMoments(spectrum.spectrum_, moments) != gsd::Status::success) {
		return 1;
	}
	failures += static_cast<int>(!(std::abs(gsd::ComputeDragRadius(moments) - 45. / 28.) <= 1.e-10));
	DustSources<DustGsdEvolution>::DustCoefficientState coefficient{};
	coefficient.rhoGas = 1;
	coefficient.soundSpeed = 1;
	coefficient.rhoDust[0] = 1;
	coefficient.dragRadius[0] = gsd::ComputeDragRadius(moments);
	coefficient.grainDensity[0] = 3 / (4 * gsd::pi);
	auto const alpha = DustSources<DustGsdEvolution>::ComputeReciprocalStoppingTimeKwokGsd(coefficient, false);
	Real const expected = 2 * std::numbers::sqrt2_v<Real> / (std::sqrt(gsd::pi * (5. / 3.)) * (3 / (4 * gsd::pi)) * (45. / 28.));
	failures += static_cast<int>(!(std::abs(alpha[0] / expected - 1) <= 1.e-10) || alpha[1] != 0);
	auto const point = gsd::ReconstructBin({.number_ = 1, .density_ = 8, .momentum_ = {}}, {.lower_ = 1, .upper_ = 2, .grainDensity_ = 3 / (4 * gsd::pi)});
	if (point.status_ != gsd::Status::success || gsd::ComputeMoments(point.spectrum_, moments) != gsd::Status::success) {
		return 1;
	}
	failures += static_cast<int>(!(std::abs(gsd::ComputeDragRadius(moments) - 2) <= 1.e-12));

	sim.evolve();
	Real stopTime = 0;
	amrex::ParmParse().get("stop_time", stopTime);
	failures += static_cast<int>(!std::isfinite(sim.tNew_[0]) || std::abs(sim.tNew_[0] - stopTime) > 1.e-12);
	auto const &state = sim.getNewMF_cc()[0];
	auto const totals = Totals(state);
	auto const &budget = sim.gsd_.acceptedBudget_;
	Real escapedKineticEnergy = 0;
	Real collisionDissipation = 0;
	Real maxError = 0;
	for (Real const value : totals) {
		failures += static_cast<int>(!std::isfinite(value));
	}
	for (auto const &material : budget) {
		for (Real const value : material) {
			failures += static_cast<int>(!std::isfinite(value));
		}
	}
	Real const numberBalance = totals[2] + budget[0][Sources::belowNumber] + budget[0][Sources::aboveNumber] + budget[0][Sources::coagulationEvents];
	maxError = std::max(maxError, std::abs(numberBalance - 0.005625));
	for (int s = 0; s < 2; ++s) {
		Real const mass = totals[s] + budget[s][Sources::belowMass] + budget[s][Sources::aboveMass];
		Real const px = totals[4 + s] + budget[s][Sources::belowPx] + budget[s][Sources::abovePx];
		maxError = std::max(maxError, std::abs(mass - 0.02));
		if (dragStrength == 0.0) {
			maxError = std::max(maxError, std::abs(px - 0.001));
		}
		escapedKineticEnergy += budget[s][Sources::escapedKineticEnergy];
		collisionDissipation += budget[s][Sources::collisionDissipation];
	}
	maxError = std::max(maxError, std::abs(totals[6] + escapedKineticEnergy - 1.5013));
	if (dragStrength == 0.0) {
		maxError = std::max(maxError, std::abs(totals[7] - collisionDissipation - 1.5));
	} else {
		Real momentum = totals[8] + totals[4] + totals[5];
		for (int material = 0; material < 2; ++material) {
			momentum += budget[material][Sources::belowPx] + budget[material][Sources::abovePx];
		}
		maxError = std::max(maxError, std::abs(momentum - 0.002));
		failures += static_cast<int>(totals[8] <= 0 || totals[7] <= 1.5 + collisionDissipation);
	}
	failures += static_cast<int>(maxError > (dragStrength != 0.0 ? 2.e-8 : 2.e-11));
	failures += static_cast<int>(!(budget[0][Sources::coagulationEvents] > 0) || budget[0][Sources::shatteringEvents] != 0);
	failures += static_cast<int>(!(budget[1][Sources::shatteringEvents] > 0) || budget[1][Sources::coagulationEvents] != 0);
	failures += static_cast<int>(!(budget[1][Sources::belowMass] > 0) || !(collisionDissipation > 0));
	amrex::Print() << "GSD evolve: budget error=" << maxError << ", collision dissipation=" << collisionDissipation
		       << ", escaped kinetic energy=" << escapedKineticEnergy << ", failures=" << failures << '\n';
	std::array<Real, Indices::nvarTotal_cc> means{};
	for (int n = 0; n < state.nComp(); ++n) {
		means[n] = state.sum(n) / static_cast<Real>(state.boxArray().numPts());
		failures += static_cast<int>(!std::isfinite(means[n]));
	}
	if (amrex::ParallelDescriptor::IOProcessor()) {
		std::ofstream output("evolution.csv");
		output << std::setprecision(17) << "name,value\n" << "time," << sim.tNew_[0] << '\n';
		for (int n = 0; n < state.nComp(); ++n) {
			output << "state_" << n << ',' << means[n] << '\n';
		}
		for (int s = 0; s < 2; ++s) {
			for (int n = 0; n < Sources::nDiagnostics; ++n) {
				output << "material" << s << '_' << Sources::diagnosticNames[n] << ',' << budget[s][n] << '\n';
			}
		}
		failures += static_cast<int>(!output.good());
	}
	return failures == 0 ? 0 : 1;
}
