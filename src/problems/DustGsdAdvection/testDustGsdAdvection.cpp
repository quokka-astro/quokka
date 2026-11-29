// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include "AMReX_GpuMemory.H"
#include "QuokkaSimulation.hpp"
#include "dust/dustRiemannSolver.hpp"
#include "util/fextract.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

struct DustGsdAdvection {
};
template <> struct Physics_Traits<DustGsdAdvection> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr bool is_dust_gsd_enabled = true;
	static constexpr int nDustGroups = 3;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1;
};
template <> struct DustGsdTraits<DustGsdAdvection> {
	static constexpr int nMaterials = 2;
	static constexpr std::array<int, 2> binsPerMaterial{2, 1};
};
template <> struct quokka::EOS_Traits<DustGsdAdvection> {
	static constexpr double mean_molecular_weight = 1;
	static constexpr double gamma = 5. / 3.;
};

namespace
{
using Indices = Physics_Indices<DustGsdAdvection>;
constexpr int dust = Indices::dustFirstIndex;
constexpr int stride = Indices::numDustVarsPerGroup;
static_assert(stride == 5 && Indices::radFirstIndex == dust + 15);
struct FixedGrains {
};
static_assert(Physics_Indices<FixedGrains>::numDustVarsPerGroup == 4);

AMREX_GPU_HOST_DEVICE auto NumberProfile(amrex::Real x) -> amrex::Real { return (1 + 0.2 * std::cos(2 * M_PI * x)) / (2 + 0.2 * std::sin(2 * M_PI * x)); }

// Exercise a moment-limited cell with nonzero, independently limited velocity slopes.
auto ReconstructionChecks() -> int
{
	amrex::Box const box(amrex::IntVect(0), amrex::IntVect(AMREX_D_DECL(2, 0, 0)));
	amrex::BoxArray const boxes(box);
	amrex::DistributionMapping const distribution(boxes);
	amrex::MultiFab primitive(boxes, distribution, Indices::nvarTotal_cc, 1);
	amrex::MultiFab left(boxes, distribution, Indices::nvarTotal_cc, 1);
	amrex::MultiFab right(boxes, distribution, Indices::nvarTotal_cc, 1);
	primitive.setVal(0);
	auto const q = primitive.arrays();
	amrex::ParallelFor(primitive, amrex::IntVect(1), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		int const cell = std::min(2, std::max(0, i));
		amrex::GpuArray<amrex::Real, 3> const rho{0.1, 1.1, 4};
		amrex::GpuArray<amrex::Real, 3> const number{0.1, 1, 1.01};
		q[b](i, j, k, dust) = rho[cell];
		q[b](i, j, k, dust + 4) = number[cell];
		q[b](i, j, k, dust + 1) = cell;
		q[b](i, j, k, dust + 2) = 2 * cell;
		q[b](i, j, k, dust + 3) = -cell;
	});
	DustSystem<DustGsdAdvection>::ReconstructGsdInterfaces<FluxDir::X1>(primitive, left, right, 0, 2, {1, 8, 8, 64, 64, 512});
	amrex::MultiFab errors(boxes, distribution, 1, 0);
	auto const l = left.const_arrays();
	auto const r = right.const_arrays();
	auto const e = errors.arrays();
	amrex::ParallelFor(errors, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		e[b](i, j, k) = 0;
		if (i == 1) {
			amrex::Real const theta = 0.2 / 0.99;
			amrex::Real error = 0;
			amrex::GpuArray<amrex::Real, 3> const velocitySlope{1, 2, -1};
			for (int d = 0; d < 3; ++d) {
				error += std::abs(l[b](2, j, k, dust + 1 + d) - 1.5 * velocitySlope[d]);
				error += std::abs(r[b](1, j, k, dust + 1 + d) - 0.5 * velocitySlope[d]);
			}
			error += std::abs(l[b](2, j, k, dust) - (1.1 + 0.5 * theta));
			error += std::abs(l[b](2, j, k, dust + 4) - (1 + 0.005 * theta));
			error += std::abs(r[b](1, j, k, dust) - (1.1 - 0.5 * theta));
			error += std::abs(r[b](1, j, k, dust + 4) - (1 - 0.005 * theta));
			e[b](i, j, k) = std::isfinite(error) ? error : 1;
		}
	});
	return errors.norm0() > 1.e-12 ? 1 : 0;
}

auto NumberFluxCheck() -> int
{
	// Equal opposing mass fluxes need not cancel the number flux.
	amrex::Gpu::DeviceScalar<int> failure(0);
	int *result = failure.dataPtr();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*unused*/) {
		quokka::DustState const left{.rho = 2, .u = 1, .v = 0, .w = 0, .numberDensity = 1};
		quokka::DustState const right{.rho = 1, .u = -2, .v = 0, .w = 0, .numberDensity = 0.25};
		auto const flux = quokka::Riemann::dustRiemannSolver<DustGsdAdvection, stride>(left, right);
		*result = static_cast<int>(flux[0] != 0 || flux[4] != 0.5);
	});
	return failure.dataValue();
}
} // namespace

template <> void QuokkaSimulation<DustGsdAdvection>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	auto const state = grid_elem.array_;
	auto const dx = Geom(0).CellSizeArray();
	auto const lo = Geom(0).ProbLoArray();
	amrex::ParallelFor(grid_elem.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		amrex::Real const x = lo[0] + (i + 0.5) * dx[0];
		for (int n = 0; n < Indices::nvarTotal_cc; ++n) {
			state(i, j, k, n) = 0;
		}
		state(i, j, k, HydroSystem<DustGsdAdvection>::density_index) = 1;
		state(i, j, k, HydroSystem<DustGsdAdvection>::x1Momentum_index) = 1;
		state(i, j, k, HydroSystem<DustGsdAdvection>::energy_index) = 2;
		state(i, j, k, HydroSystem<DustGsdAdvection>::internalEnergy_index) = 1.5;
		amrex::Real const rho = 1 + 0.2 * std::cos(2 * M_PI * x);
		amrex::Real const number = NumberProfile(x);

		state(i, j, k, dust) = rho;
		state(i, j, k, dust + 1) = rho;
		state(i, j, k, dust + 4) = number;
		// One bin stays empty; another transports a finite cloud into initially empty cells.
		amrex::Real const cloud = (x >= 0.25 && x < 0.5) ? 1 : 0;
		state(i, j, k, dust + 2 * stride) = cloud;
		state(i, j, k, dust + 2 * stride + 1) = cloud;
		state(i, j, k, dust + 2 * stride + 4) = cloud / 128;
	});
}

auto problem_main() -> int
{
	int failures = NumberFluxCheck() + ReconstructionChecks();
	QuokkaSimulation<DustGsdAdvection> sim;
	sim.setInitialConditions();
	std::array<amrex::Real, 15> initial{};
	for (int n = 0; n < 15; ++n) {
		initial[n] = sim.getNewMF_cc()[0].sum(dust + n);
	}
	sim.evolve();
	auto const &state = sim.getNewMF_cc()[0];
	for (int n = 0; n < 15; ++n) {
		amrex::Real const total = state.sum(dust + n);
		failures += static_cast<int>(!std::isfinite(total) ||
					     std::abs(total - initial[n]) > 1.e-11 * std::max(static_cast<amrex::Real>(1), std::abs(initial[n])));
	}
	amrex::MultiFab diagnostics(state.boxArray(), state.DistributionMap(), 2, 0);
	auto const u = state.const_arrays();
	auto const result = diagnostics.arrays();
	auto const dx = sim.Geom(0).CellSizeArray();
	auto const lo = sim.Geom(0).ProbLoArray();
	amrex::Real const time = sim.tNew_[0];
	amrex::Real stopTime = 0;
	amrex::ParmParse().get("stop_time", stopTime);
	failures += static_cast<int>(!std::isfinite(time) || std::abs(time - stopTime) > 1.e-12);
	amrex::ParallelFor(diagnostics, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
		amrex::Real const x = lo[0] + (i + 0.5) * dx[0] - time;
		result[box](i, j, k, 0) = std::abs(u[box](i, j, k, dust + 4) - NumberProfile(x));
		int invalid = 0;
		for (int g = 0; g < 3; ++g) {
			amrex::Real const rho = u[box](i, j, k, dust + g * stride);
			amrex::Real const number = u[box](i, j, k, dust + g * stride + 4);
			amrex::Real const lowerMass = std::pow(static_cast<amrex::Real>(8), g);
			amrex::Real const upperMass = std::pow(static_cast<amrex::Real>(8), g + 1);
			invalid += static_cast<int>(!std::isfinite(rho) || !std::isfinite(number) || number < 0 || rho < lowerMass * number ||
						    rho > upperMass * number);
			for (int d = 1; d <= 3; ++d) {
				invalid += static_cast<int>(!std::isfinite(u[box](i, j, k, dust + g * stride + d)));
			}
			if (g == 2) {
				invalid += static_cast<int>(!(std::abs(rho - 128 * number) <= 1.e-12));
			}
			if (g == 1) {
				for (int n = 0; n < stride; ++n) {
					invalid += static_cast<int>(u[box](i, j, k, dust + stride + n) != 0);
				}
			}
		}
		result[box](i, j, k, 1) = invalid;
	});
	amrex::Real const error = diagnostics.norm1(0) / static_cast<amrex::Real>(sim.Geom(0).Domain().numPts());
	failures += static_cast<int>(!std::isfinite(error) || error > 0.01 || diagnostics.norm0(1) != 0);
	amrex::Print() << "GSD advection: number L1 error=" << error << ", failures=" << failures << '\n';
	amrex::MultiFab copy(state.boxArray(), state.DistributionMap(), state.nComp(), 0);
	amrex::MultiFab::Copy(copy, state, 0, 0, state.nComp(), 0);
	auto [xs, values] = fextract(copy, sim.Geom(0), 0, 0.5);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		std::ofstream summary("advection_error.csv");
		summary << std::setprecision(17) << "time,number_l1_error\n" << time << ',' << error << '\n';
		std::ofstream output("advection.csv");
		output << std::setprecision(17) << "x,number_density,exact_number_density,cloud_density,cloud_number_density\n";
		for (decltype(xs.size()) i = 0; i < xs.size(); ++i) {
			output << xs[i] << ',' << values[dust + 4][i] << ',' << NumberProfile(xs[i] - time) << ',' << values[dust + 2 * stride][i] << ','
			       << values[dust + 2 * stride + 4][i] << '\n';
		}
		failures += static_cast<int>(!output.good() || !summary.good());
	}
	return failures == 0 ? 0 : 1;
}
