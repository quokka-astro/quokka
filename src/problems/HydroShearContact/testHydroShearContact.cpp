// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testHydroShearContact.cpp
/// \brief Advect a one-cell transition in density and transverse velocity with uniform pressure.

#include "AMReX_MultiFab.H"
#include "AMReX_Print.H"
#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "util/fundamental_constants.hpp"
#include <array>
#include <cmath>

struct ShearContactProblem {};

template <> struct quokka::EOS_Traits<ShearContactProblem> {
	static constexpr double gamma = 5.0 / 3.0;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct HydroSystem_Traits<ShearContactProblem> {
	static constexpr bool reconstruct_eint = false;
	static constexpr bool use_ppm_shear_limiter = true;
};

template <> struct Physics_Traits<ShearContactProblem> : DefaultPhysicsTraits {
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr bool is_hydro_enabled = true;
};

namespace
{
using ShearHydro = HydroSystem<ShearContactProblem>;
constexpr int donor = 31;
constexpr double vx = 3.0;
constexpr double thermal = 0.6 / (quokka::EOS_Traits<ShearContactProblem>::gamma - 1.0);

auto totals(amrex::MultiFab const &s) -> std::array<double, 5>
{
	return {s.sum(ShearHydro::density_index), s.sum(ShearHydro::x1Momentum_index), s.sum(ShearHydro::x2Momentum_index), s.sum(ShearHydro::x3Momentum_index),
		s.sum(ShearHydro::energy_index)};
}

auto cellThermalEnergy(amrex::MultiFab const &s, int i) -> double
{
	// The solution is uniform in y and z. The two cells may belong to different ranks.
	amrex::IntVect const index{i, 0, 0};
	amrex::Box const cell(index, index);
	double const rho = s.sum(cell, ShearHydro::density_index);
	double const mx = s.sum(cell, ShearHydro::x1Momentum_index);
	double const my = s.sum(cell, ShearHydro::x2Momentum_index);
	double const mz = s.sum(cell, ShearHydro::x3Momentum_index);
	return s.sum(cell, ShearHydro::energy_index) - 0.5 * (mx * mx + my * my + mz * mz) / rho;
}

// Average the conserved fields before subtracting the resolved kinetic energy.
// The unresolved transverse velocity variance contributes even at constant pressure.
auto exactThermalEnergy(double fraction, double rhoLeft, double rhoRight, double deltaVy) -> double
{
	double const a = fraction * rhoLeft;
	double const b = (1.0 - fraction) * rhoRight;
	return thermal + 0.5 * a * b / (a + b) * deltaVy * deltaVy;
}
} // namespace

template <> void QuokkaSimulation<ShearContactProblem>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	auto const state = grid.array_;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
		double const rho = i < donor ? 1.0 : (i == donor ? 4.0 : 16.0);
		double const vy = i < donor ? -1.5 : (i == donor ? 0.0 : 9.0);
		state(i, j, k, ShearHydro::density_index) = rho;
		state(i, j, k, ShearHydro::x1Momentum_index) = rho * vx;
		state(i, j, k, ShearHydro::x2Momentum_index) = rho * vy;
		state(i, j, k, ShearHydro::x3Momentum_index) = 0.0;
		state(i, j, k, ShearHydro::energy_index) = thermal + 0.5 * rho * (vx * vx + vy * vy);
		state(i, j, k, ShearHydro::internalEnergy_index) = thermal;
	});
}

auto problem_main() -> int
{
	QuokkaSimulation<ShearContactProblem> sim;
	sim.setInitialConditions();
	auto const initial = totals(sim.state_new_cc_[0]);
	sim.evolve();
	auto const &state = sim.state_new_cc_[0];
	auto const final = totals(state);
	for (std::size_t n = 0; n < initial.size(); ++n) {
		if (!(std::abs(final[n] - initial[n]) <= 1.e-10 * (1.0 + std::abs(initial[n])))) {
			amrex::Print() << "Conservation failure in component " << n << ": " << initial[n] << " -> " << final[n] << '\n';
			return 1;
		}
	}

	double const fraction = vx * sim.tNew_[0] / sim.Geom(0).CellSize(0);
	double const left = cellThermalEnergy(state, donor);
	double const right = cellThermalEnergy(state, donor + 1);
	double const leftRef = exactThermalEnergy(fraction, 1.0, 4.0, 1.5);
	double const rightRef = exactThermalEnergy(fraction, 4.0, 16.0, 9.0);
	amrex::Print() << "Donor energy " << left << " (exact " << leftRef << "), receiver energy " << right << " (exact " << rightRef << ")\n";
	// Check both sides: correcting the donor alone can overheat the receiver.
	constexpr double tolerance = 0.02;
	bool const passed = std::abs(fraction - 0.0375) < 1.e-12 && std::abs(left / leftRef - 1.0) < tolerance && std::abs(right / rightRef - 1.0) < tolerance;
	return passed ? 0 : 1;
}
