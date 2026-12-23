// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testCurrentSheet.cpp
/// \brief Defines a test problem to test magnetic reconnection in a current sheet.
///   This problem is based on the description here:
///	  https://www.astro.princeton.edu/~jstone/Athena/tests/current-sheet/current-sheet.html
/// dummy

#include <algorithm>
#include <cmath>

#include "AMReX_Array.H"
#include "AMReX_Array4.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

#include "QuokkaSimulation.hpp"
#include "grid.hpp"
#include "hydro/EOS.hpp"
#include "hydro/hydro_system.hpp"
#include "physics_info.hpp"
#include "util/BC.hpp"

struct CurrentSheet {};

template <> struct quokka::EOS_Traits<CurrentSheet> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct Physics_Traits<CurrentSheet> : DefaultPhysicsTraits {
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_mhd_enabled = true;
	static constexpr ResistivityModel resistivity_model = ResistivityModel::constant; // eta defaults to 0; no-op unless set
};

// constants
constexpr double gamma_gas = quokka::EOS_Traits<CurrentSheet>::gamma;
constexpr double beta = 0.1;
constexpr double A = 0.1;

// background states
constexpr double rho0 = 1.0;
constexpr double P0 = 0.5 * beta;

// optional low-density bands centred on x = 0 and x = +-0.5, half-way between the two sheets, in pressure balance
// (same P and |B|). They raise v_A to v_A,0 / sqrt(rho_band) away from the reconnection sites, so that they, and not the
// sheets, limit the time step. rho_band = 1 (default) leaves the standard problem unchanged.
double rho_band = 1.0;	 // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
double band_width = 0.1; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables); full width of each band
double band_edge = 0.01; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables); tanh width of the band edges

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto BandDensity(const double x, const double rho_b, const double width, const double edge) -> double
{
	// distance from the nearest band centre (0 or +-0.5)
	const double d = std::min(std::abs(x), 0.5 - std::abs(x));
	if (rho_b == rho0) {
		return rho0; // no bands: the standard problem, exactly
	}
	const double band = 0.5 * (1.0 + std::tanh((0.5 * width - d) / edge));
	// weighted sum rather than rho0 - (rho0 - rho_b) * band, which cancels to 0 for rho_b << rho0
	return ((1.0 - band) * rho0) + (band * rho_b);
}

template <> void QuokkaSimulation<CurrentSheet>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	// extract grid information
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;

	const double rho_b = rho_band;
	const double width = band_width;
	const double edge = band_edge;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
		const double vx = A * std::sin(2.0 * M_PI * y);
		const double rho = BandDensity(x, rho_b, width, edge);

		const double Ekin = 0.5 * rho * (vx * vx);
		const double Eint = P0 / (gamma_gas - 1.0);
		const double Emag = 0.5;

		state_cc(i, j, k, HydroSystem<CurrentSheet>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<CurrentSheet>::x1Momentum_index) = rho * vx;
		state_cc(i, j, k, HydroSystem<CurrentSheet>::x2Momentum_index) = 0;
		state_cc(i, j, k, HydroSystem<CurrentSheet>::x3Momentum_index) = 0;
		state_cc(i, j, k, HydroSystem<CurrentSheet>::internalEnergy_index) = Eint;
		state_cc(i, j, k, HydroSystem<CurrentSheet>::energy_index) = Eint + Ekin + Emag;
	});
}

template <> void QuokkaSimulation<CurrentSheet>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const quokka::direction dir = grid_elem.dir_;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);

		double by = NAN;
		if (std::abs(x) > 0.25) {
			by = 1.;
		} else {
			by = -1.;
		}

		// somehow this does not work -- the outputs show that x-BField is nonzero...
		if (dir == quokka::direction::x) {
			state_fc(i, j, k, Physics_Indices<CurrentSheet>::mhdFirstIndex) = 0;
		} else if (dir == quokka::direction::y) {
			state_fc(i, j, k, Physics_Indices<CurrentSheet>::mhdFirstIndex) = by;
		} else if (dir == quokka::direction::z) {
			state_fc(i, j, k, Physics_Indices<CurrentSheet>::mhdFirstIndex) = 0;
		}
	});
}

auto problem_main() -> int
{
	{
		amrex::ParmParse const pp("problem");
		pp.query("rho_band", rho_band);
		pp.query("band_width", band_width);
		pp.query("band_edge", band_edge);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rho_band > 0.0, "problem.rho_band must be > 0.");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(band_width >= 0.0, "problem.band_width must be >= 0.");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(band_edge > 0.0, "problem.band_edge must be > 0.");
	}

	const int nvars_fc = Physics_Indices<CurrentSheet>::nvarTotal_fc;
	amrex::Vector<amrex::BCRec> BCs_fc(nvars_fc);
	for (int icomp = 0; icomp < nvars_fc; ++icomp) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			BCs_fc[icomp].setLo(idim, amrex::BCType::int_dir); // periodic
			BCs_fc[icomp].setHi(idim, amrex::BCType::int_dir);
		}
	}

	QuokkaSimulation<CurrentSheet> sim;
	sim.setInitialConditions();

	if (rho_band != rho0) {
		// check the banded initial state: the density spans [rho_band, rho0] up to the tanh tails, and the
		// pressure, P = (gamma - 1) e_int, is uniform, so that the bands start in pressure balance
		const amrex::MultiFab &state = sim.getNewMF_cc()[0];
		const double rho_min = state.min(HydroSystem<CurrentSheet>::density_index);
		const double rho_max = state.max(HydroSystem<CurrentSheet>::density_index);
		const double p_min = (gamma_gas - 1.0) * state.min(HydroSystem<CurrentSheet>::internalEnergy_index);
		const double p_max = (gamma_gas - 1.0) * state.max(HydroSystem<CurrentSheet>::internalEnergy_index);
		amrex::Print() << "CurrentSheet bands: rho in [" << rho_min << ", " << rho_max << "], P in [" << p_min << ", " << p_max << "]\n";
		constexpr double rel_tol = 1.0e-3;
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(rho_min - rho_band) <= rel_tol * rho_band, "band density does not reach problem.rho_band");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(rho_max - rho0) <= rel_tol * rho0, "density away from the bands is not rho0");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(p_min - P0) <= 1.0e-12 * P0 && std::abs(p_max - P0) <= 1.0e-12 * P0,
						 "the initial pressure is not uniform");
	}

	sim.evolve();
	return 0;
}
