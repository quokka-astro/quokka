// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testMHDBorisJeans.cpp
/// \brief A Jeans wave along a uniform magnetic field, with self-gravity and the Boris correction (see hydro/boris.hpp).
///
/// A uniform gas (density rho0, isothermal-like sound speed c_s = 1, uniform Bx = B0) at rest, with a density
/// perturbation eps cos(k x) along x, k = 2 pi. The wave is a sound wave along the field, so the field does not act on
/// it; with the global Boris correction the extra inertia rho_A = B0^2 / c_B0^2 is uniform, and with every momentum
/// source acting on (rho + rho_A) u the linear dispersion relation is
///   omega^2 = (c_s^2 k^2 - 4 pi G rho0) / gamma_A,     gamma_A = 1 + rho_A / rho0,
/// with the Jeans length of ideal MHD. (A gravity kick of rho u instead gives c_s^2 k^2 / gamma_A - 4 pi G rho0, under
/// which a stable wave grows.) The test compares the amplitude of the mode at the end, (2 / N) sum (rho / rho0 - 1)
/// cos(k x) / eps, with cos(omega t) (omega^2 > 0) or cosh(sqrt(-omega^2) t) (omega^2 < 0).

#include <cmath>
#include <string>

#include "AMReX_ParmParse.H"

#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "physics_info.hpp"

struct MHDBorisJeans {};

template <> struct quokka::EOS_Traits<MHDBorisJeans> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct Physics_Traits<MHDBorisJeans> : DefaultPhysicsTraits {
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_mhd_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr double gravitational_constant = M_PI / 4.0; // k_J / k = 1/2 at rho0 = 1, c_s = 1, k = 2 pi
};

namespace
{
struct Problem {
	double rho0 = 1.0;	   // background density
	double B0 = 2.0;	   // field along x
	double eps = 1.0e-4;	   // relative density amplitude
	double gamma_A = 1.0;	   // gamma_A of the background (1 without the Boris correction)
	double error_tol = -1.;	   // fail if |amplitude / linear - 1| exceeds this (no check if negative)
	std::string label = "run"; //
};
Problem prob; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

constexpr double k_wave = 2.0 * M_PI;

// omega^2 of the linear dispersion relation of the time-weighted Boris system
auto omegaSquared(Problem const &p) -> double
{
	const double cs = 1.0;
	const double G = Physics_Traits<MHDBorisJeans>::gravitational_constant;
	return ((cs * cs * k_wave * k_wave) - (4.0 * M_PI * G * p.rho0)) / p.gamma_A;
}
} // namespace

template <> void QuokkaSimulation<MHDBorisJeans>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const int ncomp_cc = Physics_Indices<MHDBorisJeans>::nvarTotal_cc;
	const double rho0 = prob.rho0;
	const double eps = prob.eps;
	const double B0 = prob.B0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		constexpr double gamma = quokka::EOS_Traits<MHDBorisJeans>::gamma;
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double rho = rho0 * (1.0 + eps * std::cos(k_wave * x));
		const double P = (rho0 / gamma) * std::pow(rho / rho0, gamma); // adiabatic, c_s = 1 in the background
		const double Eint = P / (gamma - 1.0);
		for (int n = 0; n < ncomp_cc; ++n) {
			state_cc(i, j, k, n) = 0.;
		}
		state_cc(i, j, k, HydroSystem<MHDBorisJeans>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<MHDBorisJeans>::energy_index) = Eint + 0.5 * B0 * B0;
		state_cc(i, j, k, HydroSystem<MHDBorisJeans>::internalEnergy_index) = Eint;
	});
}

template <> void QuokkaSimulation<MHDBorisJeans>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const quokka::direction dir = grid_elem.dir_;
	const double B0 = prob.B0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		state_fc(i, j, k, Physics_Indices<MHDBorisJeans>::mhdFirstIndex) = (dir == quokka::direction::x) ? B0 : 0.0;
	});
}

template <> void QuokkaSimulation<MHDBorisJeans>::computeAfterEvolve(amrex::Vector<amrex::Real> & /*initSumCons*/)
{
	// amplitude of the cos(k x) mode of the density, relative to the initial one
	const auto dx = Geom(0).CellSizeArray();
	const auto prob_lo = Geom(0).ProbLoArray();
	const double rho0 = prob.rho0;
	auto const &cons = state_new_cc_[0].const_arrays();
	amrex::Real proj = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{}, state_new_cc_[0], amrex::IntVect(0),
					    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real> {
						    const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
						    const double rho = cons[b](i, j, k, HydroSystem<MHDBorisJeans>::density_index);
						    return {(rho / rho0 - 1.0) * std::cos(k_wave * x)};
					    });
	amrex::ParallelDescriptor::ReduceRealSum(proj);
	const auto n_cells = static_cast<double>(Geom(0).Domain().numPts());
	const double amplitude = 2.0 * proj / n_cells / prob.eps;

	const double t = tNew_[0];
	const double w2 = omegaSquared(prob);
	const double linear = (w2 > 0.0) ? std::cos(std::sqrt(w2) * t) : std::cosh(std::sqrt(-w2) * t);
	const double rel_err = std::abs(amplitude / linear - 1.0);
	amrex::Print() << "BORIS_JEANS_SUMMARY label=" << prob.label << " steps=" << istep[0] << " t=" << t << " gamma_A=" << prob.gamma_A << " omega2=" << w2
		       << " amplitude=" << amplitude << " linear=" << linear << " rel_error=" << rel_err << "\n";
	if (prob.error_tol >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rel_err < prob.error_tol, "MHDBorisJeans: the mode amplitude differs from the linear solution.");
	}
}

auto problem_main() -> int
{
	amrex::ParmParse const pp("problem");
	pp.query("rho0", prob.rho0);
	pp.query("B0", prob.B0);
	pp.query("eps", prob.eps);
	pp.query("error_tol", prob.error_tol);
	pp.query("label", prob.label);

	// gamma_A of the uniform background under the global correction: 1 + B0^2 / (rho0 c_B0^2)
	amrex::ParmParse const mhd("mhd");
	std::string boris_mode = "none";
	mhd.query("boris_correction", boris_mode);
	if (boris_mode != "none") {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(boris_mode == "global", "MHDBorisJeans: the reference solution needs mhd.boris_correction = global.");
		double c_B0 = NAN;
		mhd.get("boris_speed", c_B0);
		prob.gamma_A = 1.0 + prob.B0 * prob.B0 / (prob.rho0 * c_B0 * c_B0);
	}

	QuokkaSimulation<MHDBorisJeans> sim;
	sim.setInitialConditions();
	sim.evolve();
	return 0;
}
