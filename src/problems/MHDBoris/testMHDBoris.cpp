// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testMHDBoris.cpp
/// \brief Tests of the (adaptive) Boris correction of MHD (see hydro/boris.hpp).
///
/// problem.setup selects one of four problems:
///   wave   : a linear Alfven wave (along B) or fast wave (across B) on a uniform background that moves along the
///            wave vector. The exact solution is the eigenmode of the Boris system with speed lambda, the root of
///            (gamma_A lambda - u0)(lambda - u0) = c_k^2. Checks the L1 error against the exact solution.
///   pulse  : a dense region and a low-density region in pressure balance, uniform Bx. An Alfven pulse travels in
///            the dense region; the low-density region only sets the time step. Reference: the pulse moves at the
///            ideal Alfven speed of the dense region.
///   tube   : the Brio & Wu shock tube.
///   vortex : the Orszag-Tang vortex (in the x-y plane).
/// Every run writes the final state of the k = 0 plane to boris_<label>.txt and prints a one-line summary.

#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>

#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParmParse.H"

#include "QuokkaSimulation.hpp"
#include "hydro/boris.hpp"
#include "hydro/hydro_system.hpp"
#include "physics_info.hpp"

struct MHDBoris {};

template <> struct quokka::EOS_Traits<MHDBoris> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct Physics_Traits<MHDBoris> : DefaultPhysicsTraits {
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_mhd_enabled = true;
};

namespace
{
enum class Setup { wave, pulse, tube, vortex };

// problem parameters (host only; copy to local variables before use in a GPU kernel)
struct Problem {
	Setup setup = Setup::wave;
	int fast_wave = 0;	  // wave: 0 == Alfven wave along B, 1 == fast wave across B
	double u0 = 0.0;	  // wave: background flow speed along x
	double B0 = 1.0;	  // wave, pulse: field strength
	double cs = 0.5;	  // wave, pulse: sound speed (of the dense region)
	double eps = 1.0e-6;	  // wave, pulse: relative amplitude
	double noise = 0.0;	  // wave: amplitude of cell-to-cell noise, relative to eps
	double gamma_A = 1.0;	  // wave: gamma_A of the background, used for the exact solution
	double rho_low = 0.01;	  // pulse: density of the low-density region (the dense region has rho = 1)
	double x0 = 0.15;	  // pulse: initial position
	double width = 0.03;	  // pulse: width
	double error_tol = -1.;	  // wave, pulse: fail if the L1 error exceeds this (no check if negative)
	double refine_xmax = -1.; // refine the cells with x < refine_xmax (used to test the Boris correction with AMR)
	std::string label = "run";
};
Problem prob; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

// Boris statistics of level 0, accumulated over the time steps
struct BorisStats {
	double active_fraction = 0.0; // sum over steps of the fraction of cells with rho_A > 0
	double mean_gamma_A = 0.0;    // sum over steps of the volume-averaged gamma_A
	double max_gamma_A = 1.0;     // largest gamma_A of the run
	int nsteps = 0;
};
BorisStats stats; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

// primitive state {rho, vx, vy, vz, P, Bx, By, Bz}
using State = amrex::GpuArray<double, 8>;

// speed of the right-going wave of the "wave" setup
AMREX_GPU_HOST_DEVICE auto waveSpeed(Problem const &p) -> double
{
	const double vA = p.B0; // rho = 1
	const double ck = (p.fast_wave != 0) ? std::sqrt(p.cs * p.cs + vA * vA) : vA;
	return quokka::boris::CharacteristicSpeeds(p.u0, ck, p.gamma_A).second;
}

// deterministic cell-to-cell noise in [-1, 1], a function of the x-index only
AMREX_GPU_HOST_DEVICE auto cellNoise(const double x, const double dx) -> double
{
	const double s = std::sin(12.9898 * std::floor(x / dx) + 78.233) * 43758.5453;
	return 2.0 * (s - std::floor(s)) - 1.0;
}

// state at position (x, y) and time t. For wave and pulse this is the exact (linear) solution.
AMREX_GPU_HOST_DEVICE auto stateAt(Problem const &p, const double x, const double y, const double t, const double dx) -> State
{
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	State s{};
	if (p.setup == Setup::wave) {
		const double lam = waveSpeed(p);
		const double pert = p.eps * std::sin(2.0 * M_PI * (x - lam * t));
		const double P0 = p.cs * p.cs / gamma;
		if (p.fast_wave != 0) {
			// B along y: drho/rho = dBy/By = dP/(gamma P) = du/(lam - u0)
			s = {1.0 + pert, p.u0 + (lam - p.u0) * pert, 0.0, 0.0, P0 * (1.0 + gamma * pert), 0.0, p.B0 * (1.0 + pert), 0.0};
			s[0] += (t == 0.0) ? p.noise * p.eps * cellNoise(x, dx) : 0.0;
		} else {
			// B along x: dvy = -(lam - u0) dBy / Bx
			s = {1.0, p.u0, -(lam - p.u0) * pert, 0.0, P0, p.B0, p.B0 * pert, 0.0};
			s[2] += (t == 0.0) ? p.noise * p.eps * (lam - p.u0) * cellNoise(x, dx) : 0.0;
		}
	} else if (p.setup == Setup::pulse) {
		// dense region x < 0.5; the pulse moves to the right at the Alfven speed of the dense region
		const double rho = (x < 0.5) ? 1.0 : p.rho_low;
		const double vA = p.B0;
		const double xi = (x - p.x0 - vA * t) / p.width;
		const double pert = (x < 0.5) ? p.eps * std::exp(-0.5 * xi * xi) : 0.0;
		s = {rho, 0.0, -vA * pert, 0.0, p.cs * p.cs / gamma, p.B0, p.B0 * pert, 0.0};
	} else if (p.setup == Setup::tube) {
		// Brio & Wu (1988), with gamma = 5/3 as in Matsumoto et al. (2019)
		s = (x < 0.5) ? State{1.0, 0.0, 0.0, 0.0, 1.0, 0.75, 1.0, 0.0} : State{0.125, 0.0, 0.0, 0.0, 0.1, 0.75, -1.0, 0.0};
	} else {
		// Orszag & Tang (1979) on [0, 1]^2
		const double kx = 2.0 * M_PI * x;
		const double ky = 2.0 * M_PI * y;
		s = {gamma * gamma, -std::sin(ky), std::sin(kx), 0.0, gamma, -std::sin(ky), std::sin(2.0 * kx), 0.0};
	}
	return s;
}
} // namespace

template <> void QuokkaSimulation<MHDBoris>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const int ncomp_cc = Physics_Indices<MHDBoris>::nvarTotal_cc;
	const Problem p = prob;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
		// in all setups Bx does not depend on x and By does not depend on y, so the values at the cell
		// centre equal the averages of the face values
		const State s = stateAt(p, x, y, 0.0, dx[0]);
		for (int n = 0; n < ncomp_cc; ++n) {
			state_cc(i, j, k, n) = 0.;
		}
		const double Eint = s[4] / (gamma - 1.);
		state_cc(i, j, k, HydroSystem<MHDBoris>::density_index) = s[0];
		state_cc(i, j, k, HydroSystem<MHDBoris>::x1Momentum_index) = s[0] * s[1];
		state_cc(i, j, k, HydroSystem<MHDBoris>::x2Momentum_index) = s[0] * s[2];
		state_cc(i, j, k, HydroSystem<MHDBoris>::x3Momentum_index) = s[0] * s[3];
		state_cc(i, j, k, HydroSystem<MHDBoris>::energy_index) =
		    Eint + 0.5 * s[0] * (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]) + 0.5 * (s[5] * s[5] + s[6] * s[6] + s[7] * s[7]);
		state_cc(i, j, k, HydroSystem<MHDBoris>::internalEnergy_index) = Eint;
	});
}

template <> void QuokkaSimulation<MHDBoris>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const quokka::direction dir = grid_elem.dir_;
	const Problem p = prob;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
		const State s = stateAt(p, x, y, 0.0, dx[0]);
		if (dir == quokka::direction::x) {
			state_fc(i, j, k, Physics_Indices<MHDBoris>::mhdFirstIndex) = s[5];
		} else if (dir == quokka::direction::y) {
			state_fc(i, j, k, Physics_Indices<MHDBoris>::mhdFirstIndex) = s[6];
		} else {
			state_fc(i, j, k, Physics_Indices<MHDBoris>::mhdFirstIndex) = s[7];
		}
	});
}

template <> void QuokkaSimulation<MHDBoris>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	// static refinement of the region x < refine_xmax
	const auto dx = geom[lev].CellSizeArray();
	const auto prob_lo = geom[lev].ProbLoArray();
	const double refine_xmax = prob.refine_xmax;
	auto tag = tags.arrays();
	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		if (prob_lo[0] + ((i + 0.5) * dx[0]) < refine_xmax) {
			tag[bx](i, j, k) = amrex::TagBox::SET;
		}
	});
}

template <> void QuokkaSimulation<MHDBoris>::computeAfterTimestep()
{
	if (!borisInertiaIsValid(0)) {
		return;
	}
	// gamma_A = 1 + rho_A / rho, with the rho_A of the step just taken
	auto const &rhoA = borisInertia_[0].const_arrays();
	auto const &cons = state_new_cc_[0].const_arrays();
	auto result = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMax>{},
				       amrex::TypeList<amrex::Real, amrex::Real, amrex::Real>{}, borisInertia_[0], amrex::IntVect(0),
				       [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real> {
					       const amrex::Real g = 1.0 + rhoA[bx](i, j, k) / cons[bx](i, j, k, HydroSystem<MHDBoris>::density_index);
					       return {(g > 1.0) ? 1.0 : 0.0, g, g};
				       });
	amrex::Real n_active = amrex::get<0>(result);
	amrex::Real g_sum = amrex::get<1>(result);
	amrex::Real g_max = amrex::get<2>(result);
	amrex::ParallelDescriptor::ReduceRealSum(n_active);
	amrex::ParallelDescriptor::ReduceRealSum(g_sum);
	amrex::ParallelDescriptor::ReduceRealMax(g_max);
	const auto n_cells = static_cast<amrex::Real>(Geom(0).Domain().numPts());
	stats.active_fraction += n_active / n_cells;
	stats.mean_gamma_A += g_sum / n_cells;
	stats.max_gamma_A = std::max(stats.max_gamma_A, g_max);
	++stats.nsteps;
}

template <> void QuokkaSimulation<MHDBoris>::computeAfterEvolve(amrex::Vector<amrex::Real> & /*initSumCons*/)
{
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	const auto &domain = Geom(0).Domain();
	const auto dx = Geom(0).CellSizeArray();
	const auto prob_lo = Geom(0).ProbLoArray();
	const double t = tNew_[0];

	// gather {rho, vx, vy, vz, P, Bx, By, Bz, gamma_A} of level 0 on one host-accessible box
	const int ncomp = 9;
	amrex::MultiFab out(grids[0], dmap[0], ncomp, 0);
	amrex::MultiFab bfield(grids[0], dmap[0], 3, 0);
	amrex::average_face_to_cellcenter(bfield, 0,
					  amrex::Array<const amrex::MultiFab *, 3>{&state_new_fc_[0][0], &state_new_fc_[0][1], &state_new_fc_[0][2]});
	const bool have_rhoA = borisInertiaIsValid(0);
	auto const &cons = state_new_cc_[0].const_arrays();
	auto const &bcc = bfield.const_arrays();
	auto out_arr = out.arrays();
	amrex::MultiArray4<const amrex::Real> rhoA_arr;
	if (have_rhoA) {
		rhoA_arr = borisInertia_[0].const_arrays();
	}
	amrex::ParallelFor(out, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		const double rho = cons[bx](i, j, k, HydroSystem<MHDBoris>::density_index);
		const double vx = cons[bx](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index) / rho;
		const double vy = cons[bx](i, j, k, HydroSystem<MHDBoris>::x2Momentum_index) / rho;
		const double vz = cons[bx](i, j, k, HydroSystem<MHDBoris>::x3Momentum_index) / rho;
		const double b_sq =
		    bcc[bx](i, j, k, 0) * bcc[bx](i, j, k, 0) + bcc[bx](i, j, k, 1) * bcc[bx](i, j, k, 1) + bcc[bx](i, j, k, 2) * bcc[bx](i, j, k, 2);
		const double E = cons[bx](i, j, k, HydroSystem<MHDBoris>::energy_index);
		out_arr[bx](i, j, k, 0) = rho;
		out_arr[bx](i, j, k, 1) = vx;
		out_arr[bx](i, j, k, 2) = vy;
		out_arr[bx](i, j, k, 3) = vz;
		out_arr[bx](i, j, k, 4) = (gamma - 1.) * (E - 0.5 * rho * (vx * vx + vy * vy + vz * vz) - 0.5 * b_sq);
		out_arr[bx](i, j, k, 5) = bcc[bx](i, j, k, 0);
		out_arr[bx](i, j, k, 6) = bcc[bx](i, j, k, 1);
		out_arr[bx](i, j, k, 7) = bcc[bx](i, j, k, 2);
		out_arr[bx](i, j, k, 8) = have_rhoA ? 1.0 + rhoA_arr[bx](i, j, k) / rho : 1.0;
	});
	amrex::Gpu::streamSynchronizeAll();

	const amrex::BoxArray ba_single(domain);
	const amrex::DistributionMapping dm_single(amrex::Vector<int>{amrex::ParallelDescriptor::IOProcessorNumber()});
	amrex::MultiFab single(ba_single, dm_single, ncomp, 0, amrex::MFInfo().SetArena(amrex::The_Pinned_Arena()));
	single.ParallelCopy(out, 0, 0, ncomp);

	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return;
	}
	const amrex::MFIter mfi(single);
	const auto &q = single.const_array(mfi);
	const Problem p = prob;

	// write the k = 0 plane, and compute the error and the Boris statistics
	std::ofstream file("boris_" + p.label + ".txt");
	file << "# t = " << std::setprecision(17) << t << "\n# x y rho vx vy vz P Bx By Bz gamma_A\n";
	double err = 0.0;
	double norm = 0.0;
	double max_dev = 0.0;
	const int comp = (p.setup == Setup::wave && p.fast_wave != 0) ? 0 : 6; // compare rho (fast wave) or By
	const int k = domain.smallEnd(2);
	for (int j = domain.smallEnd(1); j <= domain.bigEnd(1); ++j) {
		for (int i = domain.smallEnd(0); i <= domain.bigEnd(0); ++i) {
			const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
			const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
			file << std::setprecision(12) << x << " " << y;
			for (int n = 0; n < ncomp; ++n) {
				file << " " << std::setprecision(12) << q(i, j, k, n);
			}
			file << "\n";
			if (p.setup == Setup::wave || (p.setup == Setup::pulse && x < 0.5)) {
				const State exact = stateAt(p, x, y, t, dx[0]);
				const State background = stateAt(p, x, y, -1.0e300, dx[0]); // pert = 0 for the pulse
				const double ref = (p.setup == Setup::wave) ? ((comp == 0) ? 1.0 : 0.0) : background[comp];
				err += std::abs(q(i, j, k, comp) - exact[comp]);
				norm += std::abs(exact[comp] - ref);
				max_dev = std::max(max_dev, std::abs(q(i, j, k, comp) - ref));
			}
		}
	}
	const double rel_err = (norm > 0.0) ? err / norm : 0.0;
	const double amplitude = max_dev / (p.eps * ((comp == 0) ? 1.0 : p.B0)); // largest deviation in units of the initial amplitude
	const double nsteps = std::max(1, stats.nsteps);
	amrex::Print() << "BORIS_SUMMARY label=" << p.label << " steps=" << istep[0] << " t=" << t << " active_fraction=" << stats.active_fraction / nsteps
		       << " mean_gammaA=" << ((stats.nsteps > 0) ? stats.mean_gamma_A / nsteps : 1.0) << " max_gammaA=" << stats.max_gamma_A
		       << " rel_L1_error=" << rel_err << " amplitude=" << amplitude << "\n";
	if (p.error_tol >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rel_err < p.error_tol, "MHDBoris: the L1 error exceeds problem.error_tol.");
	}
}

auto problem_main() -> int
{
	amrex::ParmParse const pp("problem");
	std::string setup = "wave";
	pp.query("setup", setup);
	if (setup == "wave") {
		prob.setup = Setup::wave;
	} else if (setup == "pulse") {
		prob.setup = Setup::pulse;
	} else if (setup == "tube") {
		prob.setup = Setup::tube;
	} else if (setup == "vortex") {
		prob.setup = Setup::vortex;
	} else {
		amrex::Abort("problem.setup must be wave, pulse, tube or vortex.");
	}
	pp.query("fast_wave", prob.fast_wave);
	pp.query("u0", prob.u0);
	pp.query("B0", prob.B0);
	pp.query("cs", prob.cs);
	pp.query("eps", prob.eps);
	pp.query("noise", prob.noise);
	pp.query("rho_low", prob.rho_low);
	pp.query("x0", prob.x0);
	pp.query("width", prob.width);
	pp.query("error_tol", prob.error_tol);
	pp.query("refine_xmax", prob.refine_xmax);
	pp.query("label", prob.label);

	// gamma_A of the uniform background of the wave setup (rho = 1): 1 + v_A^2 / c_floor^2
	amrex::ParmParse const mhd("mhd");
	std::string boris_mode = "none";
	mhd.query("boris_correction", boris_mode);
	if (boris_mode != "none") {
		double c_B0 = NAN;
		double flow_factor = 0.0;
		mhd.get("boris_speed", c_B0);
		mhd.query("boris_flow_factor", flow_factor);
		prob.gamma_A = quokka::boris::FloorGamma(1.0, prob.B0 * prob.B0, std::abs(prob.u0), c_B0, flow_factor);
	}

	QuokkaSimulation<MHDBoris> sim;
	sim.setInitialConditions();
	sim.evolve();
	return 0;
}
