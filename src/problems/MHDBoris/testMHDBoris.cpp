// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testMHDBoris.cpp
/// \brief Tests of the (adaptive) Boris correction of MHD (see hydro/boris.hpp).
///
/// problem.setup selects one of six problems:
///   wave   : a linear Alfven wave (along B) or fast wave (across B) on a uniform background that moves along the
///            wave vector. The exact solution is the eigenmode of the Boris system with speed lambda, the root of
///            (gamma_A lambda - u0)(lambda - u0) = c_k^2. Checks the L1 error against the exact solution.
///            With problem.standing = 1 (u0 = 0 only) it is a standing wave, the sum of two counter-propagating modes.
///   pulse  : a dense region and a low-density region in pressure balance, uniform Bx. An Alfven pulse travels in
///            the dense region; the low-density region only sets the time step. Reference: the pulse moves at the
///            ideal Alfven speed of the dense region. With problem.rho_mid the density falls in two steps at the contact, so
///            that the reconstruction takes the last dense cell down to the low density at the face; problem.face_speed_tol
///            then checks that the wave speeds of the faces stay within the CFL limit.
///   tube   : the Brio & Wu shock tube.
///   vortex : the Orszag-Tang vortex (in the x-y plane).
///   loop   : a coronal loop. Two dense layers (around z = 0 and z = Lz / 2, periodic in z) are connected by a
///            low-density corona along a uniform Bz; uniform pressure. Layer A starts with a vortex about the axis
///            x = y = 0.5, which twists the corona. The corona has the larger Alfven speed and sets the ideal time step.
///   atmosphere : a periodic isothermal atmosphere along x in hydrostatic equilibrium, rho = P = exp[A (cos 2 pi x - 1)],
///            at rest, uniform Bx, under the gravity g = -2 pi A sin(2 pi x), applied as a Strang-split user source.
///            Reference: the initial state. Checks the L1 density error at the end and the largest Mach number of the run.
///            With problem.old_kick = 1 the source accelerates a corrected cell by the full g (the behaviour before
///            momentum sources acted on (rho + rho_A) u), for comparison.
/// Every run writes the final state of a plane to boris_<label>.txt (the x-y plane k = 0, or for the loop the x-z plane
/// through the axis) and prints a one-line summary. The plane has gamma_A of the last step and, as gamma_A_full, of the
/// step before it (the last step is shortened to reach stop_time). With problem.ts_interval > 0 the run also writes
/// integrals over the domain every ts_interval steps to boris_<label>_ts.txt.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>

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
enum class Setup { wave, pulse, tube, vortex, loop, atmosphere };

// problem parameters (trivially copyable, so that a copy can be captured by a GPU kernel)
struct Problem {
	Setup setup = Setup::wave;
	int fast_wave = 0;	     // wave: 0 == Alfven wave along B, 1 == fast wave across B
	int standing = 0;	     // wave: 1 == standing wave (needs u0 = 0)
	double u0 = 0.0;	     // wave: background flow speed along x; loop: largest rotation speed of the vortex
	double B0 = 1.0;	     // wave, pulse, loop: field strength
	double cs = 0.5;	     // wave, pulse, loop: sound speed (of the dense region)
	double eps = 1.0e-6;	     // wave, pulse: relative amplitude
	double noise = 0.0;	     // wave: amplitude of cell-to-cell noise, relative to eps
	double gamma_A = 1.0;	     // wave: gamma_A of the background, used for the exact solution
	double rho_low = 0.01;	     // pulse, loop: density of the low-density region (the dense region has rho = 1)
	double rho_mid = -1.0;	     // pulse: density of the last cell of the dense region, next to the contact (negative: 1)
	double x0 = 0.15;	     // pulse: initial position
	double width = 0.03;	     // pulse: width
	double r0 = 0.1;	     // loop: radius of the vortex (where the rotation speed is largest)
	double layer_h = 0.1;	     // loop: half thickness of the dense layers
	double layer_w = 0.015;	     // loop: width of the transition between a layer and the corona
	double Lz = 1.0;	     // loop: length of the domain along z
	double error_tol = -1.;	     // wave, pulse: fail if the L1 error exceeds this (no check if negative)
	double refine_xmin = -1.e30; // refine the cells with refine_xmin < x < refine_xmax (static refinement)
	double refine_xmax = -1.;    //
	double refine_rmax = -1.;    // loop: refine the cells within this distance from the axis (static refinement)
	double refine_By = -1.;	     // refine the cells with |By| > refine_By (follows a pulse)
	int ts_interval = 0;	     // write integrals over the domain every ts_interval steps (0: never)
	double atm_A = 2.0;	     // atmosphere: rho = P = exp[A (cos 2 pi x - 1)]
	int old_kick = 0;	     // atmosphere: 1 == gravity accelerates every cell by the full g (for comparison)
	double mach_tol = -1.;	     // atmosphere: fail if the largest Mach number of the run exceeds this (no check if negative)
	double face_speed_tol = -1.; // fail if a face wave speed exceeds this times the CFL limit C dx / dt (no check if negative)
	double min_gamma_A = -1.;    // fail unless the largest gamma_A of the run exceeds this (checks that the correction acts)
};
Problem prob;		   // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)
std::string label = "run"; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

// Boris statistics of level 0, accumulated over the time steps
struct BorisStats {
	double active_fraction = 0.0; // sum over steps of the fraction of cells with rho_A > 0
	double mean_gamma_A = 0.0;    // sum over steps of the volume-averaged gamma_A
	double max_gamma_A = 1.0;     // largest gamma_A of the run
	double Pmin_run = 1.0e300;    // smallest gas pressure of the run (after each step)
	double face_speed_max = 0.0;  // largest wave speed of a face, in units of C dx / dt (after each step)
	double mach_max = 0.0;	      // largest Mach number of the run (after each step)
	int nsteps = 0;
};
BorisStats stats; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

// gamma_A of level 0 in the last step that was not the final one (the final step is shortened to reach stop_time,
// so the adaptive rule gives it less inertia)
std::unique_ptr<amrex::MultiFab> gammaA_full; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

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

// loop: weight of dense layer A (around z = 0, periodic) and of layer B (around z = Lz / 2), each in [0, 1]
AMREX_GPU_HOST_DEVICE auto layerWeights(Problem const &p, const double z) -> std::pair<double, double>
{
	const double dA = std::min(std::abs(z), std::abs(p.Lz - z));
	const double dB = std::abs(z - (0.5 * p.Lz));
	return {0.5 * (1.0 - std::tanh((dA - p.layer_h) / p.layer_w)), 0.5 * (1.0 - std::tanh((dB - p.layer_h) / p.layer_w))};
}

// state at position (x, y, z) and time t. For wave and pulse this is the exact (linear) solution.
AMREX_GPU_HOST_DEVICE auto stateAt(Problem const &p, const double x, const double y, const double z, const double t, const double dx) -> State
{
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	State s{};
	if (p.setup == Setup::wave) {
		const double lam = waveSpeed(p);
		const double P0 = p.cs * p.cs / gamma;
		// pert: relative perturbation of B (and of rho for the fast wave); vpert * (lam - u0): velocity perturbation
		double pert = p.eps * std::sin(2.0 * M_PI * (x - lam * t));
		double vpert = pert;
		if (p.standing != 0) {
			// sum of the right- and left-going modes (u0 = 0), each of amplitude eps / 2
			pert = p.eps * std::sin(2.0 * M_PI * x) * std::cos(2.0 * M_PI * lam * t);
			vpert = -p.eps * std::cos(2.0 * M_PI * x) * std::sin(2.0 * M_PI * lam * t);
		}
		if (p.fast_wave != 0) {
			// B along y: drho/rho = dBy/By = dP/(gamma P) = du/(lam - u0)
			s = {1.0 + pert, p.u0 + (lam - p.u0) * vpert, 0.0, 0.0, P0 * (1.0 + gamma * pert), 0.0, p.B0 * (1.0 + pert), 0.0};
			s[0] += (t == 0.0) ? p.noise * p.eps * cellNoise(x, dx) : 0.0;
		} else {
			// B along x: dvy = -(lam - u0) dBy / Bx
			s = {1.0, p.u0, -(lam - p.u0) * vpert, 0.0, P0, p.B0, p.B0 * pert, 0.0};
			s[2] += (t == 0.0) ? p.noise * p.eps * (lam - p.u0) * cellNoise(x, dx) : 0.0;
		}
	} else if (p.setup == Setup::pulse) {
		// dense region x < 0.5; the pulse moves to the right at the Alfven speed of the dense region
		// With rho_mid the density falls in two steps, 1 -> rho_mid -> rho_low, so that PPM takes the density of the last
		// dense cell down to rho_low at the contact.
		const bool mid_cell = (p.rho_mid > 0.0) && (x < 0.5) && (x > 0.5 - dx);
		const double rho_dense = mid_cell ? p.rho_mid : 1.0;
		const double rho = (x < 0.5) ? rho_dense : p.rho_low;
		const double vA = p.B0;
		const double xi = (x - p.x0 - vA * t) / p.width;
		const double pert = (x < 0.5) ? p.eps * std::exp(-0.5 * xi * xi) : 0.0;
		s = {rho, 0.0, -vA * pert, 0.0, p.cs * p.cs / gamma, p.B0, p.B0 * pert, 0.0};
	} else if (p.setup == Setup::tube) {
		// Brio & Wu (1988), with gamma = 5/3 as in Matsumoto et al. (2019)
		s = (x < 0.5) ? State{1.0, 0.0, 0.0, 0.0, 1.0, 0.75, 1.0, 0.0} : State{0.125, 0.0, 0.0, 0.0, 0.1, 0.75, -1.0, 0.0};
	} else if (p.setup == Setup::vortex) {
		// Orszag & Tang (1979) on [0, 1]^2
		const double kx = 2.0 * M_PI * x;
		const double ky = 2.0 * M_PI * y;
		s = {gamma * gamma, -std::sin(ky), std::sin(kx), 0.0, gamma, -std::sin(ky), std::sin(2.0 * kx), 0.0};
	} else if (p.setup == Setup::atmosphere) {
		// isothermal (P = rho, sound speed 1 at constant temperature): dP/dx = rho g with g = -2 pi A sin(2 pi x)
		const double rho = std::exp(p.atm_A * (std::cos(2.0 * M_PI * x) - 1.0));
		s = {rho, 0.0, 0.0, 0.0, rho, p.B0, 0.0, 0.0};
	} else {
		// loop: log(rho) goes from 0 in the layers to log(rho_low) in the corona; uniform pressure and Bz.
		// Layer A rotates about the axis with u_phi = u0 (r / r0) exp[(1 - r^2 / r0^2) / 2] (largest, u0, at r = r0).
		const auto [fA, fB] = layerWeights(p, z);
		const double rho = std::pow(p.rho_low, 1.0 - fA - fB);
		const double X = x - 0.5;
		const double Y = y - 0.5;
		const double omega = fA * (p.u0 / p.r0) * std::exp(0.5 * (1.0 - (X * X + Y * Y) / (p.r0 * p.r0))); // u_phi / r
		s = {rho, -omega * Y, omega * X, 0.0, p.cs * p.cs / gamma, 0.0, 0.0, p.B0};
	}
	return s;
}

// integrals over level 0 (the composite solution, since the finer levels are averaged down)
struct Integrals {
	double E = 0.0;			      // total energy
	double EB = 0.0;		      // total energy of the Boris variables, E + rho_A u^2 / 2 (rho_A of the step just taken)
	double px = 0.0;		      // momentum rho u
	double py = 0.0;		      //
	double pz = 0.0;		      //
	double pBx = 0.0;		      // momentum of the Boris variables, (rho + rho_A) u
	double pBy = 0.0;		      //
	double pBz = 0.0;		      //
	double Pmin = 0.0;		      // smallest gas pressure
	amrex::GpuArray<double, 5> Pmin_at{}; // position x, y, z, density and gamma_A of the cell with the smallest pressure
	double Ekin = 0.0;		      // kinetic energy
	double Emag = 0.0;		      // magnetic energy
	double Eperp = 0.0;		      // magnetic energy of Bx and By (loop: the twist)
	double LA = 0.0;		      // loop: angular momentum about the axis in layer A (|z - 0| < layer_h)
	double LB = 0.0;		      // loop: same in layer B (|z - Lz / 2| < layer_h)
	double active = 0.0;		      // fraction of cells with rho_A > 0
	double gmean = 1.0;		      // volume-averaged gamma_A
	double gmax = 1.0;		      // largest gamma_A
};

auto computeIntegrals(amrex::MultiFab const &cons_mf, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &fc_mf, amrex::MultiFab const *rhoA_mf,
		      amrex::Geometry const &geom, Problem const &p) -> Integrals
{
	const auto dx = geom.CellSizeArray();
	const auto prob_lo = geom.ProbLoArray();
	const double dV = dx[0] * dx[1] * dx[2];
	const bool have_rhoA = (rhoA_mf != nullptr);
	auto const &cons = cons_mf.const_arrays();
	auto const &bx_fc = fc_mf[0].const_arrays();
	auto const &by_fc = fc_mf[1].const_arrays();
	auto const &bz_fc = fc_mf[2].const_arrays();
	amrex::MultiArray4<const amrex::Real> rhoA;
	if (have_rhoA) {
		rhoA = rhoA_mf->const_arrays();
	}
	using R = amrex::Real;
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	using Sum = amrex::ReduceOpSum;
	auto result = amrex::ParReduce(
	    amrex::TypeList<Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, amrex::ReduceOpMax, amrex::ReduceOpMin>{},
	    amrex::TypeList<R, R, R, R, R, R, R, R, R, R, R, R, R, R, R, R, R>{}, cons_mf, amrex::IntVect(0),
	    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<R, R, R, R, R, R, R, R, R, R, R, R, R, R, R, R, R> {
		    const double rho = cons[b](i, j, k, HydroSystem<MHDBoris>::density_index);
		    const double px = cons[b](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index);
		    const double py = cons[b](i, j, k, HydroSystem<MHDBoris>::x2Momentum_index);
		    const double pz = cons[b](i, j, k, HydroSystem<MHDBoris>::x3Momentum_index);
		    const double E = cons[b](i, j, k, HydroSystem<MHDBoris>::energy_index);
		    const double Bx = 0.5 * (bx_fc[b](i, j, k) + bx_fc[b](i + 1, j, k));
		    const double By = 0.5 * (by_fc[b](i, j, k) + by_fc[b](i, j + 1, k));
		    const double Bz = 0.5 * (bz_fc[b](i, j, k) + bz_fc[b](i, j, k + 1));
		    const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		    const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
		    const double z = prob_lo[2] + ((k + 0.5) * dx[2]);
		    const double Lz = (x - 0.5) * py - (y - 0.5) * px;
		    const bool inA = std::min(std::abs(z), std::abs(p.Lz - z)) < p.layer_h;
		    const bool inB = std::abs(z - (0.5 * p.Lz)) < p.layer_h;
		    const double rhoA_cell = have_rhoA ? rhoA[b](i, j, k) : 0.0;
		    const double g = 1.0 + rhoA_cell / rho;
		    const double Ekin = 0.5 * (px * px + py * py + pz * pz) / rho;
		    const double Emag = 0.5 * (Bx * Bx + By * By + Bz * Bz);
		    return {E * dV,
			    (E + rhoA_cell * Ekin / rho) * dV,
			    px * dV,
			    py * dV,
			    pz * dV,
			    g * px * dV,
			    g * py * dV,
			    g * pz * dV,
			    Ekin * dV,
			    Emag * dV,
			    0.5 * (Bx * Bx + By * By) * dV,
			    inA ? Lz * dV : 0.0,
			    inB ? Lz * dV : 0.0,
			    (g > 1.0) ? 1.0 : 0.0,
			    g,
			    g,
			    (gamma - 1.0) * (E - Ekin - Emag)};
	    });
	constexpr int nsum = 15;
	amrex::Vector<amrex::Real> sums{amrex::get<0>(result),	amrex::get<1>(result),	amrex::get<2>(result),	amrex::get<3>(result),	amrex::get<4>(result),
					amrex::get<5>(result),	amrex::get<6>(result),	amrex::get<7>(result),	amrex::get<8>(result),	amrex::get<9>(result),
					amrex::get<10>(result), amrex::get<11>(result), amrex::get<12>(result), amrex::get<13>(result), amrex::get<14>(result)};
	amrex::Real gmax = amrex::get<15>(result);
	amrex::Real Pmin = amrex::get<16>(result);
	amrex::ParallelDescriptor::ReduceRealSum(sums.data(), nsum);
	amrex::ParallelDescriptor::ReduceRealMax(gmax);
	amrex::ParallelDescriptor::ReduceRealMin(Pmin);
	const auto n_cells = static_cast<amrex::Real>(geom.Domain().numPts());
	Integrals I;
	I.E = sums[0];
	I.EB = sums[1];
	I.px = sums[2];
	I.py = sums[3];
	I.pz = sums[4];
	I.pBx = sums[5];
	I.pBy = sums[6];
	I.pBz = sums[7];
	I.Ekin = sums[8];
	I.Emag = sums[9];
	I.Eperp = sums[10];
	I.LA = sums[11];
	I.LB = sums[12];
	I.active = sums[13] / n_cells;
	I.gmean = sums[14] / n_cells;
	I.gmax = gmax;
	I.Pmin = Pmin;

	// where the smallest pressure is: x, y, z, rho and gamma_A of that cell (largest values if several cells share it)
	const double Pmin_all = Pmin;
	using Max = amrex::ReduceOpMax;
	auto where =
	    amrex::ParReduce(amrex::TypeList<Max, Max, Max, Max, Max>{}, amrex::TypeList<R, R, R, R, R>{}, cons_mf, amrex::IntVect(0),
			     [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<R, R, R, R, R> {
				     const double rho = cons[b](i, j, k, HydroSystem<MHDBoris>::density_index);
				     const double px = cons[b](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index);
				     const double py = cons[b](i, j, k, HydroSystem<MHDBoris>::x2Momentum_index);
				     const double pz = cons[b](i, j, k, HydroSystem<MHDBoris>::x3Momentum_index);
				     const double Bx = 0.5 * (bx_fc[b](i, j, k) + bx_fc[b](i + 1, j, k));
				     const double By = 0.5 * (by_fc[b](i, j, k) + by_fc[b](i, j + 1, k));
				     const double Bz = 0.5 * (bz_fc[b](i, j, k) + bz_fc[b](i, j, k + 1));
				     const double P = (gamma - 1.0) * (cons[b](i, j, k, HydroSystem<MHDBoris>::energy_index) -
								       0.5 * (px * px + py * py + pz * pz) / rho - 0.5 * (Bx * Bx + By * By + Bz * Bz));
				     if (P > Pmin_all) {
					     return {-1.0e300, -1.0e300, -1.0e300, -1.0e300, -1.0e300};
				     }
				     const double g = have_rhoA ? 1.0 + rhoA[b](i, j, k) / rho : 1.0;
				     return {prob_lo[0] + ((i + 0.5) * dx[0]), prob_lo[1] + ((j + 0.5) * dx[1]), prob_lo[2] + ((k + 0.5) * dx[2]), rho, g};
			     });
	amrex::Vector<amrex::Real> at{amrex::get<0>(where), amrex::get<1>(where), amrex::get<2>(where), amrex::get<3>(where), amrex::get<4>(where)};
	amrex::ParallelDescriptor::ReduceRealMax(at.data(), static_cast<int>(at.size()));
	for (int n = 0; n < 5; ++n) {
		I.Pmin_at[n] = at[n];
	}
	return I;
}

// largest Mach number |u| / c_s on level 0
auto maxMach(amrex::MultiFab const &cons_mf, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &fc_mf) -> double
{
	auto const &cons = cons_mf.const_arrays();
	auto const &bx_fc = fc_mf[0].const_arrays();
	auto const &by_fc = fc_mf[1].const_arrays();
	auto const &bz_fc = fc_mf[2].const_arrays();
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	amrex::Real mach = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{}, cons_mf, amrex::IntVect(0),
					    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real> {
						    const double rho = cons[b](i, j, k, HydroSystem<MHDBoris>::density_index);
						    const double px = cons[b](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index);
						    const double py = cons[b](i, j, k, HydroSystem<MHDBoris>::x2Momentum_index);
						    const double pz = cons[b](i, j, k, HydroSystem<MHDBoris>::x3Momentum_index);
						    const double Bx = 0.5 * (bx_fc[b](i, j, k) + bx_fc[b](i + 1, j, k));
						    const double By = 0.5 * (by_fc[b](i, j, k) + by_fc[b](i, j + 1, k));
						    const double Bz = 0.5 * (bz_fc[b](i, j, k) + bz_fc[b](i, j, k + 1));
						    const double ekin = 0.5 * (px * px + py * py + pz * pz) / rho;
						    const double P = (gamma - 1.0) * (cons[b](i, j, k, HydroSystem<MHDBoris>::energy_index) - ekin -
										      0.5 * (Bx * Bx + By * By + Bz * Bz));
						    return {std::sqrt(2.0 * ekin / rho) / std::sqrt(gamma * std::max(P, 1.0e-300) / rho)};
					    });
	amrex::ParallelDescriptor::ReduceRealMax(mach);
	return mach;
}

// time series of the integrals (IO processor only)
std::ofstream ts_file; // NOLINT(cert-err58-cpp,cppcoreguidelines-avoid-non-const-global-variables)

void writeIntegrals(const int step, const double t, const double dt, Integrals const &I)
{
	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return;
	}
	if (!ts_file.is_open()) {
		ts_file.open("boris_" + label + "_ts.txt");
		ts_file << "# step t dt E E_Boris px py pz pBx pBy pBz Ekin Emag Eperp L_A L_B P_min active_fraction mean_gammaA max_gammaA P_min_x P_min_y "
			   "P_min_z P_min_rho P_min_gammaA\n";
	}
	ts_file << step << std::setprecision(17) << " " << t << " " << dt << " " << I.E << " " << I.EB << " " << I.px << " " << I.py << " " << I.pz << " "
		<< I.pBx << " " << I.pBy << " " << I.pBz << " " << I.Ekin << " " << I.Emag << " " << I.Eperp << " " << I.LA << " " << I.LB << " " << I.Pmin
		<< std::setprecision(8) << " " << I.active << " " << I.gmean << " " << I.gmax << " " << I.Pmin_at[0] << " " << I.Pmin_at[1] << " "
		<< I.Pmin_at[2] << " " << I.Pmin_at[3] << " " << I.Pmin_at[4] << "\n";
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
		const double z = prob_lo[2] + ((k + 0.5) * dx[2]);
		// in all setups Bx does not depend on x, By not on y and Bz not on z, so the values at the cell
		// centre equal the averages of the face values
		const State s = stateAt(p, x, y, z, 0.0, dx[0]);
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
		const double z = prob_lo[2] + ((k + 0.5) * dx[2]);
		const State s = stateAt(p, x, y, z, 0.0, dx[0]);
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
	// static refinement of the slab refine_xmin < x < refine_xmax and of the cylinder r < refine_rmax about the loop
	// axis, and refinement of the cells with |By| > refine_By
	const auto dx = geom[lev].CellSizeArray();
	const auto prob_lo = geom[lev].ProbLoArray();
	const Problem p = prob;
	auto tag = tags.arrays();
	auto const &by_fc = state_new_fc_[lev][1].const_arrays();
	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
		const double r_sq = ((x - 0.5) * (x - 0.5)) + ((y - 0.5) * (y - 0.5));
		const double By = 0.5 * (by_fc[bx](i, j, k) + by_fc[bx](i, j + 1, k));
		const bool in_slab = (x > p.refine_xmin) && (x < p.refine_xmax);
		const bool in_cylinder = (p.refine_rmax > 0.0) && (r_sq < p.refine_rmax * p.refine_rmax);
		const bool in_pulse = (p.refine_By > 0.0) && (std::abs(By) > p.refine_By);
		if (in_slab || in_cylinder || in_pulse) {
			tag[bx](i, j, k) = amrex::TagBox::SET;
		}
	});
}

template <> void QuokkaSimulation<MHDBoris>::addStrangSplitSources(amrex::MultiFab &state, const int lev, amrex::Real /*time*/, const amrex::Real dt)
{
	// atmosphere: the gravity g = -2 pi A sin(2 pi x), as a kick of rho u by rho g dt (with the Boris correction, the
	// source wrapper then takes this impulse on (rho + rho_A) u). With old_kick, the impulse is first multiplied by
	// gamma_A, so that a corrected cell is accelerated by the full g.
	if (prob.setup != Setup::atmosphere) {
		return;
	}
	const auto dx = geom[lev].CellSizeArray();
	const auto prob_lo = geom[lev].ProbLoArray();
	const double A = prob.atm_A;
	const bool old_kick = (prob.old_kick != 0) && borisInertiaIsValid(lev);
	auto cons = state.arrays();
	amrex::MultiArray4<const amrex::Real> rhoA;
	if (old_kick) {
		rhoA = borisInertia_[lev].const_arrays();
	}
	amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
		const double rho = cons[bx](i, j, k, HydroSystem<MHDBoris>::density_index);
		const double px = cons[bx](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index);
		const double g = -2.0 * M_PI * A * std::sin(2.0 * M_PI * x);
		const double gamma_A = old_kick ? 1.0 + rhoA[bx](i, j, k) / rho : 1.0;
		const double px_new = px + dt * rho * g * gamma_A;
		cons[bx](i, j, k, HydroSystem<MHDBoris>::energy_index) += 0.5 * (px_new * px_new - px * px) / rho;
		cons[bx](i, j, k, HydroSystem<MHDBoris>::x1Momentum_index) = px_new;
	});
}

template <> void QuokkaSimulation<MHDBoris>::computeBeforeTimestep()
{
	// integrals of the initial state
	if (istep[0] == 0 && prob.ts_interval > 0) {
		writeIntegrals(0, tNew_[0], dt_[0], computeIntegrals(state_new_cc_[0], state_new_fc_[0], nullptr, geom[0], prob));
	}
}

template <> void QuokkaSimulation<MHDBoris>::computeAfterTimestep()
{
	const bool have_rhoA = borisInertiaIsValid(0);
	// gamma_A = 1 + rho_A / rho, with the rho_A of the step just taken
	const Integrals I = computeIntegrals(state_new_cc_[0], state_new_fc_[0], have_rhoA ? borisInertia_.data() : nullptr, geom[0], prob);
	stats.Pmin_run = std::min(stats.Pmin_run, I.Pmin);
	if (prob.setup == Setup::atmosphere) {
		stats.mach_max = std::max(stats.mach_max, maxMach(state_new_cc_[0], state_new_fc_[0]));
	}
	if (have_rhoA && prob.face_speed_tol >= 0.0) {
		// wave speeds that the Riemann solver finds for the reconstructed states, with the inertia of the step just taken
		amrex::MultiFab cons(grids[0], dmap[0], Physics_Indices<MHDBoris>::nvarTotal_cc, nghost_cc_);
		amrex::Copy(cons, state_new_cc_[0], 0, 0, cons.nComp(), 0);
		cons.FillBoundary(geom[0].periodicity()); // the domain is periodic
		std::array<amrex::MultiFab, AMREX_SPACEDIM> bfield;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			auto const &b_new = state_new_fc_[0][idim];
			bfield[idim] = amrex::MultiFab(b_new.boxArray(), b_new.DistributionMap(), b_new.nComp(), nghost_fc_);
			amrex::Copy(bfield[idim], b_new, 0, 0, b_new.nComp(), 0);
			bfield[idim].FillBoundary(geom[0].periodicity());
		}
		const int nghost_Riemann = 1;
		auto const [flux, face_vel, wave_speeds] = computeHydroFluxes(cons, bfield, nvars_, nghost_Riemann, 0, borisInertia_.data());
		for (auto const &speeds : wave_speeds) {
			stats.face_speed_max = std::max(stats.face_speed_max, speeds.norminf(0, 2, amrex::IntVect(0)) * borisParams_.safety / borisSTarget_[0]);
		}
	}
	if (have_rhoA && tNew_[0] < stopTime_ * (1.0 - 1.0e-12)) {
		if (gammaA_full == nullptr) {
			gammaA_full = std::make_unique<amrex::MultiFab>(grids[0], dmap[0], 1, 0);
		}
		auto const &rhoA = borisInertia_[0].const_arrays();
		auto const &cons = state_new_cc_[0].const_arrays();
		auto g = gammaA_full->arrays();
		amrex::ParallelFor(*gammaA_full, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			g[bx](i, j, k) = 1.0 + rhoA[bx](i, j, k) / cons[bx](i, j, k, HydroSystem<MHDBoris>::density_index);
		});
	}
	if (have_rhoA) {
		stats.active_fraction += I.active;
		stats.mean_gamma_A += I.gmean;
		stats.max_gamma_A = std::max(stats.max_gamma_A, I.gmax);
		++stats.nsteps;
	}
	if (prob.ts_interval > 0 && istep[0] % prob.ts_interval == 0) {
		writeIntegrals(istep[0], tNew_[0], dt_[0], I);
	}
}

template <> void QuokkaSimulation<MHDBoris>::computeAfterEvolve(amrex::Vector<amrex::Real> &initSumCons)
{
	constexpr double gamma = quokka::EOS_Traits<MHDBoris>::gamma;
	const auto &domain = Geom(0).Domain();
	const auto dx = Geom(0).CellSizeArray();
	const auto prob_lo = Geom(0).ProbLoArray();
	const double t = tNew_[0];

	// drift of the total energy and of the mass (initSumCons: sums over level 0 at the start, times the cell volume)
	const Integrals I_end = computeIntegrals(state_new_cc_[0], state_new_fc_[0], borisInertiaIsValid(0) ? borisInertia_.data() : nullptr, geom[0], prob);
	const double vol = dx[0] * dx[1] * dx[2];
	const double energy_drift = I_end.E / initSumCons[HydroSystem<MHDBoris>::energy_index] - 1.0;
	const double mass_drift = state_new_cc_[0].sum(HydroSystem<MHDBoris>::density_index) * vol / initSumCons[HydroSystem<MHDBoris>::density_index] - 1.0;
	if (prob.ts_interval > 0 && istep[0] % prob.ts_interval != 0) {
		writeIntegrals(istep[0], t, dt_[0], I_end);
	}

	// gather {rho, vx, vy, vz, P, Bx, By, Bz, gamma_A, gamma_A_full} of level 0 on one host-accessible box
	const int ncomp = 10;
	amrex::MultiFab out(grids[0], dmap[0], ncomp, 0);
	amrex::MultiFab bfield(grids[0], dmap[0], 3, 0);
	amrex::average_face_to_cellcenter(bfield, 0,
					  amrex::Array<const amrex::MultiFab *, 3>{state_new_fc_[0].data(), &state_new_fc_[0][1], &state_new_fc_[0][2]});
	const bool have_rhoA = borisInertiaIsValid(0);
	auto const &cons = state_new_cc_[0].const_arrays();
	auto const &bcc = bfield.const_arrays();
	auto out_arr = out.arrays();
	amrex::MultiArray4<const amrex::Real> rhoA_arr;
	if (have_rhoA) {
		rhoA_arr = borisInertia_[0].const_arrays();
	}
	const bool have_gfull = (gammaA_full != nullptr);
	amrex::MultiArray4<const amrex::Real> gfull_arr;
	if (have_gfull) {
		gfull_arr = gammaA_full->const_arrays();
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
		out_arr[bx](i, j, k, 9) = have_gfull ? gfull_arr[bx](i, j, k) : out_arr[bx](i, j, k, 8);
	});
	amrex::Gpu::streamSynchronizeAll();
	gammaA_full.reset(); // free it before amrex::Finalize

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

	// write the x-y plane k = 0 (loop: the x-z plane through the axis), and compute the error and the Boris statistics
	const bool xz_plane = (p.setup == Setup::loop);
	std::ofstream file("boris_" + label + ".txt");
	file << "# t = " << std::setprecision(17) << t << (xz_plane ? "\n# x z" : "\n# x y") << " rho vx vy vz P Bx By Bz gamma_A gamma_A_full\n";
	double err = 0.0;
	double norm = 0.0;
	double max_dev = 0.0;
	double max_rel_drho = 0.0; // pulse: largest relative change of the density (the contact must stay at rest)
	const bool compare_rho = (p.setup == Setup::atmosphere) || (p.setup == Setup::wave && p.fast_wave != 0);
	const int comp = compare_rho ? 0 : 6; // compare rho (fast wave, atmosphere) or By
	const int j_plane = domain.smallEnd(1) + (domain.length(1) / 2);
	const int k_plane = domain.smallEnd(2);
	const int n_rows = xz_plane ? domain.length(2) : domain.length(1);
	for (int row = 0; row < n_rows; ++row) {
		const int j = xz_plane ? j_plane : domain.smallEnd(1) + row;
		const int k = xz_plane ? domain.smallEnd(2) + row : k_plane;
		for (int i = domain.smallEnd(0); i <= domain.bigEnd(0); ++i) {
			const double x = prob_lo[0] + ((i + 0.5) * dx[0]);
			const double y = prob_lo[1] + ((j + 0.5) * dx[1]);
			const double z = prob_lo[2] + ((k + 0.5) * dx[2]);
			file << std::setprecision(12) << x << " " << (xz_plane ? z : y);
			for (int n = 0; n < ncomp; ++n) {
				file << " " << std::setprecision(12) << q(i, j, k, n);
			}
			file << "\n";
			if (p.setup == Setup::wave || p.setup == Setup::atmosphere || (p.setup == Setup::pulse && x < 0.5)) {
				const State exact = stateAt(p, x, y, z, t, dx[0]);
				// unperturbed value: rho = 1 for the fast wave, By = 0 for the Alfven wave and the pulse; the atmosphere
				// error is relative to the equilibrium density
				const double ref = (p.setup == Setup::wave && comp == 0) ? 1.0 : 0.0;
				err += std::abs(q(i, j, k, comp) - exact[comp]);
				norm += std::abs(exact[comp] - ref);
				max_dev = std::max(max_dev, std::abs(q(i, j, k, comp) - ref));
			}
			if (p.setup == Setup::pulse) {
				const double rho0 = stateAt(p, x, y, z, 0.0, dx[0])[0];
				max_rel_drho = std::max(max_rel_drho, std::abs(q(i, j, k, 0) - rho0) / rho0);
			}
		}
	}
	const double rel_err = (norm > 0.0) ? err / norm : 0.0;
	const double amplitude = max_dev / (p.eps * ((comp == 0) ? 1.0 : p.B0)); // largest deviation in units of the initial amplitude
	const double nsteps = std::max(1, stats.nsteps);
	amrex::Print() << "BORIS_SUMMARY label=" << label << " steps=" << istep[0] << " t=" << t << " active_fraction=" << stats.active_fraction / nsteps
		       << " mean_gammaA=" << ((stats.nsteps > 0) ? stats.mean_gamma_A / nsteps : 1.0) << " max_gammaA=" << stats.max_gamma_A
		       << " rel_L1_error=" << rel_err << " amplitude=" << amplitude << " energy_drift=" << energy_drift << " mass_drift=" << mass_drift
		       << " max_rel_drho=" << max_rel_drho << " P_min=" << I_end.Pmin << " P_min_run=" << std::min(stats.Pmin_run, I_end.Pmin)
		       << " max_mach=" << stats.mach_max << " max_face_speed=" << stats.face_speed_max << "\n";
	if (p.error_tol >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rel_err < p.error_tol, "MHDBoris: the L1 error exceeds problem.error_tol.");
	}
	if (p.mach_tol >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stats.mach_max < p.mach_tol, "MHDBoris: the largest Mach number exceeds problem.mach_tol.");
	}
	if (p.face_speed_tol >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stats.face_speed_max > 0.0 && stats.face_speed_max < p.face_speed_tol,
						 "MHDBoris: the wave speed of a face exceeds the CFL limit by more than problem.face_speed_tol.");
	}
	if (p.min_gamma_A >= 0.0) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stats.max_gamma_A > p.min_gamma_A,
						 "MHDBoris: the correction did not act (max gamma_A <= problem.min_gamma_A).");
	}
	if (p.setup == Setup::wave && stats.nsteps > 0) {
		// the exact solution assumes the gamma_A of the background (adaptive mode: the floor, reached when the wave
		// itself sets the time step); the run must have used it
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(stats.max_gamma_A / p.gamma_A - 1.0) < 1.0e-3,
						 "MHDBoris: the gamma_A of the run differs from the one of the exact wave solution.");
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
	} else if (setup == "loop") {
		prob.setup = Setup::loop;
	} else if (setup == "atmosphere") {
		prob.setup = Setup::atmosphere;
	} else {
		amrex::Abort("problem.setup must be wave, pulse, tube, vortex, loop or atmosphere.");
	}
	pp.query("fast_wave", prob.fast_wave);
	pp.query("standing", prob.standing);
	pp.query("u0", prob.u0);
	pp.query("B0", prob.B0);
	pp.query("cs", prob.cs);
	pp.query("eps", prob.eps);
	pp.query("noise", prob.noise);
	pp.query("rho_low", prob.rho_low);
	pp.query("rho_mid", prob.rho_mid);
	pp.query("x0", prob.x0);
	pp.query("width", prob.width);
	pp.query("r0", prob.r0);
	pp.query("layer_h", prob.layer_h);
	pp.query("layer_w", prob.layer_w);
	pp.query("error_tol", prob.error_tol);
	pp.query("refine_xmin", prob.refine_xmin);
	pp.query("refine_xmax", prob.refine_xmax);
	pp.query("refine_rmax", prob.refine_rmax);
	pp.query("refine_By", prob.refine_By);
	pp.query("ts_interval", prob.ts_interval);
	pp.query("atm_A", prob.atm_A);
	pp.query("old_kick", prob.old_kick);
	pp.query("mach_tol", prob.mach_tol);
	pp.query("face_speed_tol", prob.face_speed_tol);
	pp.query("min_gamma_A", prob.min_gamma_A);
	pp.query("label", label);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(prob.standing == 0 || prob.u0 == 0.0, "problem.standing = 1 needs problem.u0 = 0.");
	amrex::ParmParse const geometry("geometry");
	amrex::Vector<amrex::Real> prob_lo;
	amrex::Vector<amrex::Real> prob_hi;
	geometry.getarr("prob_lo", prob_lo);
	geometry.getarr("prob_hi", prob_hi);
	prob.Lz = prob_hi[2] - prob_lo[2];
	if (prob.setup == Setup::loop) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(prob_lo[0] == 0.0 && prob_lo[1] == 0.0 && prob_lo[2] == 0.0 && prob_hi[0] == 1.0 && prob_hi[1] == 1.0,
						 "The loop setup needs geometry.prob_lo = [0, 0, 0] and prob_hi = [1, 1, Lz].");
	}

	// gamma_A of the uniform background of the wave setup (rho = 1): 1 + v_A^2 / c_floor^2 (rempel: sqrt(1 + (v_A / c_floor)^4))
	amrex::ParmParse const mhd("mhd");
	std::string boris_mode = "none";
	mhd.query("boris_correction", boris_mode);
	if (boris_mode != "none") {
		double c_B0 = NAN;
		double flow_factor = 0.0;
		mhd.get("boris_speed", c_B0);
		mhd.query("boris_flow_factor", flow_factor);
		// written out here, independently of quokka::boris, so that the test also checks the dispatch of the modes
		const double c_floor = std::max(c_B0, flow_factor * std::abs(prob.u0));
		const double x_sq = prob.B0 * prob.B0 / (c_floor * c_floor); // (v_A / c_floor)^2
		prob.gamma_A = (boris_mode == "rempel") ? std::sqrt(1.0 + (x_sq * x_sq)) : 1.0 + x_sq;
	}

	QuokkaSimulation<MHDBoris> sim;
	sim.setInitialConditions();
	sim.evolve();
	return 0;
}
