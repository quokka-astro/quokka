// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testGravBonnorEbertSphere.cpp
/// \brief A stable Bonnor-Ebert sphere, optionally a gas-dust mixture, held by its own gravity.
///
/// An isothermal sphere in hydrostatic equilibrium in its own potential, cut at the dimensionless
/// radius xi_max < 6.451 and confined by a medium `contrast` times hotter and less dense at the same
/// pressure. Units G = 1, central density rho_c = 1 and isothermal sound speed c = 1, so the
/// Lane-Emden length is a = 1/sqrt(4 pi) and the radius is R = a xi_max. The density is
/// rho_c exp(-psi(xi)), psi the solution of the isothermal Lane-Emden equation
///   (1/xi^2) d/dxi (xi^2 dpsi/dxi) = exp(-psi),
/// integrated at setup by RK4. Outside R the hot medium is in hydrostatic equilibrium in the potential
/// of the sphere and itself: rho/rho_c = exp(-psi_R)/contrast * exp(-(psi - psi_R)/contrast). The
/// ghost cells hold this equilibrium state, and gravity has isolated boundaries.
///
/// With problem.dust_to_gas = f > 0, a fraction f/(1+f) of the density is dust, split evenly over the
/// dust groups, with a stopping time much shorter than the sound-crossing time. The tightly coupled
/// mixture is then an isothermal fluid of sound speed c_s/sqrt(1+f), c_s that of the gas, which carries
/// all the pressure, while gas and dust both gravitate. Choosing c_s^2 = 1+f keeps the mixture's sound
/// speed at 1, so the total density follows the same profile as the dust-free sphere, and the sphere
/// stays only if dust mass enters the Poisson source and dust feels the gravitational kick.
///
/// The setup, the measures and the tolerances follow the `bonnor_ebert` problem of the Honghu.jl code.

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

#include "AMReX.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_Reduce.H"

#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"

struct BonnorEbertProblem {};

constexpr double gamma_gas = 1.001; // isothermal to a thousandth of the relative density change
constexpr int n_dust_groups = 2;
constexpr int n_table = 16384; // the largest number of points in the Lane-Emden table

// the parameters and the Lane-Emden table, set on the host before the simulation is built
AMREX_GPU_MANAGED double xi_max = 5.0;				// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double contrast = 10.0;			// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double dust_to_gas = 0.0;			// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double t_stop = 1.0e-3;			// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double table_h = 0.0;				// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double table_psiR = 0.0;			// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED int table_n = 0;				// NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED amrex::GpuArray<double, n_table> table_psi{}; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

template <> struct quokka::EOS_Traits<BonnorEbertProblem> {
	static constexpr double gamma = gamma_gas;
	static constexpr double mean_molecular_weight = 1.0;
};

template <> struct Physics_Traits<BonnorEbertProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr int nDustGroups = n_dust_groups;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1.0;
	static constexpr double gravitational_constant = 1.0;
	static constexpr double c_light = 1.0;
	static constexpr double radiation_constant = 1.0;
};

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<BonnorEbertProblem>::ComputeReciprocalStoppingTime(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, nDustGroups_> alpha{};
	for (int g = 0; g < nDustGroups_; ++g) {
		alpha[g] = 1.0 / t_stop;
	}
	return alpha;
}

/// rho/rho_c from psi, inside the sphere or in the hot medium
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto beDensity(double psi, bool inside, double psiR, double kappa) -> double
{
	return inside ? std::exp(-psi) : std::exp(-psiR) / kappa * std::exp(-(psi - psiR) / kappa);
}

/// The Lane-Emden table: psi on a uniform grid in xi of step h that has xi_max as a point, so the jump
/// in density there falls between two RK4 steps and RK4 keeps its order on both sides. Past xi_max the
/// right-hand side is the density of the hot medium, so its mass is part of the potential.
struct LaneEmdenTable {
	double h{};
	std::vector<double> psi; // psi at xi = m h, m = 0, 1, ...
	double psiR{};		 // psi(xi_max)
};

auto integrateLaneEmden(double xi_out, double kappa, double xi_end, int n_inside) -> LaneEmdenTable
{
	const double h = xi_out / n_inside; // n_inside steps inside the sphere
	const int nall = std::max(n_inside, static_cast<int>(std::ceil(xi_end / h))) + 1;

	LaneEmdenTable t{.h = h, .psi = std::vector<double>(nall + 1, 0.0), .psiR = 0.0};
	// psi = xi^2/6 - xi^4/120 near the centre, so start one step out
	double y0 = h * h / 6.0 - h * h * h * h / 120.0;
	double y1 = h / 3.0 - h * h * h / 30.0;
	t.psi[1] = y0;
	for (int m = 1; m < nall; ++m) { // the step from xi = m h to (m + 1) h
		const bool inside = m < n_inside;
		if (m == n_inside) {
			t.psiR = t.psi[n_inside];
		}
		const double psiR = t.psiR;
		auto const f = [&](double x, double p, double dp, double &dp_out, double &ddp_out) {
			dp_out = dp;
			ddp_out = beDensity(p, inside, psiR, kappa) - 2.0 * dp / x;
		};
		const double x = m * h;
		double k1a = NAN;
		double k1b = NAN;
		double k2a = NAN;
		double k2b = NAN;
		double k3a = NAN;
		double k3b = NAN;
		double k4a = NAN;
		double k4b = NAN;
		f(x, y0, y1, k1a, k1b);
		f(x + h / 2, y0 + h / 2 * k1a, y1 + h / 2 * k1b, k2a, k2b);
		f(x + h / 2, y0 + h / 2 * k2a, y1 + h / 2 * k2b, k3a, k3b);
		f(x + h, y0 + h * k3a, y1 + h * k3b, k4a, k4b);
		y0 += h / 6 * (k1a + 2 * k2a + 2 * k3a + k4a);
		y1 += h / 6 * (k1b + 2 * k2b + 2 * k3b + k4b);
		t.psi[m + 1] = y0;
	}
	t.psiR = t.psi[n_inside];
	return t;
}

/// The equilibrium state at (x, y, z), relative to the centre of the sphere: total density and pressure
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void equilibriumState(double x, double y, double z, double &rho_tot, double &pressure)
{
	const double a = 1.0 / std::sqrt(4.0 * M_PI);
	const double xi = std::sqrt(x * x + y * y + z * z) / a;
	const int s = amrex::Clamp(static_cast<int>(std::floor(xi / table_h)), 0, table_n - 2);
	const double w = xi / table_h - s;
	const double psi = (1.0 - w) * table_psi[s] + w * table_psi[s + 1];
	const bool inside = xi < xi_max;
	rho_tot = beDensity(psi, inside, table_psiR, contrast);
	pressure = rho_tot * (inside ? 1.0 : contrast);
}

/// The conserved state of the mixture at rest at (x, y, z), relative to the centre
template <typename Array4>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void setEquilibriumCell(Array4 const &cons, int i, int j, int k, double x, double y, double z)
{
	using HS = HydroSystem<BonnorEbertProblem>;
	double rho_tot = NAN;
	double pressure = NAN;
	equilibriumState(x, y, z, rho_tot, pressure);
	const double rho_gas = rho_tot / (1.0 + dust_to_gas);
	const double rho_dust = rho_tot * dust_to_gas / ((1.0 + dust_to_gas) * n_dust_groups);
	const double eint = pressure / (gamma_gas - 1.0);

	cons(i, j, k, HS::density_index) = rho_gas;
	cons(i, j, k, HS::x1Momentum_index) = 0.0;
	cons(i, j, k, HS::x2Momentum_index) = 0.0;
	cons(i, j, k, HS::x3Momentum_index) = 0.0;
	cons(i, j, k, HS::energy_index) = eint;
	cons(i, j, k, HS::internalEnergy_index) = eint;
	for (int g = 0; g < n_dust_groups; ++g) {
		const int offset = g * HS::numDustVars_;
		cons(i, j, k, HS::dustDensity_index + offset) = rho_dust;
		cons(i, j, k, HS::x1DustMomentum_index + offset) = 0.0;
		cons(i, j, k, HS::x2DustMomentum_index + offset) = 0.0;
		cons(i, j, k, HS::x3DustMomentum_index + offset) = 0.0;
	}
}

template <> void QuokkaSimulation<BonnorEbertProblem>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = grid_elem.prob_hi_;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = prob_lo[0] + (i + 0.5) * dx[0] - 0.5 * (prob_lo[0] + prob_hi[0]);
		const double y = prob_lo[1] + (j + 0.5) * dx[1] - 0.5 * (prob_lo[1] + prob_hi[1]);
		const double z = prob_lo[2] + (k + 0.5) * dx[2] - 0.5 * (prob_lo[2] + prob_hi[2]);
		setEquilibriumCell(state_cc, i, j, k, x, y, z);
	});
}

template <>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<BonnorEbertProblem>::setCustomBoundaryConditions(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &consVar, int /*dcomp*/,
							       int /*numcomp*/, amrex::GeometryData const &geom, const amrex::Real /*time*/,
							       const amrex::BCRec * /*bcr*/, int /*bcomp*/, int /*orig_comp*/)
{
	// the ghost cells hold the equilibrium state at their centres
	auto const [i, j, k] = iv.dim3();
	const double x = geom.ProbLo(0) + (i + 0.5) * geom.CellSize(0) - 0.5 * (geom.ProbLo(0) + geom.ProbHi(0));
	const double y = geom.ProbLo(1) + (j + 0.5) * geom.CellSize(1) - 0.5 * (geom.ProbLo(1) + geom.ProbHi(1));
	const double z = geom.ProbLo(2) + (k + 0.5) * geom.CellSize(2) - 0.5 * (geom.ProbLo(2) + geom.ProbHi(2));
	setEquilibriumCell(consVar, i, j, k, x, y, z);
}

/// The state of the sphere: the largest total density, the radius of the sphere with the volume of the
/// cells denser than the geometric mean of the two densities at the edge, and the mean Mach number (of
/// the gas, against the sound speed of the mixture) inside the initial radius. Also the largest gas and
/// dust densities.
struct SphereMeasures {
	double rho_c{};
	double radius{};
	double mean_mach{};
	double rho_gas_max{};
	double rho_dust_max{};
};

auto measureSphere(QuokkaSimulation<BonnorEbertProblem> &sim) -> SphereMeasures
{
	using HS = HydroSystem<BonnorEbertProblem>;
	amrex::MultiFab const &state = sim.state_new_cc_[0];
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = sim.Geom(0).CellSizeArray();
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = sim.Geom(0).ProbLoArray();
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = sim.Geom(0).ProbHiArray();
	const double R = xi_max / std::sqrt(4.0 * M_PI);
	const double threshold = std::exp(-table_psiR) / std::sqrt(contrast);
	auto const &cons = state.const_arrays();

	auto const result = amrex::ParReduce(
	    amrex::TypeList<amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>{},
	    amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real>{}, state, amrex::IntVect(0),
	    [=] AMREX_GPU_DEVICE(int bx, int i, int j,
				 int k) noexcept -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> {
		    const double x = prob_lo[0] + (i + 0.5) * dx[0] - 0.5 * (prob_lo[0] + prob_hi[0]);
		    const double y = prob_lo[1] + (j + 0.5) * dx[1] - 0.5 * (prob_lo[1] + prob_hi[1]);
		    const double z = prob_lo[2] + (k + 0.5) * dx[2] - 0.5 * (prob_lo[2] + prob_hi[2]);
		    const double rho_gas = cons[bx](i, j, k, HS::density_index);
		    double rho_dust = 0.0;
		    for (int g = 0; g < n_dust_groups; ++g) {
			    rho_dust += cons[bx](i, j, k, HS::dustDensity_index + g * HS::numDustVars_);
		    }
		    const double rho_tot = rho_gas + rho_dust;
		    const double px = cons[bx](i, j, k, HS::x1Momentum_index);
		    const double py = cons[bx](i, j, k, HS::x2Momentum_index);
		    const double pz = cons[bx](i, j, k, HS::x3Momentum_index);
		    const double p2 = px * px + py * py + pz * pz;
		    const double pressure = (gamma_gas - 1.0) * (cons[bx](i, j, k, HS::energy_index) - 0.5 * p2 / rho_gas);
		    const double mach = std::sqrt(p2) / rho_gas / std::sqrt(pressure / rho_tot);
		    const bool in_sphere = x * x + y * y + z * z < R * R;
		    return {rho_tot, rho_gas, rho_dust, rho_tot > threshold ? 1.0 : 0.0, in_sphere ? mach : 0.0, in_sphere ? 1.0 : 0.0};
	    });

	double rho_c = amrex::get<0>(result);
	double rho_gas_max = amrex::get<1>(result);
	double rho_dust_max = amrex::get<2>(result);
	double n_dense = amrex::get<3>(result);
	double mach_sum = amrex::get<4>(result);
	double n_in = amrex::get<5>(result);
	amrex::ParallelDescriptor::ReduceRealMax(rho_c);
	amrex::ParallelDescriptor::ReduceRealMax(rho_gas_max);
	amrex::ParallelDescriptor::ReduceRealMax(rho_dust_max);
	amrex::ParallelDescriptor::ReduceRealSum(n_dense);
	amrex::ParallelDescriptor::ReduceRealSum(mach_sum);
	amrex::ParallelDescriptor::ReduceRealSum(n_in);

	const double volume = n_dense * dx[0] * dx[1] * dx[2];
	return SphereMeasures{
	    .rho_c = rho_c,
	    .radius = std::cbrt(3.0 * volume / (4.0 * M_PI)),
	    .mean_mach = mach_sum / n_in,
	    .rho_gas_max = rho_gas_max,
	    .rho_dust_max = rho_dust_max,
	};
}

auto problem_main() -> int
{
	amrex::ParmParse const pp("problem");
	pp.query("xi_max", xi_max);
	pp.query("contrast", contrast);
	pp.query("dust_to_gas", dust_to_gas);
	pp.query("t_stop", t_stop);
	// Honghu.jl holds its sphere to 10% and 5% at 32^3 after one sound-crossing time. Quokka applies the gravitational
	// kick once at the end of the step, a first-order split that lets the sphere drift further, so the default
	// tolerances are wider.
	double rho_c_tol = 0.15;  // largest relative change of the central (total) density, and of the largest dust density
	double radius_tol = 0.08; // largest relative change of the radius
	pp.query("rho_c_tol", rho_c_tol);
	pp.query("radius_tol", radius_tol);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(xi_max < 6.451, "problem.xi_max is past the critical 6.451: the sphere is unstable");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dust_to_gas >= 0.0, "problem.dust_to_gas must be non-negative");

	int status = 0;

	// the critical sphere: rho_c / rho_edge = 14.04 at xi = 6.451 (Bonnor 1956)
	const double critical_contrast = std::exp(integrateLaneEmden(6.451, contrast, 6.451, 6451).psiR);
	amrex::Print() << "Lane-Emden: rho_c/rho(R) at xi = 6.451 is " << critical_contrast << " (Bonnor 1956: 14.04)\n";
	if (std::abs(critical_contrast / 14.04 - 1.0) > 1.0e-3) {
		amrex::Print() << "FAIL: the Lane-Emden integration is wrong\n";
		status = 1;
	}

	// the table reaches the corners of the ghost cells, a few cells past the box
	{
		amrex::ParmParse const pp_geom("geometry");
		amrex::ParmParse const pp_amr("amr");
		std::vector<double> lo;
		std::vector<double> hi;
		std::vector<int> n_cell;
		pp_geom.getarr("prob_lo", lo);
		pp_geom.getarr("prob_hi", hi);
		pp_amr.getarr("n_cell", n_cell);
		double reach = 0.0;
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			const double half = 0.5 * (hi[d] - lo[d]);
			reach = std::max(reach, half + 10.0 * (2.0 * half / n_cell[d]));
		}
		const double xi_end = std::numbers::sqrt3 * reach * std::sqrt(4.0 * M_PI);
		// a step of 1e-3 in xi, coarser if needed for the table to fit: it holds at most xi_end / h + 3 points
		const int n_inside = std::min(static_cast<int>(std::ceil(xi_max / 1.0e-3)), static_cast<int>(std::floor((n_table - 4) * xi_max / xi_end)));
		const LaneEmdenTable t = integrateLaneEmden(xi_max, contrast, xi_end, n_inside);
		AMREX_ALWAYS_ASSERT(static_cast<int>(t.psi.size()) <= n_table);
		table_h = t.h;
		table_psiR = t.psiR;
		table_n = static_cast<int>(t.psi.size());
		std::copy(t.psi.begin(), t.psi.end(), table_psi.begin());
	}
	amrex::Print() << "Bonnor-Ebert sphere: xi_max = " << xi_max << ", R = " << xi_max / std::sqrt(4.0 * M_PI)
		       << ", rho_c/rho(R) = " << std::exp(table_psiR) << ", dust_to_gas = " << dust_to_gas << ", t_stop = " << t_stop << "\n";

	QuokkaSimulation<BonnorEbertProblem> sim;
	sim.setInitialConditions();
	const SphereMeasures m0 = measureSphere(sim);
	sim.evolve();
	const SphereMeasures m1 = measureSphere(sim);

	const double drho = m1.rho_c / m0.rho_c - 1.0;
	const double dradius = m1.radius / m0.radius - 1.0;
	amrex::Print() << "\nAt t = " << sim.tNew_[0] << ":\n";
	amrex::Print() << "  central density: " << m0.rho_c << " -> " << m1.rho_c << ", relative change " << drho << "\n";
	amrex::Print() << "  radius:          " << m0.radius << " -> " << m1.radius << ", relative change " << dradius << "\n";
	amrex::Print() << "  mean Mach number in the sphere: " << m1.mean_mach << "\n";
	if (dust_to_gas > 0.0) {
		amrex::Print() << "  largest gas density:  " << m0.rho_gas_max << " -> " << m1.rho_gas_max << "\n";
		amrex::Print() << "  largest dust density: " << m0.rho_dust_max << " -> " << m1.rho_dust_max << "\n";
	}

	if (std::abs(drho) > rho_c_tol) {
		amrex::Print() << "FAIL: the central density changed by more than " << rho_c_tol << "\n";
		status = 1;
	}
	if (std::abs(dradius) > radius_tol) {
		amrex::Print() << "FAIL: the radius changed by more than " << radius_tol << "\n";
		status = 1;
	}
	if (dust_to_gas > 0.0 && std::abs(m1.rho_dust_max / m0.rho_dust_max - 1.0) > rho_c_tol) {
		amrex::Print() << "FAIL: the largest dust density changed by more than " << rho_c_tol << "\n";
		status = 1;
	}
	if (status == 0) {
		amrex::Print() << "PASS: the sphere stays\n";
	}
	return status;
}
