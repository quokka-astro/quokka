// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testMathUnitTests.cpp
/// \brief Unit tests of the math utilities (ODE integration and bracketing root finding) and of the gamma-law EOS, on host and device.
///

#include "AMReX_BCRec.H"
#include "AMReX_BoxArray.H"
#include "AMReX_DistributionMapping.H"
#include "AMReX_Geometry.H"
#include "AMReX_Gpu.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_MultiFab.H"

#include "math/ODEIntegrate.hpp"
#include "math/StateConservativeInterp.hpp"
#include "math/bracketing_root_finding.hpp"
#include "math/linear_algebra.hpp"
#include "math/root_finding.hpp"
#include "math/rosenbrock/rosenbrock.hpp"
#include "math/rosenbrock/tableaus.hpp"
#include "radiation/radiation_system.hpp"
#include "util/BC.hpp"
#include "util/valarray.hpp"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <format>
#include <iostream>
#include <limits>
#include <numbers>

struct ODETest {};

constexpr double seconds_in_year = 3.154e7;

// function definitions

using amrex::Real;

constexpr double Tgas0 = 6000.;			  // K
constexpr double rho0 = 0.01 * (C::m_p + C::m_e); // g cm^-3

template <> struct quokka::EOS_Traits<ODETest> {
	static constexpr double mean_molecular_weight = C::m_u;
	static constexpr double gamma = 5. / 3.;
};

// gas used by TestEOSIdeal
struct EOSTestGas {};
template <> struct quokka::EOS_Traits<EOSTestGas> {
	static constexpr double mean_molecular_weight = 0.6 * C::m_u;
	static constexpr double gamma = 1.4; // not 5/3, so the test fails if gamma comes from anywhere but EOS_Traits
};

// isothermal gas used by TestEOSIdeal
struct EOSTestIso {};
template <> struct quokka::EOS_Traits<EOSTestIso> {
	static constexpr double gamma = 1.0;
	static constexpr double cs_isothermal = 2.0e5;
	static constexpr double mean_molecular_weight = NAN;
};

// full-physics tag used by TestStateConservativeInterp
struct InterpTestProblem {};
template <> struct Physics_Traits<InterpTestProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numMassScalars = 2;
	static constexpr int numPassiveScalars = 2;
	static constexpr bool is_dust_enabled = true;
	static constexpr bool is_dust_gsd_enabled = true;
	static constexpr int nDustGroups = 1;
	static constexpr bool is_radiation_enabled = true;
	static constexpr int nGroups = 2;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double c_light = 1.0;
	static constexpr double radiation_constant = 1.0;
};
template <> struct RadSystem_Traits<InterpTestProblem> {
	static constexpr double c_hat_over_c = 1.0;
	static constexpr double Erad_floor = 0.0;
	static constexpr double energy_unit = C::ev2erg;
	static constexpr double beta_order = 1;
	static constexpr OpacityModel opacity_model = OpacityModel::piecewise_constant_opacity;
	static constexpr amrex::GpuArray<double, 3> thermalRadBoundaries{0.0, 1.0, 10.0};
};

struct ODEUserData {
	amrex::Real rho;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto cooling_function(Real const rho, Real const T) -> Real
{
	// use fitting function from Koyama & Inutsuka (2002)
	Real const gamma_heat = 2.0e-26;
	Real const lambda_cool = gamma_heat * (1.0e7 * std::exp(-114800. / (T + 1000.)) + 14. * std::sqrt(T) * std::exp(-92. / T));
	Real const rho_over_mh = rho / (C::m_p + C::m_e);
	Real const cooling_source_term = rho_over_mh * gamma_heat - (rho_over_mh * rho_over_mh) * lambda_cool;
	return cooling_source_term;
}

struct ODECoolingFunctor {
	Real rho;

	AMREX_GPU_HOST_DEVICE explicit ODECoolingFunctor(Real rho_in) : rho(rho_in) {}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(Real /*t*/, quokka::valarray<Real, 1> &y_data, quokka::valarray<Real, 1> &y_rhs) const -> int
	{
		// compute temperature
		Real const Eint = y_data[0];
		Real const T = quokka::EOS<ODETest>::ComputeTgasFromEint(rho, Eint);

		// compute cooling function
		y_rhs[0] = cooling_function(rho, T);
		return 0;
	}
};

namespace
{

auto TestODEIntegration() -> int
{
	// set up initial conditions
	const Real Eint0 = quokka::EOS<ODETest>::ComputeEintFromTgas(rho0, Tgas0);
	const Real Edot0 = cooling_function(rho0, Tgas0);
	const Real tcool = std::abs(Eint0 / Edot0);
	const Real max_time = 10.0 * tcool;

	std::cout << "Initial temperature: " << Tgas0 << '\n';
	std::cout << "Initial cooling time: " << tcool / seconds_in_year << '\n';
	std::cout << "Initial edot = " << Edot0 << '\n';

	// solve cooling
	ODECoolingFunctor const coolingFunctor(rho0);
	quokka::valarray<Real, 1> y = {Eint0};
	quokka::valarray<Real, 1> const abstol = 1.0e-20 * y;
	const Real rtol = 1.0e-4; // appropriate for RK12
	int steps_taken = 0;
	rk_adaptive_integrate(coolingFunctor, 0, y, max_time, rtol, abstol, steps_taken);

	const Real Tgas = quokka::EOS<ODETest>::ComputeTgasFromEint(rho0, y[0]);
	// for n_H = 0.01 cm^{-3} (for IK cooling function)
	const Real Teq = 160.52611612610758;
	const Real Terr_rel = std::abs(Tgas - Teq) / Teq;
	const Real reltol = 1.0e-4; // relative error tolerance

	std::cout << "Final temperature: " << Tgas << '\n';
	std::cout << "Relative error: " << Terr_rel << '\n';

	// Cleanup and exit
	int status = 0;
	if ((Terr_rel > reltol) || (std::isnan(Terr_rel))) {
		status = 1;
	}
	return status;
}

constexpr int nfunc = 12;
constexpr int nsolver = 3;
constexpr int max_iter_budget = 200;
constexpr int max_iter_smooth = 20; // bound for superlinearly convergent cases
constexpr std::array<const char *, nsolver> solver_names = {"Brent", "ModAB", "TOMS748"};

struct TestCase {
	const char *name;
	Real a;
	Real b;
	Real root;
	bool smooth; // simple root of a smooth function: superlinear convergence expected
};

// clang-format off
const std::array<TestCase, nfunc> cases = {{
    {.name = "x^2 - 2", .a = 0.0, .b = 2.0, .root = std::numbers::sqrt2, .smooth = true},
    {.name = "x^3 - 2x - 5", .a = 2.0, .b = 3.0, .root = 2.0945514815423265, .smooth = true},
    {.name = "cos(x) - x", .a = 0.0, .b = 1.0, .root = 0.7390851332151607, .smooth = true},
    {.name = "exp(x) - 10", .a = 0.0, .b = 5.0, .root = std::numbers::ln10, .smooth = true},
    {.name = "x^10 - 1", .a = 0.0, .b = 1.3, .root = 1.0, .smooth = true},
    {.name = "(x - 1)^3", .a = 0.0, .b = 3.0, .root = 1.0, .smooth = false},
    {.name = "tanh(1000 (x - 0.3))", .a = 0.0, .b = 1.0, .root = 0.3, .smooth = false},
    {.name = "step at 0.3", .a = 0.0, .b = 1.0, .root = 0.3, .smooth = false},
    {.name = "log(x), reversed", .a = 5.0, .b = 0.5, .root = 1.0, .smooth = true},
    {.name = "x, root at left end", .a = 0.0, .b = 1.0, .root = 0.0, .smooth = true},
    {.name = "1e-10 (x - 1e5)", .a = 0.0, .b = 1.0e10, .root = 1.0e5, .smooth = true},
    {.name = "1e300 (x^3 - 0.027)", .a = 0.0, .b = 1.0, .root = 0.3, .smooth = false}, // interpolation overflows
}};
// clang-format on

struct TestFunction {
	int id;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(Real x) const -> Real
	{
		switch (id) {
			case 0:
				return x * x - 2.0;
			case 1:
				return x * x * x - 2.0 * x - 5.0;
			case 2:
				return std::cos(x) - x;
			case 3:
				return std::exp(x) - 10.0;
			case 4:
				return std::pow(x, 10) - 1.0;
			case 5:
				return (x - 1.0) * (x - 1.0) * (x - 1.0);
			case 6:
				return std::tanh(1000.0 * (x - 0.3));
			case 7:
				return (x < 0.3) ? -1.0 : 1.0;
			case 8:
				return std::log(x);
			case 9:
				return x;
			case 10:
				return 1.0e-10 * (x - 1.0e5);
			default:
				return 1.0e300 * (x * x * x - 0.027);
		}
	}
};

struct Result {
	Real root;
	int iter;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto solve(int solver, int func, Real a, Real b) -> Result
{
	const TestFunction f{func};
	const quokka::math::eps_tolerance<Real> tol{};
	int iter = max_iter_budget;
	std::pair<Real, Real> r{};
	if (solver == 0) {
		r = quokka::math::brent_solve(f, a, b, tol, iter);
	} else if (solver == 1) {
		r = quokka::math::modab_solve(f, a, b, tol, iter);
	} else {
		// toms748_solve requires a < b
		const Real lo = amrex::min(a, b);
		const Real hi = amrex::max(a, b);
		r = quokka::math::toms748_solve(f, lo, hi, tol, iter);
	}
	return Result{.root = r.second / 2 + r.first / 2, .iter = iter};
}

auto TestRootFinding() -> int
{
	constexpr int ntest = nfunc * nsolver;

	// The overflow test case raises FE_OVERFLOW/FE_INVALID on purpose, so suspend the FP-exception traps
	// that the test suite enables (amrex.fpe_trap_*) while the solvers run on the host.
	std::fenv_t fenv{};
	std::feholdexcept(&fenv);

	// host
	std::array<Result, ntest> host{};
	for (int n = 0; n < ntest; ++n) {
		host[n] = solve(n % nsolver, n / nsolver, cases[n / nsolver].a, cases[n / nsolver].b);
	}

	// device
	std::array<Real, nfunc> a_h{};
	std::array<Real, nfunc> b_h{};
	for (int i = 0; i < nfunc; ++i) {
		a_h[i] = cases[i].a;
		b_h[i] = cases[i].b;
	}
	amrex::Gpu::DeviceVector<Real> a_d(nfunc);
	amrex::Gpu::DeviceVector<Real> b_d(nfunc);
	amrex::Gpu::DeviceVector<Result> dev_d(ntest);
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, a_h.begin(), a_h.end(), a_d.begin());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, b_h.begin(), b_h.end(), b_d.begin());
	const Real *a_ptr = a_d.data();
	const Real *b_ptr = b_d.data();
	Result *dev_ptr = dev_d.data();
	amrex::ParallelFor(ntest, [=] AMREX_GPU_DEVICE(int n) noexcept {
		const int func = n / nsolver;
		dev_ptr[n] = solve(n % nsolver, func, a_ptr[func], b_ptr[func]);
	});
	std::array<Result, ntest> dev{};
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, dev_d.begin(), dev_d.end(), dev.begin());
	std::fesetenv(&fenv);

	// check: the bracket midpoint must match the exact root to a few ulp of the scale, and smooth simple roots must converge in few iterations
	int status = 0;
	std::cout << std::format("{:<24}{:<9}{:>6}{:>6}{:>12}{:>12}\n", "function", "solver", "iter", "(dev)", "rel err", "(dev)");
	for (int n = 0; n < ntest; ++n) {
		const TestCase &tc = cases[n / nsolver];
		const Real scale = (tc.root == 0) ? 1.0 : std::abs(tc.root);
		const Real reltol = 1.0e-13;
		const Real err_h = std::abs(host[n].root - tc.root) / scale;
		const Real err_d = std::abs(dev[n].root - tc.root) / scale;
		const int iter_limit = tc.smooth ? max_iter_smooth : max_iter_budget - 1;
		const bool ok = (err_h <= reltol) && (err_d <= reltol) && (host[n].iter <= iter_limit) && (dev[n].iter <= iter_limit);
		std::cout << std::format("{:<24}{:<9}{:>6}{:>6}{:>12.2e}{:>12.2e}{}\n", tc.name, solver_names[n % nsolver], host[n].iter, dev[n].iter, err_h,
					 err_d, ok ? "" : "  FAIL");
		if (!ok) {
			status = 1;
		}
	}

	std::cout << (status == 0 ? "Root finding: all tests passed.\n" : "Root finding: FAILED.\n");
	return status;
}

auto TestEOSIdeal() -> int
{
	using EOS = quokka::EOS<EOSTestGas>;
	constexpr Real gamma = quokka::EOS_Traits<EOSTestGas>::gamma;
	constexpr Real mbar = quokka::EOS_Traits<EOSTestGas>::mean_molecular_weight;
	constexpr Real rho = 2.3e-24;
	constexpr Real T = 8000.;
	constexpr Real Eint = rho * C::k_B * T / ((gamma - 1.0) * mbar);
	constexpr Real P = (gamma - 1.0) * Eint;
	constexpr Real Tfloor = 1.0e-10; // Microphysics eos() resets e < 1e-200 to this temperature and raises any lower T to it
	constexpr Real rho_floor = 1.0e-100;
	constexpr Real reltol = 1.0e-14;

	int status = 0;
	const auto check = [&status](const char *name, Real value, Real expected) {
		const Real err = std::abs(value - expected) / std::abs(expected);
		const bool ok = err <= reltol;
		std::cout << std::format("{:<36}{:>24.16e}{:>24.16e}{:>12.2e}{}\n", name, value, expected, err, ok ? "" : "  FAIL");
		if (!ok) {
			status = 1;
		}
	};

	// regular state
	check("Tgas(rho, Eint)", EOS::ComputeTgasFromEint(rho, Eint), (gamma - 1.0) * mbar * Eint / (rho * C::k_B));
	check("Eint(rho, T)", EOS::ComputeEintFromTgas(rho, T), rho * C::k_B * T / ((gamma - 1.0) * mbar));
	check("Eint(rho, P)", EOS::ComputeEintFromPres(rho, P), P / (gamma - 1.0));
	check("dEint/dT(rho, T)", EOS::ComputeEintTempDerivative(rho, T), rho * C::k_B / ((gamma - 1.0) * mbar));
	check("P(rho, Eint)", EOS::ComputePressure(rho, Eint), (gamma - 1.0) * Eint);
	check("cs(rho, P)", EOS::ComputeSoundSpeed(rho, P), std::sqrt(gamma * P / rho));
	const auto [deint_dRho, deint_dP, dRho_dP, dP_dRho_s, G] = EOS::ComputeOtherDerivatives(rho, P);
	if (deint_dRho != 0.0) {
		std::cout << "deint_dRho = " << deint_dRho << " (expected 0)  FAIL\n";
		status = 1;
	}
	check("deint_dP(rho, P)", deint_dP, 1.0 / ((gamma - 1.0) * rho));
	check("dRho_dP(rho, P)", dRho_dP, rho / P);
	check("dP_dRho_s(rho, P)", dP_dRho_s, gamma * P / rho);
	check("G(rho, P)", G, 0.5 * (1.0 + gamma));

	// floors
	check("Tgas(rho, 0)", EOS::ComputeTgasFromEint(rho, 0.0), Tfloor);
	check("Tgas(rho, -1e-12)", EOS::ComputeTgasFromEint(rho, -1.0e-12), Tfloor);
	check("Eint(rho, 0)", EOS::ComputeEintFromTgas(rho, 0.0), rho * C::k_B * Tfloor / ((gamma - 1.0) * mbar));
	check("P(rho, 0)", EOS::ComputePressure(rho, 0.0), rho * C::k_B * Tfloor / mbar);
	check("P(0, Eint)", EOS::ComputePressure(0.0, Eint), rho_floor * C::k_B * Tfloor / mbar);

	// NaN rho or T is raised to the floor, as Microphysics's eos() did (max(floor, NaN) = floor).
	// Comparisons with NaN may raise FE_INVALID, so suspend the FP-exception traps the test suite can enable.
	// The volatile reads and writes keep the NaN operations between feholdexcept and fesetenv.
	std::fenv_t fenv{};
	std::feholdexcept(&fenv);
	const volatile Real nan = std::numeric_limits<Real>::quiet_NaN();
	const volatile Real Eint_nanT = EOS::ComputeEintFromTgas(rho, nan);
	const volatile Real cs_nanrho = EOS::ComputeSoundSpeed(nan, P);
	std::fesetenv(&fenv);
	check("Eint(rho, NaN)", Eint_nanT, rho * C::k_B * Tfloor / ((gamma - 1.0) * mbar));
	check("cs(NaN, P)", cs_nanrho, std::sqrt(gamma * P / rho_floor));

	// isothermal
	check("P_iso(rho, Eint)", quokka::EOS<EOSTestIso>::ComputePressure(rho, Eint), rho * 2.0e5 * 2.0e5);

	// device: the floors must hold in device code too
	amrex::Gpu::DeviceVector<Real> T_d(2);
	Real *const T_ptr = T_d.data();
	amrex::ParallelFor(2, [=] AMREX_GPU_DEVICE(int n) noexcept { T_ptr[n] = EOS::ComputeTgasFromEint(rho, (n == 0) ? Eint : 0.0); });
	std::array<Real, 2> T_h{};
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, T_d.begin(), T_d.end(), T_h.begin());
	check("Tgas(rho, Eint) (device)", T_h[0], (gamma - 1.0) * mbar * Eint / (rho * C::k_B));
	check("Tgas(rho, 0) (device)", T_h[1], Tfloor);

	std::cout << (status == 0 ? "EOSIdeal: all tests passed.\n" : "EOSIdeal: FAILED.\n");
	return status;
}

/// y0' = -y0, y1' = L (y0 - y1), with L = 1e4: stiff, and with an exact solution. The integrator matrix
/// [[fac + 1, 0], [-L, fac + L]] needs a row swap whenever fac + 1 < L, i.e. on every step longer than about 1/L.
struct StiffLinearSystem {
	static constexpr int neqs = 2;
	static constexpr Real L = 1.0e4;

	AMREX_GPU_HOST_DEVICE static constexpr auto counts_toward_error(int /*n*/) -> bool { return true; }

	AMREX_GPU_HOST_DEVICE static void rhs(Real /*t*/, amrex::GpuArray<Real, neqs> &y, amrex::GpuArray<Real, neqs> &ydot)
	{
		ydot[0] = -y[0];
		ydot[1] = L * (y[0] - y[1]);
	}

	template <typename Matrix> AMREX_GPU_HOST_DEVICE void jac(Real /*t*/, amrex::GpuArray<Real, neqs> & /*y*/, Matrix &J) const
	{
		J(0, 0) = -1.0;
		J(0, 1) = 0.0;
		J(1, 0) = L;
		J(1, 1) = -L;
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto rtol(int /*n*/) -> Real { return 1.0e-8; }
	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto atol(int /*n*/) -> Real { return 1.0e-14; }
	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto passive_floor() -> Real { return 1.0e-30; } // every entry counts

	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto valid_state(const amrex::GpuArray<Real, neqs> &y) -> bool
	{
		return std::isfinite(y[0]) && std::isfinite(y[1]);
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto valid_update(const amrex::GpuArray<Real, neqs> & /*y*/, const amrex::GpuArray<Real, neqs> & /*ynew*/)
	    -> bool
	{
		return true;
	}
};

/// StiffLinearSystem with a NaN in its analytic Jacobian, in an entry that is zero.
struct NaNJacobianSystem : StiffLinearSystem {
	template <typename Matrix> AMREX_GPU_HOST_DEVICE void jac(Real t, amrex::GpuArray<Real, neqs> &y, Matrix &J) const
	{
		StiffLinearSystem::jac(t, y, J);
		J(0, 1) = std::numeric_limits<Real>::quiet_NaN();
	}
};

template <bool pivot> struct RosenbrockTestOptions : quokka::math::rosenbrock::DefaultOptions {
	static constexpr bool pivoting = pivot;
};

template <bool analytic, bool fallback> struct JacobianTestOptions : quokka::math::rosenbrock::DefaultOptions {
	static constexpr bool analytic_jacobian = analytic;
	static constexpr bool numerical_jacobian_fallback = fallback;
};

/// The integrator status in the output of RunRosenbrock.
auto StatusOf(const std::array<Real, 4> &out) -> quokka::math::rosenbrock::IntegratorStatus
{
	return static_cast<quokka::math::rosenbrock::IntegratorStatus>(static_cast<int>(out[2]));
}

/// Integrates System from t = 0 to 1 on the device with y = (1, 0) at t = 0. Returns the solution, the status and the
/// number of steps.
template <typename Tableau, typename Options, typename System> auto RunRosenbrock() -> std::array<Real, 4>
{
	namespace rb = quokka::math::rosenbrock;
	constexpr int nout = 4;
	amrex::Gpu::DeviceVector<Real> out_d(nout);
	Real *out = out_d.data();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*i*/) noexcept {
		System sys{};
		rb::State<System::neqs, Tableau::stages> rstate{};
		rstate.t = 0.0;
		rstate.tout = 1.0;
		rstate.y[0] = 1.0;
		rstate.y[1] = 0.0;
		const rb::IntegratorStatus status = rb::integrate<Tableau, Options>(sys, rstate, 100000);
		out[0] = rstate.y[0];
		out[1] = rstate.y[1];
		out[2] = static_cast<Real>(status);
		out[3] = rstate.n_step;
	});
	std::array<Real, nout> out_h{};
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, out_d.begin(), out_d.end(), out_h.begin());
	return out_h;
}

/// The largest relative error of a solution of StiffLinearSystem at t = 1.
auto StiffLinearSystemError(const std::array<Real, 4> &out) -> Real
{
	constexpr Real L = StiffLinearSystem::L;
	const Real y0_exact = std::exp(-1.0);
	const Real y1_exact = L / (L - 1.0) * (std::exp(-1.0) - std::exp(-L));
	return std::max(std::abs(out[0] / y0_exact - 1.0), std::abs(out[1] / y1_exact - 1.0));
}

/// Integrates StiffLinearSystem from t = 0 to 1 on the device and compares with the exact solution.
template <typename Tableau, bool pivot> auto TestRosenbrockTableau() -> int
{
	namespace rb = quokka::math::rosenbrock;
	const auto out = RunRosenbrock<Tableau, RosenbrockTestOptions<pivot>, StiffLinearSystem>();
	const Real err = StiffLinearSystemError(out);
	constexpr Real reltol = 1.0e-6;
	const bool ok = StatusOf(out) == rb::IntegratorStatus::Success && err < reltol;
	std::cout << std::format("Rosenbrock {:8} pivoting {:3}: status {}, {} steps, relative error {:.3e} {}\n", Tableau::name, pivot ? "on" : "off",
				 rb::StatusName(StatusOf(out)), static_cast<int>(out[3]), err, ok ? "" : "FAILED");
	return ok ? 0 : 1;
}

/// A non-finite analytic Jacobian must fail the burn without numerical_jacobian_fallback, and be replaced by the
/// finite-difference Jacobian with it. The finite-difference Jacobian alone must also give an accurate solution.
auto TestJacobianOptions() -> int
{
	namespace rb = quokka::math::rosenbrock;
	constexpr Real reltol = 1.0e-6;
	int status = 0;

	const auto no_fallback = RunRosenbrock<rb::Rodas4P, JacobianTestOptions<true, false>, NaNJacobianSystem>();
	const bool ok_no_fallback = StatusOf(no_fallback) == rb::IntegratorStatus::JacobianNotFinite;
	std::cout << std::format("Rosenbrock NaN Jacobian, no fallback: status {} {}\n", rb::StatusName(StatusOf(no_fallback)), ok_no_fallback ? "" : "FAILED");
	status += ok_no_fallback ? 0 : 1;

	const auto fallback = RunRosenbrock<rb::Rodas4P, JacobianTestOptions<true, true>, NaNJacobianSystem>();
	const Real err_fallback = StiffLinearSystemError(fallback);
	const bool ok_fallback = StatusOf(fallback) == rb::IntegratorStatus::Success && err_fallback < reltol;
	std::cout << std::format("Rosenbrock NaN Jacobian, fallback: status {}, {} steps, relative error {:.3e} {}\n", rb::StatusName(StatusOf(fallback)),
				 static_cast<int>(fallback[3]), err_fallback, ok_fallback ? "" : "FAILED");
	status += ok_fallback ? 0 : 1;

	const auto numerical = RunRosenbrock<rb::Rodas4P, JacobianTestOptions<false, false>, StiffLinearSystem>();
	const Real err_numerical = StiffLinearSystemError(numerical);
	const bool ok_numerical = StatusOf(numerical) == rb::IntegratorStatus::Success && err_numerical < reltol;
	std::cout << std::format("Rosenbrock numerical Jacobian: status {}, {} steps, relative error {:.3e} {}\n", rb::StatusName(StatusOf(numerical)),
				 static_cast<int>(numerical[3]), err_numerical, ok_numerical ? "" : "FAILED");
	status += ok_numerical ? 0 : 1;

	return status;
}

/// Solves A x = b on the device by dgefa and dgesl, for an n x n matrix with entries over twelve decades and a diagonal
/// too small to be the pivot, so that most steps interchange rows, and b = A (1, 2, ..., n). The factors are found with
/// and without pivoting. Returns the backward error of the pivoted solution, max |A x - b| / (max |A| max |x|) (near
/// machine epsilon for a stable factorization, however ill-conditioned A is), its info, and the info without pivoting.
template <int n> auto RunLinearAlgebra(const bool zero_first_pivot) -> std::array<Real, 3>
{
	constexpr int nout = 3;
	amrex::Gpu::DeviceVector<Real> out_d(nout);
	Real *out = out_d.data();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*i*/) noexcept {
		using Matrix = amrex::Array2D<Real, 0, n - 1, 0, n - 1>;
		Matrix a{};
		amrex::GpuArray<Real, n> b{};
		for (int i = 0; i < n; ++i) {
			for (int j = 0; j < n; ++j) {
				// a deterministic spread of signs and magnitudes, 10^-6 to 10^6
				const int h = (7 * i + 13 * j + 3 * i * j) % 25;
				a(i, j) = ((i + 2 * j) % 3 == 0 ? -1.0 : 1.0) * std::pow(10.0, 0.5 * (h - 12));
			}
		}
		if (zero_first_pivot) {
			a(0, 0) = 0.0;
		}
		for (int i = 0; i < n; ++i) {
			b[i] = 0.0;
			for (int j = 0; j < n; ++j) {
				b[i] += a(i, j) * static_cast<Real>(j + 1);
			}
		}

		Matrix lu = a;
		amrex::GpuArray<Real, n> x = b;
		amrex::GpuArray<std::int16_t, n> pivot{};
		int info = 0;
		quokka::math::dgefa<n, true>(lu, pivot, info);
		quokka::math::dgesl<n, true>(lu, pivot, x);

		Real amax = 0.0;
		Real xmax = 0.0;
		Real rmax = 0.0;
		for (int i = 0; i < n; ++i) {
			Real r = -b[i];
			for (int j = 0; j < n; ++j) {
				r += a(i, j) * x[j];
				amax = amrex::max(amax, std::abs(a(i, j)));
			}
			rmax = amrex::max(rmax, std::abs(r));
			xmax = amrex::max(xmax, std::abs(x[i]));
		}

		Matrix lu_nopivot = a;
		int info_nopivot = 0;
		quokka::math::dgefa<n, false>(lu_nopivot, pivot, info_nopivot);

		out[0] = rmax / (amax * xmax);
		out[1] = info;
		out[2] = info_nopivot;
	});
	std::array<Real, nout> out_h{};
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, out_d.begin(), out_d.end(), out_h.begin());
	return out_h;
}

/// dgefa and dgesl at the sizes of the networks (5-9 equations for the DType networks, 15 for primordial_chem, 23 for
/// GOW): with pivoting the backward error must be small, also with a zero first pivot; without pivoting, the zero
/// first pivot must be reported.
template <int n> auto TestLinearAlgebraSize() -> int
{
	constexpr Real tol = 1.0e-13;
	const auto out = RunLinearAlgebra<n>(false);
	const auto zero = RunLinearAlgebra<n>(true);
	const bool ok = out[0] < tol && static_cast<int>(out[1]) == 0 && zero[0] < tol && static_cast<int>(zero[1]) == 0 && static_cast<int>(zero[2]) == 1;
	std::cout << std::format("LU n = {:2}: backward error {:.3e}; zero first pivot: backward error {:.3e}, info without pivoting {} {}\n", n, out[0],
				 zero[0], static_cast<int>(zero[2]), ok ? "" : "FAILED");
	return ok ? 0 : 1;
}

/// dgefa on a matrix with a NaN and on one with an infinity, each in an entry that the elimination would not otherwise
/// read last: both must be reported with info = -1, with and without pivoting.
auto TestLinearAlgebraNonFinite() -> int
{
	constexpr int n = 4;
	constexpr int nout = 4;
	amrex::Gpu::DeviceVector<int> out_d(nout);
	int *out = out_d.data();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*i*/) noexcept {
		using Matrix = amrex::Array2D<Real, 0, n - 1, 0, n - 1>;
		Matrix a{};
		for (int i = 0; i < n; ++i) {
			a(i, i) = 2.0;
		}
		amrex::GpuArray<std::int16_t, n> pivot{};
		Matrix a_nan = a;
		a_nan(0, n - 1) = std::numeric_limits<Real>::quiet_NaN();
		Matrix a_inf = a;
		a_inf(n - 1, 0) = std::numeric_limits<Real>::infinity();
		Matrix m = a_nan;
		quokka::math::dgefa<n, true>(m, pivot, out[0]);
		m = a_nan;
		quokka::math::dgefa<n, false>(m, pivot, out[1]);
		m = a_inf;
		quokka::math::dgefa<n, true>(m, pivot, out[2]);
		m = a_inf;
		quokka::math::dgefa<n, false>(m, pivot, out[3]);
	});
	std::array<int, nout> out_h{};
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, out_d.begin(), out_d.end(), out_h.begin());
	const bool ok = out_h[0] == -1 && out_h[1] == -1 && out_h[2] == -1 && out_h[3] == -1;
	std::cout << std::format("LU non-finite entry: info {} {} (NaN, pivoting on/off), {} {} (infinity, pivoting on/off) {}\n", out_h[0], out_h[1], out_h[2],
				 out_h[3], ok ? "" : "FAILED");
	return ok ? 0 : 1;
}

auto TestLinearAlgebra() -> int
{
	int status = 0;
	status += TestLinearAlgebraSize<3>();
	status += TestLinearAlgebraSize<8>();
	status += TestLinearAlgebraSize<15>();
	status += TestLinearAlgebraSize<23>();
	status += TestLinearAlgebraNonFinite();
	return status;
}

auto TestRosenbrock() -> int
{
	namespace rb = quokka::math::rosenbrock;
	int status = TestLinearAlgebra();
	status += TestRosenbrockTableau<rb::ROS2S, true>();
	status += TestRosenbrockTableau<rb::ROS2S, false>();
	status += TestRosenbrockTableau<rb::Rodas3P, true>();
	status += TestRosenbrockTableau<rb::Rodas3P, false>();
	status += TestRosenbrockTableau<rb::Rodas4P, true>();
	status += TestRosenbrockTableau<rb::Rodas4P, false>();
	status += TestRosenbrockTableau<rb::Rodas5P, true>();
	status += TestRosenbrockTableau<rb::Rodas5P, false>();
	status += TestJacobianOptions();
	std::cout << (status == 0 ? "Rosenbrock: all tests passed.\n" : "Rosenbrock: FAILED.\n");
	return status;
}

auto TestStateConservativeInterp() -> int
{
	using PI = Physics_Indices<InterpTestProblem>;
	constexpr int nc = PI::nvarTotal_cc;
	constexpr int dens = PI::hydroFirstIndex;
	constexpr int px = dens + 1;
	constexpr int etot = dens + 4;
	constexpr int eint = dens + 5;
	constexpr int s0 = PI::pscalarFirstIndex;
	constexpr int s1 = s0 + 1;
	constexpr int dust_rho = PI::dustFirstIndex;
	constexpr int dust_px = dust_rho + 1;
	constexpr int dust_n = dust_rho + 4;
	constexpr int rad0 = PI::radFirstIndex;
	constexpr int rad1 = rad0 + 4;

	amrex::Box const cdom(amrex::IntVect(AMREX_D_DECL(0, 0, 0)), amrex::IntVect(AMREX_D_DECL(2, 2, 2)));
	amrex::IntVect const ratio(2);
	amrex::Box const fdom = amrex::refine(cdom, ratio);
	amrex::RealBox const rb(amrex::Array<Real, AMREX_SPACEDIM>{AMREX_D_DECL(0.0, 0.0, 0.0)},
				amrex::Array<Real, AMREX_SPACEDIM>{AMREX_D_DECL(3.0, 3.0, 3.0)});
	amrex::Array<int, AMREX_SPACEDIM> const is_per{AMREX_D_DECL(0, 0, 0)};
	amrex::Geometry const cgeom(cdom, rb, amrex::CoordSys::cartesian, is_per);
	amrex::Geometry const fgeom(fdom, rb, amrex::CoordSys::cartesian, is_per);

	// Coarse patch covering the 3^d stencil around parent cell (1,1,1); fine patch covering its 2^d children.
	amrex::Box const cvalid(amrex::IntVect(AMREX_D_DECL(1, 1, 1)), amrex::IntVect(AMREX_D_DECL(1, 1, 1)));
	amrex::Box const fvalid = amrex::refine(cvalid, ratio);
	amrex::BoxArray const cba(cvalid);
	amrex::BoxArray const fba(fvalid);
	amrex::DistributionMapping const dm(cba);

	amrex::Vector<amrex::BCRec> bcs(nc);
	for (int n = 0; n < nc; ++n) {
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			bcs[n].setLo(d, amrex::BCType::foextrap);
			bcs[n].setHi(d, amrex::BCType::foextrap);
		}
	}

	auto run_interp = [&](amrex::MFInterpolater &interp, amrex::MultiFab const &cmf, amrex::Box const &dest) -> amrex::MultiFab {
		amrex::MultiFab fmf(fba, dm, cmf.nComp(), 0);
		fmf.setVal(0.0);
		interp.interp(cmf, 0, fmf, 0, cmf.nComp(), amrex::IntVect(0), cgeom, fgeom, dest, ratio, bcs, 0);
		return fmf;
	};

	auto check_conservation = [&](amrex::MultiFab const &cmf, amrex::MultiFab const &fmf, char const *label) -> bool {
		amrex::FArrayBox chost(cmf[0].box(), nc, amrex::The_Pinned_Arena());
		amrex::FArrayBox fhost(fmf[0].box(), nc, amrex::The_Pinned_Arena());
		chost.copy<amrex::RunOn::Device>(cmf[0]);
		fhost.copy<amrex::RunOn::Device>(fmf[0]);
		amrex::Gpu::streamSynchronize();
		auto const ca = chost.const_array();
		auto const fa = fhost.const_array();

		constexpr Real inv_nchildren = Real(1.0) / static_cast<Real>(1 << AMREX_SPACEDIM);
		for (int n = 0; n < nc; ++n) {
			Real avg = 0.0;
			amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) { avg += fa(i, j, k, n); });
			avg *= inv_nchildren;
			Real const parent = ca(cvalid.smallEnd(), n);
			Real const scale = std::max(std::abs(parent), Real(1.0e-300));
			if (std::abs(avg - parent) > Real(1.0e-13) * scale) {
				std::cout << std::format("StateConservativeInterp [{}]: conservation failed for comp {} (avg={:.17e}, parent={:.17e})\n", label,
							 n, avg, parent);
				return false;
			}
		}
		return true;
	};

	int status = 0;
	quokka::StateConservativeInterp<InterpTestProblem> interp_m1(false);
	quokka::StateConservativeInterp<InterpTestProblem> interp_m4(true);

	// -------------------------------------------------------------------------
	// Case 1: Mechanism 2 (coupled M1 cone |F| > c E and hydro/dust ratio overshoot)
	// Works in 1D, 2D, and 3D.
	// -------------------------------------------------------------------------
	{
		amrex::MultiFab cmf(cba, dm, nc, 1);
		auto const ca = cmf.arrays();
		amrex::ParallelFor(cmf, cmf.nGrowVect(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
			for (int n = 0; n < nc; ++n) {
				ca[b](i, j, k, n) = 0.0;
			}
			Real rho = 1.0;
			Real mom = 0.95;
			Real x0 = 0.7;
			Real erad = 1.0;
			Real frad = 0.95;
			if (i == 0) {
				rho = 0.1;
				mom = 0.05;
				x0 = 0.5;
				erad = 0.1;
				frad = 0.05;
			} else if (i == 2) {
				rho = 10.0;
				mom = 1.0;
				x0 = 0.1;
				erad = 10.0;
				frad = 1.0;
			}
			ca[b](i, j, k, dens) = rho;
			ca[b](i, j, k, px) = mom;
			ca[b](i, j, k, etot) = 2.0 * rho;
			ca[b](i, j, k, eint) = rho * x0;
			ca[b](i, j, k, s0) = rho * x0;
			ca[b](i, j, k, s1) = rho * (1.0 - x0);

			ca[b](i, j, k, dust_rho) = rho;
			ca[b](i, j, k, dust_px) = mom;
			ca[b](i, j, k, dust_n) = rho * x0;

			ca[b](i, j, k, rad0) = erad;
			ca[b](i, j, k, rad0 + 1) = frad;
			// Smooth independent second radiation group should remain unflattened.
			ca[b](i, j, k, rad1) = 1.0 + 0.1 * static_cast<Real>(i);
			ca[b](i, j, k, rad1 + 1) = 0.2;
		});

		// Verify raw AMReX minmax reproduces both superluminal flux and velocity/ratio overshoot.
		amrex::MultiFab const fraw = run_interp(amrex::mf_linear_slope_minmax_interp, cmf, fdom);
		amrex::FArrayBox raw_h(fraw[0].box(), nc, amrex::The_Pinned_Arena());
		raw_h.copy<amrex::RunOn::Device>(fraw[0]);
		amrex::Gpu::streamSynchronize();
		auto const ra = raw_h.const_array();
		Real raw_max_f = 0.0;
		Real raw_max_v = 0.0;
		amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
			raw_max_f = std::max(raw_max_f, std::abs(ra(i, j, k, rad0 + 1)) / ra(i, j, k, rad0));
			raw_max_v = std::max(raw_max_v, ra(i, j, k, px) / ra(i, j, k, dens));
		});
		if (!(raw_max_f > 1.0 && raw_max_v > 0.95)) {
			std::cout << std::format("StateConservativeInterp [Case1]: raw minmax did not reproduce violation (f={:.4f}, v={:.4f})\n", raw_max_f,
						 raw_max_v);
			status += 1;
		}

		// Method 1: must preserve radiation realizability and exact conservation, without flattening rad1.
		amrex::MultiFab const fm1 = run_interp(interp_m1, cmf, fdom);
		if (!check_conservation(cmf, fm1, "Case1-m1")) {
			status += 1;
		}
		amrex::FArrayBox m1_h(fm1[0].box(), nc, amrex::The_Pinned_Arena());
		m1_h.copy<amrex::RunOn::Device>(fm1[0]);
		amrex::Gpu::streamSynchronize();
		auto const a1 = m1_h.const_array();
		bool m1_ok = true;
		amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
			Real const e0 = a1(i, j, k, rad0);
			Real const f0 = std::abs(a1(i, j, k, rad0 + 1)) / e0;
			if (!(e0 > 0.0 && f0 <= 1.0)) {
				m1_ok = false;
			}
			Real const sum_err = std::abs((a1(i, j, k, s0) + a1(i, j, k, s1)) - a1(i, j, k, dens)) / a1(i, j, k, dens);
			if (!(sum_err < 1.0e-13)) {
				m1_ok = false;
			}
		});
		if (!m1_ok) {
			std::cout << "StateConservativeInterp [Case1-m1]: radiation realizability or scalar sum FAILED\n";
			status += 1;
		}

		// Method 4: must bound velocity, specific internal energy, mass fractions, dust ratios, AND radiation.
		amrex::MultiFab const fm4 = run_interp(interp_m4, cmf, fdom);
		if (!check_conservation(cmf, fm4, "Case1-m4")) {
			status += 1;
		}
		amrex::FArrayBox m4_h(fm4[0].box(), nc, amrex::The_Pinned_Arena());
		m4_h.copy<amrex::RunOn::Device>(fm4[0]);
		amrex::Gpu::streamSynchronize();
		auto const a4 = m4_h.const_array();
		bool m4_ok = true;
		constexpr Real tol = 1.0e-12;
		amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
			Real const r = a4(i, j, k, dens);
			Real const v = a4(i, j, k, px) / r;
			Real const e = a4(i, j, k, eint) / r;
			Real const x0_f = a4(i, j, k, s0) / r;
			Real const x1_f = a4(i, j, k, s1) / r;
			Real const dr = a4(i, j, k, dust_rho);
			Real const dv = a4(i, j, k, dust_px) / dr;
			Real const dn_ratio = a4(i, j, k, dust_n) / dr;
			Real const e0 = a4(i, j, k, rad0);
			Real const f0 = std::abs(a4(i, j, k, rad0 + 1)) / e0;
			if (!(r > 0.0 && v >= 0.1 - tol && v <= 0.95 + tol && e >= 0.1 - tol && e <= 0.7 + tol && x0_f >= 0.1 - tol && x0_f <= 0.7 + tol &&
			      x1_f >= 0.3 - tol && x1_f <= 0.9 + tol && dv >= 0.1 - tol && dv <= 0.95 + tol && dn_ratio >= 0.1 - tol && dn_ratio <= 0.7 + tol &&
			      e0 > 0.0 && f0 <= 1.0)) {
				m4_ok = false;
			}
			Real const sum_err = std::abs((a4(i, j, k, s0) + a4(i, j, k, s1)) - r) / r;
			if (!(sum_err < 1.0e-13)) {
				m4_ok = false;
			}
		});
		if (!m4_ok) {
			std::cout << "StateConservativeInterp [Case1-m4]: specific ratio or radiation bounds FAILED\n";
			status += 1;
		}

		// Partial ghost fill: filling a single fine cell must match the full-box result bit-for-bit.
		amrex::Box const single_cell(fvalid.smallEnd(), fvalid.smallEnd());
		amrex::MultiFab const fpartial = run_interp(interp_m4, cmf, single_cell);
		amrex::FArrayBox part_h(fpartial[0].box(), nc, amrex::The_Pinned_Arena());
		part_h.copy<amrex::RunOn::Device>(fpartial[0]);
		amrex::Gpu::streamSynchronize();
		auto const ap = part_h.const_array();
		bool partial_ok = true;
		auto const lo = fvalid.smallEnd();
		for (int n = 0; n < nc; ++n) {
			if (ap(lo, n) != a4(lo, n)) {
				partial_ok = false;
			}
		}
		if (!partial_ok) {
			std::cout << "StateConservativeInterp [Case1-partial]: partial fill disagreed with full fill\n";
			status += 1;
		}
	}

	// -------------------------------------------------------------------------
	// Case 2: Mechanism 1 (floating-point cancellation on >18-decade Pop III trace
	// scalar and shielded FUV E_r, plus dust zero-density consistency) in 2D/3D.
	// -------------------------------------------------------------------------
#if AMREX_SPACEDIM >= 2
	{
		bool raw_reproduced_neg_or_zero = false;
		bool m1_all_ok = true;
		bool m4_all_ok = true;

		// Sweep a small family of steep stencils so floating-point rounding hits both 0.0 and <0.0.
		for (int trial = 1; trial <= 12; ++trial) {
			Real const uc = Real(2.47e-23) * (Real(1.0) + Real(0.013) * static_cast<Real>(trial));
			Real const umin = Real(1.4e-41);
			Real const uhi = uc * (Real(100.0) + static_cast<Real>(trial));

			amrex::MultiFab cmf(cba, dm, nc, 1);
			auto const ca = cmf.arrays();
			amrex::ParallelFor(cmf, cmf.nGrowVect(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
				for (int n = 0; n < nc; ++n) {
					ca[b](i, j, k, n) = 0.0;
				}
				Real e = uc;
				bool const is_lo_side = (i == 0) || (j == 0)
#if AMREX_SPACEDIM == 3
							|| (k == 0)
#endif
				    ;
				bool const is_hi_axis = (i == 2 && j == 1
#if AMREX_SPACEDIM == 3
							 && k == 1
#endif
							 ) ||
							(j == 2 && i == 1
#if AMREX_SPACEDIM == 3
							 && k == 1
#endif
							 )
#if AMREX_SPACEDIM == 3
							|| (k == 2 && i == 1 && j == 1)
#endif
				    ;
				if (is_lo_side) {
					e = umin;
				} else if (is_hi_axis) {
					e = uhi;
				}

				Real const rho = Real(1.0e-18);
				ca[b](i, j, k, dens) = rho;
				ca[b](i, j, k, px) = Real(0.25) * rho;
				ca[b](i, j, k, etot) = Real(1.0) * rho;
				ca[b](i, j, k, eint) = Real(0.5) * rho;
				// Pop III-like trace species (s1 << rho) + dominant species (s0 = rho - s1).
				ca[b](i, j, k, s1) = e;
				ca[b](i, j, k, s0) = rho - e;

				// Dust with steep density drop down to exact zero on low side.
				Real const drho = is_lo_side ? Real(0.0) : e;
				ca[b](i, j, k, dust_rho) = drho;
				ca[b](i, j, k, dust_px) = Real(0.5) * drho;
				ca[b](i, j, k, dust_n) = Real(2.0) * drho;

				// Smooth IR group 0 + steep shielded FUV group 1.
				ca[b](i, j, k, rad0) = Real(1.0);
				ca[b](i, j, k, rad0 + 1) = Real(0.2);
				ca[b](i, j, k, rad1) = e;
				ca[b](i, j, k, rad1 + 1) = Real(0.5) * e;
			});

			amrex::MultiFab const fraw = run_interp(amrex::mf_linear_slope_minmax_interp, cmf, fdom);
			amrex::FArrayBox raw_h(fraw[0].box(), nc, amrex::The_Pinned_Arena());
			raw_h.copy<amrex::RunOn::Device>(fraw[0]);
			amrex::Gpu::streamSynchronize();
			auto const ra = raw_h.const_array();
			amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
				if (ra(i, j, k, rad1) <= Real(0.0) || ra(i, j, k, s1) <= Real(0.0)) {
					raw_reproduced_neg_or_zero = true;
				}
			});

			auto verify_steep = [&](amrex::MFInterpolater &interp, char const *label) -> bool {
				amrex::MultiFab const fmf = run_interp(interp, cmf, fdom);
				if (!check_conservation(cmf, fmf, label)) {
					return false;
				}
				amrex::FArrayBox fh(fmf[0].box(), nc, amrex::The_Pinned_Arena());
				fh.copy<amrex::RunOn::Device>(fmf[0]);
				amrex::Gpu::streamSynchronize();
				auto const fa = fh.const_array();
				bool ok = true;
				amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
					Real const r = fa(i, j, k, dens);
					Real const ms0 = fa(i, j, k, s0);
					Real const ms1 = fa(i, j, k, s1);
					Real const dr = fa(i, j, k, dust_rho);
					Real const dpx = fa(i, j, k, dust_px);
					Real const dn = fa(i, j, k, dust_n);
					Real const efuv = fa(i, j, k, rad1);
					Real const ffuv = std::abs(fa(i, j, k, rad1 + 1)) / efuv;
					if (!(r > 0.0 && ms0 > 0.0 && ms1 > 0.0 && std::abs((ms0 + ms1) - r) <= Real(1.0e-13) * r)) {
						ok = false;
					}
					if (!(dr >= 0.0 && dn >= 0.0 && ((dr == 0.0) == (dn == 0.0)) && (dr > 0.0 || dpx == 0.0))) {
						ok = false;
					}
					if (!(efuv > 0.0 && std::isfinite(ffuv) && ffuv <= 1.0)) {
						ok = false;
					}
				});
				return ok;
			};

			if (!verify_steep(interp_m1, "Case2-m1")) {
				m1_all_ok = false;
			}
			if (!verify_steep(interp_m4, "Case2-m4")) {
				m4_all_ok = false;
			}
		}

		if (!raw_reproduced_neg_or_zero) {
			std::cout << "StateConservativeInterp [Case2]: raw minmax did not reproduce <=0 cancellation\n";
			status += 1;
		}
		if (!m1_all_ok || !m4_all_ok) {
			std::cout << std::format("StateConservativeInterp [Case2]: steep positivity/realizability FAILED (m1={}, m4={})\n", m1_all_ok,
						 m4_all_ok);
			status += 1;
		}
	}
#endif

	// -------------------------------------------------------------------------
	// Case 3: Non-full-state fallback (1-component MultiFab must match AMReX minmax)
	// -------------------------------------------------------------------------
	{
		amrex::MultiFab cmf1(cba, dm, 1, 1);
		auto const ca = cmf1.arrays();
		amrex::ParallelFor(cmf1, cmf1.nGrowVect(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
			ca[b](i, j, k, 0) = 1.0 + 0.5 * static_cast<Real>(i) + 0.25 * static_cast<Real>(j) + 0.125 * static_cast<Real>(k);
		});
		amrex::Vector<amrex::BCRec> bcs1(1, bcs[0]);
		amrex::MultiFab fref(fba, dm, 1, 0);
		amrex::MultiFab ftest(fba, dm, 1, 0);
		amrex::mf_linear_slope_minmax_interp.interp(cmf1, 0, fref, 0, 1, amrex::IntVect(0), cgeom, fgeom, fdom, ratio, bcs1, 0);
		interp_m4.interp(cmf1, 0, ftest, 0, 1, amrex::IntVect(0), cgeom, fgeom, fdom, ratio, bcs1, 0);

		amrex::FArrayBox ref_h(fref[0].box(), 1, amrex::The_Pinned_Arena());
		amrex::FArrayBox test_h(ftest[0].box(), 1, amrex::The_Pinned_Arena());
		ref_h.copy<amrex::RunOn::Device>(fref[0]);
		test_h.copy<amrex::RunOn::Device>(ftest[0]);
		amrex::Gpu::streamSynchronize();
		auto const r_arr = ref_h.const_array();
		auto const t_arr = test_h.const_array();
		bool fallback_ok = true;
		amrex::LoopOnCpu(fvalid, [&](int i, int j, int k) {
			if (r_arr(i, j, k, 0) != t_arr(i, j, k, 0)) {
				fallback_ok = false;
			}
		});
		if (!fallback_ok) {
			std::cout << "StateConservativeInterp [Case3]: non-full-state fallback disagreed with AMReX minmax\n";
			status += 1;
		}
	}

	std::cout << (status == 0 ? "StateConservativeInterp: all tests passed.\n" : "StateConservativeInterp: FAILED.\n");
	return status;
}

} // namespace

auto problem_main() -> int
{
	const int ode_status = TestODEIntegration();
	const int root_status = TestRootFinding();
	const int eos_status = TestEOSIdeal();
	const int rosenbrock_status = TestRosenbrock();
	const int interp_status = TestStateConservativeInterp();
	if (ode_status != 0) {
		std::cout << "MathUnitTests: ODE integration test FAILED.\n";
	}
	if (root_status != 0) {
		std::cout << "MathUnitTests: root finding test FAILED.\n";
	}
	if (eos_status != 0) {
		std::cout << "MathUnitTests: EOS test FAILED.\n";
	}
	if (rosenbrock_status != 0) {
		std::cout << "MathUnitTests: Rosenbrock test FAILED.\n";
	}
	if (interp_status != 0) {
		std::cout << "MathUnitTests: StateConservativeInterp test FAILED.\n";
	}
	return ((ode_status != 0) || (root_status != 0) || (eos_status != 0) || (rosenbrock_status != 0) || (interp_status != 0)) ? 1 : 0;
}
