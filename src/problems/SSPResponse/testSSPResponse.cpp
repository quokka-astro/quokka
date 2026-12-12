// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testSSPResponse.cpp
/// \brief Tests of the SSP response tables (particles/ssp_response_table.hpp) without a simulation. Every table is a
///        validation input written in this file.
///
/// Modes (problem.mode):
///  - "synthetic": tables against independent oracles (literal node values and slopes, evaluated by this file's own
///    bracketing and long double arithmetic, sharing no code with the table's view), the bisection against a reference
///    linear scan, increments, validation errors, and the device view of a DeviceTable evaluated inside an AMReX kernel
///    and copied back to the host.
///  - "reject": a DeviceTable built from an invalid table (problem.reject = nonmonotone or nonfinite) must end the run
///    before the constructor returns, on every rank (problem.reject_rank = -1) or when only one rank rejects.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "AMReX.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuLaunch.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"

#include "particles/ssp_response_table.hpp"
#include "util/time_units.hpp"

namespace ssp_response_test
{
namespace ssp = quokka::ssp_response;

/// Evaluates a (device) view inside an AMReX kernel at the query points (a0[k], a1[k], Z[k]) and copies the results
/// back to the host. Per point: mass(a0, Z), massIncrement(a0, a1, Z), then iso(i, a0, Z) and isoIncrement(i, a0, a1, Z)
/// for each isotope. The view's pointers are only dereferenced in the kernel.
auto evaluateOnDevice(ssp::View const v, std::vector<double> const &a0, std::vector<double> const &a1, std::vector<double> const &Z) -> std::vector<double>
{
	const int n = static_cast<int>(a0.size());
	const int stride = 2 + (2 * v.nIso);
	amrex::Gpu::DeviceVector<double> d_a0(a0.size());
	amrex::Gpu::DeviceVector<double> d_a1(a1.size());
	amrex::Gpu::DeviceVector<double> d_z(Z.size());
	amrex::Gpu::DeviceVector<double> d_out(static_cast<std::size_t>(n) * stride);
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, a0.begin(), a0.end(), d_a0.begin());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, a1.begin(), a1.end(), d_a1.begin());
	amrex::Gpu::copy(amrex::Gpu::hostToDevice, Z.begin(), Z.end(), d_z.begin());
	const double *p_a0 = d_a0.dataPtr();
	const double *p_a1 = d_a1.dataPtr();
	const double *p_z = d_z.dataPtr();
	double *p_out = d_out.dataPtr();
	amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int k) noexcept {
		double *o = p_out + (static_cast<std::ptrdiff_t>(k) * stride); // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		o[0] = v.mass(p_a0[k], p_z[k]);
		o[1] = v.massIncrement(p_a0[k], p_a1[k], p_z[k]);
		for (int i = 0; i < v.nIso; ++i) {
			o[2 + (2 * i)] = v.iso(i, p_a0[k], p_z[k]);
			o[3 + (2 * i)] = v.isoIncrement(i, p_a0[k], p_a1[k], p_z[k]);
		}
	});
	amrex::Gpu::streamSynchronize();
	std::vector<double> out(d_out.size());
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_out.begin(), d_out.end(), out.begin());
	return out;
}

/// The same quantities from a host view, on the host.
auto evaluateOnHost(ssp::View const &v, std::vector<double> const &a0, std::vector<double> const &a1, std::vector<double> const &Z) -> std::vector<double>
{
	std::vector<double> out;
	for (std::size_t k = 0; k < a0.size(); ++k) {
		out.push_back(v.mass(a0[k], Z[k]));
		out.push_back(v.massIncrement(a0[k], a1[k], Z[k]));
		for (int i = 0; i < v.nIso; ++i) {
			out.push_back(v.iso(i, a0[k], Z[k]));
			out.push_back(v.isoIncrement(i, a0[k], a1[k], Z[k]));
		}
	}
	return out;
}
} // namespace ssp_response_test

namespace
{
namespace ssp = quokka::ssp_response;
using ssp_response_test::evaluateOnDevice;
using ssp_response_test::evaluateOnHost;
constexpr const char *test_tag = "SSPResponse test";

int failure_count = 0; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
void check(bool condition, std::string const &what)
{
	if (!condition) {
		++failure_count;
	}
	if (!condition && !amrex::ParallelDescriptor::IOProcessor()) {
		amrex::AllPrint() << "[" << test_tag << "] FAIL: (rank " << amrex::ParallelDescriptor::MyProc() << ") " << what << "\n";
		return;
	}
	amrex::Print() << "[" << test_tag << "] " << (condition ? "pass: " : "FAIL: ") << what << "\n";
}

auto relErr(double got, long double ref) -> double
{
	return (ref == 0.0L) ? std::abs(got) : static_cast<double>(std::abs((static_cast<long double>(got) - ref) / ref));
}

// The age unit of the oracles, typed here independently of util/time_units.hpp and checked against it.
constexpr double gyr_s = 3.15576e16; // s (Julian Gyr)

//-------------------- Two-Z table with a per-segment oracle --------------------
// Components: 0 mass, 1 C12, 2 N14, 3 O16. Values at the age nodes 1, 2, 4, 8 Gyr and slopes per Gyr per segment.
struct OracleCurve {
	std::array<long double, 4> value;
	std::array<long double, 3> slope_per_Gyr;
};
// [component][Z node]
const std::array<std::array<OracleCurve, 2>, 4> oracle_curves = {{
    {{{.value = {0.25L, 0.30L, 0.33L, 0.34L}, .slope_per_Gyr = {0.05L, 0.015L, 0.0025L}},
      {.value = {0.27L, 0.32L, 0.36L, 0.38L}, .slope_per_Gyr = {0.05L, 0.02L, 0.005L}}}},
    {{{.value = {0.001L, 0.002L, 0.003L, 0.0032L}, .slope_per_Gyr = {0.001L, 0.0005L, 0.00005L}},
      {.value = {0.0012L, 0.0024L, 0.0036L, 0.004L}, .slope_per_Gyr = {0.0012L, 0.0006L, 0.0001L}}}},
    {{{.value = {0.0L, 0.0L, 0.0L, 0.0L}, .slope_per_Gyr = {0.0L, 0.0L, 0.0L}}, {.value = {0.0L, 0.0L, 0.0L, 0.0L}, .slope_per_Gyr = {0.0L, 0.0L, 0.0L}}}},
    {{{.value = {0.002L, 0.0025L, 0.004L, 0.0045L}, .slope_per_Gyr = {0.0005L, 0.00075L, 0.000125L}},
      {.value = {0.0022L, 0.003L, 0.0048L, 0.0055L}, .slope_per_Gyr = {0.0008L, 0.0009L, 0.000175L}}}},
}};
constexpr std::array<long double, 4> oracle_nodes_Gyr = {1.0L, 2.0L, 4.0L, 8.0L};

auto oracle(int comp, double age_s, double Z) -> long double
{
	const long double a = static_cast<long double>(age_s) / static_cast<long double>(gyr_s);
	int seg = 2;
	if (a < 2.0L) {
		seg = 0;
	} else if (a < 4.0L) {
		seg = 1;
	}
	const long double wz = (static_cast<long double>(Z) - 0.01L) / 0.01L;
	long double out = 0.0L;
	for (int iz = 0; iz < 2; ++iz) {
		const auto &c = oracle_curves[comp][iz];
		const long double f = c.value[seg] + (c.slope_per_Gyr[seg] * (a - oracle_nodes_Gyr[seg]));
		out += ((iz == 0) ? (1.0L - wz) : wz) * f;
	}
	return out;
}

// Stable oracle increment over (a0, a1]: integral of the hard-coded per-segment slopes, evaluated in seconds.
// Interval pieces hi - lo are differences of doubles within a factor 2 (exact by Sterbenz' lemma); each slope is a
// literal value divided by the Gyr constant. Where long double is IEEE double (as on arm64 macOS), the oracle relies on
// this exact-difference formulation rather than on extended precision.
auto oracleIncrement(int comp, double a0_s, double a1_s, double Z) -> long double
{
	const long double wz = (static_cast<long double>(Z) - 0.01L) / 0.01L;
	long double out = 0.0L;
	for (int iz = 0; iz < 2; ++iz) {
		long double sum = 0.0L;
		for (int seg = 0; seg < 3; ++seg) {
			const double node_lo = static_cast<double>(oracle_nodes_Gyr[seg]) * gyr_s;
			const double node_hi = static_cast<double>(oracle_nodes_Gyr[seg + 1]) * gyr_s;
			const double lo = std::max(a0_s, node_lo);
			const double hi = std::min(a1_s, node_hi);
			if (hi > lo) {
				sum += (oracle_curves[comp][iz].slope_per_Gyr[seg] / static_cast<long double>(gyr_s)) * static_cast<long double>(hi - lo);
			}
		}
		out += ((iz == 0) ? (1.0L - wz) : wz) * sum;
	}
	return out;
}
auto syntheticTable() -> ssp::Table
{
	ssp::Table t;
	t.model_id = "test: two-Z piecewise-linear table";
	t.covers = "unit test";
	t.ages = {1.0 * gyr_s, 2.0 * gyr_s, 4.0 * gyr_s, 8.0 * gyr_s};
	t.metallicities = {0.01, 0.02};
	t.isotopes = {"C12", "N14", "O16"};
	t.F_mass = {0.25, 0.30, 0.33, 0.34, 0.27, 0.32, 0.36, 0.38};
	t.F_iso = {0.001, 0.002, 0.003, 0.0032, 0.0012, 0.0024, 0.0036, 0.004,	0,	0,     0,      0,
		   0,	  0,	 0,	0,	0.002,	0.0025, 0.004,	0.0045, 0.0022, 0.003, 0.0048, 0.0055};
	return t;
}

void runTwoZTableChecks()
{
	check(gyr_s == quokka::Gyr_in_s, "unit convention: the oracles' Gyr (3.15576e16 s, Julian) equals quokka::Gyr_in_s");
	const ssp::Table t = syntheticTable();
	check(ssp::validate(t).empty(), "synthetic table is valid");
	const ssp::DeviceTable dt(t);
	const ssp::View v = dt.hostView();

	// Node exactness and interior values against the oracle.
	bool nodes_exact = true;
	for (int iA = 0; iA < 4; ++iA) {
		nodes_exact = nodes_exact && v.mass(t.ages[iA], 0.01) == t.F_mass[iA] && v.mass(t.ages[iA], 0.02) == t.F_mass[4 + iA];
	}
	check(nodes_exact, "response is exact at the age/metallicity nodes");
	double max_rel = 0.0;
	for (double const a_Gyr : {1.0, 1.37, 2.0, 3.999999, 4.0, 4.0000001, 5.5, 7.9, 8.0}) {
		for (double const Z : {0.01, 0.0125, 0.015, 0.02}) {
			for (int c = 0; c < 4; ++c) {
				const double got = (c == 0) ? v.mass(a_Gyr * gyr_s, Z) : v.iso(c - 1, a_Gyr * gyr_s, Z);
				max_rel = std::max(max_rel, relErr(got, oracle(c, a_Gyr * gyr_s, Z)));
			}
		}
	}
	check(max_rel < 1.0e-14, std::format("interior values match the independent oracle (max rel err {:.3e})", max_rel));
	check(v.iso(1, 5.0 * gyr_s, 0.015) == 0.0 && v.iso(1, 1.0 * gyr_s, 0.01) == 0.0, "zero-yield isotope returns exactly zero");

	// Domain: no extrapolation in age or metallicity; one-node Z tables require exact Z.
	check(!v.inDomain(0.999 * gyr_s, 0.015) && !v.inDomain(8.001 * gyr_s, 0.015) && !v.inDomain(5.0 * gyr_s, 0.0099) && !v.inDomain(5.0 * gyr_s, 0.021) &&
		  v.inDomain(8.0 * gyr_s, 0.02) && v.inDomain(1.0 * gyr_s, 0.01),
	      "age/metallicity domain is closed and not extrapolated");
	{
		ssp::Table t1 = t;
		t1.metallicities = {0.015};
		t1.F_mass.resize(4);
		t1.F_iso = {0.001, 0.002, 0.003, 0.0032, 0, 0, 0, 0, 0.002, 0.0025, 0.004, 0.0045};
		const ssp::DeviceTable d1(t1);
		check(d1.hostView().inDomain(5.0 * gyr_s, 0.015) && !d1.hostView().inDomain(5.0 * gyr_s, 0.0150001), "single-Z table requires the exact Z");
	}

	// Monotone values over a fine partition crossing two nodes; telescoping; zero-width interval.
	{
		const double Z = 0.015;
		const double a0 = 1.5 * gyr_s;
		const double a1 = 6.5 * gyr_s;
		const int n = 10007;
		double sum = 0.0;
		bool monotone = true;
		double prev = v.mass(a0, Z);
		for (int k = 1; k <= n; ++k) {
			const double a = (k == n) ? a1 : a0 + ((a1 - a0) * k / n);
			const double f = v.mass(a, Z);
			monotone = monotone && (f >= prev);
			sum += f - prev;
			prev = f;
		}
		check(monotone, "floating-point response is monotone over 10007 sub-intervals crossing two nodes");
		check(std::abs(sum - (v.mass(a1, Z) - v.mass(a0, Z))) < 1.0e-15, "partitioned increments telescope to the single-interval increment");
		check(v.mass(a0, Z) - v.mass(a0, Z) == 0.0, "zero-width interval returns zero");
	}

	// Stable increments (used by a return operator): relative accuracy ~eps even for short intervals, non-negative, additive.
	{
		const double eps = std::numeric_limits<double>::epsilon();
		double worst = 0.0;
		bool nonneg = true;
		const std::array<std::pair<double, double>, 6> intervals = {{{1.0 * gyr_s, 1.0 * gyr_s + 1.0e12},
									     {4.0 * gyr_s - 1.0e12, 4.0 * gyr_s + 3.0e12},
									     {1.5 * gyr_s, 6.5 * gyr_s},
									     {2.0 * gyr_s, 4.0 * gyr_s},
									     {7.9 * gyr_s, 8.0 * gyr_s},
									     {3.0 * gyr_s, 3.0 * gyr_s + 1.0e9}}};
		for (auto const &[lo, hi] : intervals) {
			for (double const Zq : {0.01, 0.015, 0.02}) {
				for (int c = 0; c < 4; ++c) {
					const double got = (c == 0) ? v.massIncrement(lo, hi, Zq) : v.isoIncrement(c - 1, lo, hi, Zq);
					const long double ref = oracleIncrement(c, lo, hi, Zq);
					nonneg = nonneg && got >= 0.0;
					if (ref != 0.0L) {
						worst = std::max(worst, relErr(got, ref));
					} else {
						nonneg = nonneg && got == 0.0;
					}
				}
			}
		}
		check(worst < 32.0 * eps && nonneg,
		      std::format("stable increments match the oracle increments to {:.3e} relative (bound 32 eps) and are non-negative", worst));
		// The cancellation form F(a1) - F(a0) is much less accurate for a short interval (shown for reference).
		const double lo = 4.0 * gyr_s - 1.0e12;
		const double hi = lo + 1.0e12;
		const long double ref = oracleIncrement(0, lo, hi, 0.015);
		const double err_cancel = relErr(v.mass(hi, 0.015) - v.mass(lo, 0.015), ref);
		const double err_stable = relErr(v.massIncrement(lo, hi, 0.015), ref);
		check(err_stable <= err_cancel || err_stable < 32.0 * eps,
		      std::format("short interval: stable increment rel. error {:.3e}, cancellation form {:.3e}", err_stable, err_cancel));
		// Additivity over a partition crossing two nodes.
		double sum = 0.0;
		const int n = 10007;
		const double a0 = 1.5 * gyr_s;
		const double a1 = 6.5 * gyr_s;
		for (int k = 0; k < n; ++k) {
			const double x0 = a0 + ((a1 - a0) * k / n);
			const double x1 = (k + 1 == n) ? a1 : a0 + ((a1 - a0) * (k + 1) / n);
			sum += v.massIncrement(x0, x1, 0.015);
		}
		const double whole = v.massIncrement(a0, a1, 0.015);
		check(std::abs(sum - whole) <= n * 8.0 * eps * whole,
		      std::format("partitioned stable increments add up to the single increment (rel diff {:.3e}, bound n 8 eps = {:.3e})",
				  std::abs(sum - whole) / whole, n * 8.0 * eps));
		check(v.massIncrement(a0, a0, 0.015) == 0.0, "zero-width stable increment is exactly zero");
	}

	// Validation errors name the violated property.
	const auto expect_error = [](const ssp::Table &bad, std::string const &needle, std::string const &label) {
		const std::string err = ssp::validate(bad);
		check(err.find(needle) != std::string::npos, std::format("validation rejects {}: \"{}\"", label, err));
	};
	{
		ssp::Table b = t;
		b.F_mass[2] = 0.29;
		expect_error(b, "F_mass decreases", "a non-monotone F_mass");
	}
	{
		ssp::Table b = t;
		b.F_iso[16 + 1] = 0.06; // O16 at Z node 0, age node 1
		expect_error(b, "isotope returns exceed the total returned mass between", "isotope returns above the mass return");
	}
	{
		ssp::Table b = t;
		b.F_iso[1] = 0.0005; // C12 decreases
		expect_error(b, "F_C12 decreases", "a decreasing isotope response");
	}
	{
		ssp::Table b = t;
		b.F_mass[7] = 1.2;
		expect_error(b, "outside [0, 1]", "F_mass above one");
	}
	{
		ssp::Table b = t;
		b.ages[2] = b.ages[1];
		expect_error(b, "strictly increasing", "non-increasing age nodes");
	}
	{
		ssp::Table b = t;
		b.F_mass.pop_back();
		expect_error(b, "expected nZ * nA", "a wrongly sized table");
	}
	// Non-finite and out-of-range values are reported, not trapped (this runs with the FP traps on in the trap cases).
	{
		constexpr double nan = std::numeric_limits<double>::quiet_NaN();
		constexpr double inf = std::numeric_limits<double>::infinity();
		ssp::Table b = t;
		b.ages[1] = nan;
		expect_error(b, "age nodes must be finite", "a NaN age node");
		b = t;
		b.ages[3] = inf;
		expect_error(b, "age nodes must be finite", "an infinite age node");
		b = t;
		b.metallicities[1] = 1.0;
		expect_error(b, "metallicity nodes must lie in [0, 1)", "Z = 1");
		b = t;
		b.metallicities[0] = -0.01;
		expect_error(b, "metallicity nodes must lie in [0, 1)", "a negative Z");
		b = t;
		b.metallicities[1] = nan;
		expect_error(b, "metallicity nodes must lie in [0, 1)", "a NaN Z node");
		b = t;
		b.F_mass[5] = inf;
		expect_error(b, "is outside [0, 1]", "an infinite F_mass");
		b = t;
		b.F_mass[0] = nan;
		expect_error(b, "is outside [0, 1]", "a NaN F_mass");
		b = t;
		b.F_iso[3] = nan;
		expect_error(b, "is negative or not finite", "a NaN isotope value");
		b = t;
		b.F_iso[9] = -1.0e-300;
		expect_error(b, "is negative or not finite", "a negative isotope value");
		b = t;
		b.isotopes[2] = "C12";
		expect_error(b, "is listed twice", "an isotope listed twice");
		b = t;
		b.F_iso[16] = 0.3; // O16 at Z node 0, age node 0: with C12 the sum exceeds F_mass = 0.25
		expect_error(b, "sum of isotope F exceeds F_mass", "isotope values above F_mass at a node");
		// Finite but huge isotope values: reported by the budget check, not an overflow of the sum (an overflow traps
		// in the trap cases). Two constant curves of 1e308 with the valid F_mass of the table.
		b = t;
		std::fill(b.F_iso.begin(), b.F_iso.begin() + 16, 1.0e308);
		expect_error(b, "sum of isotope F exceeds F_mass at Z node 0, age node 0", "two isotope curves of 1e308 (finite, sum would overflow)");
		b = t;
		std::fill(b.F_iso.begin(), b.F_iso.end(), std::numeric_limits<double>::max());
		expect_error(b, "sum of isotope F exceeds F_mass at Z node 0, age node 0", "three isotope curves at the largest finite double");
		// The first violation in isotope order is still the one reported: a huge C12 before a negative N14 value.
		b = t;
		b.F_iso[0] = 1.0e308;
		b.F_iso[8] = -1.0;
		expect_error(b, "F_N14(Z node 0, age node 0) = -1 is negative or not finite", "a huge value followed by a negative one (first violation)");
		b = t;
		b.ages.resize(1);
		expect_error(b, "at least two age nodes", "one age node");
		b = t;
		b.metallicities.clear();
		expect_error(b, "at least one metallicity node", "no metallicity node");
		b = t;
		b.F_iso.pop_back();
		expect_error(b, "isotope tables have", "a wrongly sized isotope table");
	}
	{
		ssp::Table b = t;
		b.F_iso[5] = 0.0024000001;
		check(ssp::hash(b) != ssp::hash(t) && ssp::hash(t) == ssp::hash(syntheticTable()), "model hash identifies the exact table values");
		ssp::Table p = t;
		p.provenance = "x";
		check(ssp::hash(p) != ssp::hash(t), "a non-empty provenance is part of the model hash");
	}
}

//-------------------- Irregular four-Z table: bisection on both axes --------------------
// Irregular age nodes [Gyr] and metallicity nodes; F_mass rows per Z node (not linear in Z, so a wrong Z bracket gives a
// wrong value) and an O16 row of 0.05 F_mass, written out.
constexpr std::array<double, 5> irregular_ages_Gyr{0.1, 0.35, 1.0, 3.2, 10.0};
constexpr std::array<double, 4> irregular_Z{0.0004, 0.004, 0.008, 0.03};
constexpr std::array<std::array<double, 5>, 4> irregular_mass{
    {{0.05, 0.12, 0.21, 0.27, 0.30}, {0.06, 0.15, 0.24, 0.31, 0.33}, {0.04, 0.10, 0.22, 0.26, 0.35}, {0.08, 0.11, 0.20, 0.33, 0.36}}};
constexpr std::array<std::array<double, 5>, 4> irregular_o16{{{0.0025, 0.006, 0.0105, 0.0135, 0.015},
							      {0.003, 0.0075, 0.012, 0.0155, 0.0165},
							      {0.002, 0.005, 0.011, 0.013, 0.0175},
							      {0.004, 0.0055, 0.01, 0.0165, 0.018}}};

auto irregularTable() -> ssp::Table
{
	ssp::Table t;
	t.model_id = "test: irregular four-Z table";
	t.covers = "unit test";
	for (double const a : irregular_ages_Gyr) {
		t.ages.push_back(a * gyr_s);
	}
	t.metallicities.assign(irregular_Z.begin(), irregular_Z.end());
	t.isotopes = {"O16"};
	for (auto const &row : irregular_mass) {
		t.F_mass.insert(t.F_mass.end(), row.begin(), row.end());
	}
	for (auto const &row : irregular_o16) {
		t.F_iso.insert(t.F_iso.end(), row.begin(), row.end());
	}
	return t;
}

// Oracle of the irregular table: brackets found by a forward scan written here, arithmetic in long double.
auto irregularOracle(std::array<std::array<double, 5>, 4> const &rows, double age_s, double Z) -> long double
{
	const long double a = static_cast<long double>(age_s) / static_cast<long double>(gyr_s);
	int s = 0;
	while (s < 3 && static_cast<long double>(irregular_ages_Gyr[s + 1]) <= a) {
		++s;
	}
	int z = 0;
	while (z < 2 && irregular_Z[z + 1] <= Z) {
		++z;
	}
	const auto at_age = [&](int iz) {
		const long double x0 = irregular_ages_Gyr[s];
		const long double x1 = irregular_ages_Gyr[s + 1];
		const long double f0 = rows[iz][s];
		const long double f1 = rows[iz][s + 1];
		return f0 + ((f1 - f0) * (a - x0) / (x1 - x0));
	};
	const long double wz = (static_cast<long double>(Z) - irregular_Z[z]) / (static_cast<long double>(irregular_Z[z + 1]) - irregular_Z[z]);
	return ((1.0L - wz) * at_age(z)) + (wz * at_age(z + 1));
}

// Oracle increment of the irregular table over (a0, a1]: per-segment slopes of the literal rows, in seconds.
auto irregularOracleIncrement(std::array<std::array<double, 5>, 4> const &rows, double a0_s, double a1_s, double Z) -> long double
{
	int z = 0;
	while (z < 2 && irregular_Z[z + 1] <= Z) {
		++z;
	}
	const long double wz = (static_cast<long double>(Z) - irregular_Z[z]) / (static_cast<long double>(irregular_Z[z + 1]) - irregular_Z[z]);
	long double out = 0.0L;
	for (int iz = z; iz <= z + 1; ++iz) {
		long double sum = 0.0L;
		for (int s = 0; s < 4; ++s) {
			const double node_lo = irregular_ages_Gyr[s] * gyr_s;
			const double node_hi = irregular_ages_Gyr[s + 1] * gyr_s;
			const double lo = std::max(a0_s, node_lo);
			const double hi = std::min(a1_s, node_hi);
			if (hi > lo) {
				const long double slope = (static_cast<long double>(rows[iz][s + 1]) - rows[iz][s]) /
							  (static_cast<long double>(node_hi) - static_cast<long double>(node_lo));
				sum += slope * static_cast<long double>(hi - lo);
			}
		}
		out += ((iz == z) ? (1.0L - wz) : wz) * sum;
	}
	return out;
}

// Reference for the bracketing rule: the forward scan used before the bisection (largest s <= n - 2 with x[s] <= v).
auto referenceSegment(std::vector<double> const &x, double v) -> int
{
	int s = 0;
	while (s < static_cast<int>(x.size()) - 2 && x[s + 1] <= v) {
		++s;
	}
	return s;
}

void runIrregularTableChecks()
{
	const ssp::Table t = irregularTable();
	check(ssp::validate(t).empty(), "irregular four-Z table is valid");
	const ssp::DeviceTable dt(t);
	const ssp::View v = dt.hostView();

	// Bisection equals the reference scan for every node, its neighbours, midpoints and values outside the domain.
	{
		const bool nan_allowed = !amrex::any(amrex::getFPExcept() & amrex::FPExcept::invalid);
		int cases = 0;
		int wrong = 0;
		for (std::vector<double> const &x : {t.ages, t.metallicities}) {
			std::vector<double> q{-std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), -1.0, 0.0};
			q.insert(q.end(), {std::nextafter(x.front(), -1.0), std::nextafter(x.back(), 2.0 * x.back()), 2.0 * x.back()});
			for (std::size_t k = 0; k < x.size(); ++k) {
				q.push_back(x[k]);
				q.push_back(std::nextafter(x[k], -1.0));
				q.push_back(std::nextafter(x[k], 2.0 * x.back()));
				if (k + 1 < x.size()) {
					q.push_back(0.5 * (x[k] + x[k + 1]));
				}
			}
			if (nan_allowed) { // an ordered comparison with NaN raises FE_INVALID, which traps in the trap cases
				q.push_back(std::numeric_limits<double>::quiet_NaN());
			}
			for (double const value : q) {
				++cases;
				wrong += (ssp::View::nodeSegment(x.data(), static_cast<int>(x.size()), value) == referenceSegment(x, value)) ? 0 : 1;
			}
		}
		check(cases > 0 && wrong == 0,
		      std::format("bisection selects the same segment as the reference forward scan on irregular age and Z nodes ({} queries including "
				  "nodes, neighbours, midpoints and values outside the domain{}; {} differ)",
				  cases, nan_allowed ? ", NaN" : "", wrong));
	}

	// Values: exact at every node (ties select the segment starting there), interior points against the oracle.
	bool nodes_exact = true;
	for (int iZ = 0; iZ < 4; ++iZ) {
		for (int iA = 0; iA < 5; ++iA) {
			nodes_exact = nodes_exact && v.mass(t.ages[iA], t.metallicities[iZ]) == irregular_mass[iZ][iA] &&
				      v.iso(0, t.ages[iA], t.metallicities[iZ]) == irregular_o16[iZ][iA];
		}
	}
	check(nodes_exact, "irregular table: exact at all 20 age/metallicity nodes, first and last included");
	double worst = 0.0;
	for (double const a_Gyr : {0.1, 0.2, 0.35, 0.36, 0.999, 1.0, 2.0, 3.2, 3.21, 7.5, 9.99, 10.0}) {
		for (double const Z : {0.0004, 0.001, 0.004, 0.0041, 0.006, 0.008, 0.0081, 0.02, 0.0299, 0.03}) {
			const double age = a_Gyr * gyr_s;
			worst = std::max(worst, relErr(v.mass(age, Z), irregularOracle(irregular_mass, age, Z)));
			worst = std::max(worst, relErr(v.iso(0, age, Z), irregularOracle(irregular_o16, age, Z)));
		}
	}
	check(worst < 1.0e-13, std::format("irregular table: interior values match the oracle on all Z brackets (max rel err {:.3e} < 1e-13)", worst));

	// Small increments: one second, one ulp, straddling a node, at the domain ends; against the oracle, non-negative.
	{
		const double eps = std::numeric_limits<double>::epsilon();
		double worst_inc = 0.0;
		bool nonneg = true;
		int zero_width_nonzero = 0;
		std::vector<std::pair<double, double>> intervals;
		for (double const a_Gyr : {0.1, 0.2, 0.35, 1.0, 2.0, 3.2, 9.0}) {
			const double a = a_Gyr * gyr_s;
			intervals.emplace_back(a, a + 1.0);
			intervals.emplace_back(a, std::nextafter(a, 2.0 * a));
		}
		for (double const node_Gyr : {0.35, 1.0, 3.2}) {
			const double a = node_Gyr * gyr_s;
			intervals.emplace_back(a - 0.5e6, a + 0.5e6);
		}
		intervals.emplace_back(std::nextafter(10.0 * gyr_s, 0.0), 10.0 * gyr_s);
		intervals.emplace_back(0.1 * gyr_s, 10.0 * gyr_s);
		for (auto const &[lo, hi] : intervals) {
			for (double const Z : {0.0004, 0.002, 0.004, 0.008, 0.015, 0.03}) {
				for (int c = 0; c < 2; ++c) {
					auto const &rows = (c == 0) ? irregular_mass : irregular_o16;
					const double got = (c == 0) ? v.massIncrement(lo, hi, Z) : v.isoIncrement(0, lo, hi, Z);
					const long double ref = irregularOracleIncrement(rows, lo, hi, Z);
					nonneg = nonneg && got >= 0.0;
					if (ref > 0.0L) {
						worst_inc = std::max(worst_inc, relErr(got, ref));
					}
					zero_width_nonzero += ((c == 0) ? v.massIncrement(hi, hi, Z) : v.isoIncrement(0, hi, lo, Z)) == 0.0 ? 0 : 1;
				}
			}
		}
		check(worst_inc < 32.0 * eps && nonneg && zero_width_nonzero == 0,
		      std::format("irregular table: increments over 1 s, one ulp, across nodes and over the whole domain match the oracle to {:.3e} "
				  "(bound 32 eps), are non-negative, and empty or reversed intervals give exactly zero",
				  worst_inc));
	}
}

//-------------------- Device view and ownership --------------------
void runDeviceViewChecks()
{
	static_assert(std::is_trivially_copyable_v<ssp::View>, "a View is captured by value in device kernels");
	std::vector<double> a0;
	std::vector<double> a1;
	std::vector<double> Z;
	for (double const a_Gyr : {0.1, 0.35, 0.5, 1.0, 2.5, 3.2, 9.5}) {
		for (double const z : {0.0004, 0.003, 0.004, 0.0065, 0.03}) {
			a0.push_back(a_Gyr * gyr_s);
			a1.push_back(std::min(a_Gyr * 1.7, 10.0) * gyr_s);
			Z.push_back(z);
		}
	}
	// The table the DeviceTable is built from is destroyed before any evaluation: the DeviceTable owns its copies.
	auto owner = std::make_unique<ssp::DeviceTable>();
	{
		ssp::Table source = irregularTable();
		owner->upload(source);
		source.F_mass.assign(source.F_mass.size(), 0.0);
		source.F_iso.clear();
	}
	const std::vector<double> device = evaluateOnDevice(owner->view(), a0, a1, Z);
	const std::vector<double> host = evaluateOnHost(owner->hostView(), a0, a1, Z);
	double worst_host = 0.0;
	double worst_oracle = 0.0;
	const bool sizes = device.size() == host.size() && host.size() == 4 * a0.size();
	for (std::size_t k = 0; sizes && k < a0.size(); ++k) {
		for (int j = 0; j < 4; ++j) {
			const double d = device[(4 * k) + j];
			const double h = host[(4 * k) + j];
			worst_host = std::max(worst_host, (h == 0.0) ? std::abs(d) : std::abs((d - h) / h));
		}
		worst_oracle = std::max(worst_oracle, relErr(device[4 * k], irregularOracle(irregular_mass, a0[k], Z[k])));
		worst_oracle = std::max(worst_oracle, relErr(device[(4 * k) + 2], irregularOracle(irregular_o16, a0[k], Z[k])));
		const long double inc = irregularOracleIncrement(irregular_mass, a0[k], a1[k], Z[k]);
		if (inc > 0.0L) {
			worst_oracle = std::max(worst_oracle, relErr(device[(4 * k) + 1], inc));
		}
	}
	check(sizes && worst_host <= 4.0 * std::numeric_limits<double>::epsilon() && worst_oracle < 1.0e-13,
	      std::format("device view, evaluated in an AMReX kernel and copied back ({} points; source table destroyed first): agrees with the host "
			  "view to {:.3e} (bound 4 eps) and with the oracle to {:.3e} (< 1e-13). Run on this build's device: {}",
			  a0.size(), worst_host, worst_oracle, amrex::Gpu::inLaunchRegion() ? "GPU" : "the CPU (no GPU in this build)"));

	// A second upload replaces the owned copies; views must be taken again (the old ones are not used after it).
	owner->upload(syntheticTable());
	const std::vector<double> q0{1.5 * gyr_s, 5.0 * gyr_s};
	const std::vector<double> q1{3.0 * gyr_s, 8.0 * gyr_s};
	const std::vector<double> qz{0.0125, 0.02};
	const std::vector<double> after = evaluateOnDevice(owner->view(), q0, q1, qz);
	const int stride = 2 + (2 * 3);
	check(after.size() == 2 * static_cast<std::size_t>(stride) && relErr(after[0], oracle(0, q0[0], qz[0])) < 1.0e-14 &&
		  relErr(after[stride], oracle(0, q0[1], qz[1])) < 1.0e-14 && relErr(after[1], oracleIncrement(0, q0[0], q1[0], qz[0])) < 1.0e-14 &&
		  owner->table().nZ() == 2,
	      "upload() replaces the owned table: a view taken after it evaluates the new table in a kernel");
}

//-------------------- Rejection of an invalid table --------------------
// problem.reject_rank: the rank that builds the invalid table, or -1 for all ranks. The other ranks build the valid
// table and wait in a collective, so the run must end although they did not reject anything themselves.
void runRejection(std::string const &which, int reject_rank)
{
	const int me = amrex::ParallelDescriptor::MyProc();
	ssp::Table bad = syntheticTable();
	if (reject_rank >= 0 && reject_rank != me) {
		const ssp::DeviceTable ok(bad);
		amrex::AllPrint() << std::format("[{}] valid table accepted on rank {}\n", test_tag, me);
		int done = 0;
		amrex::ParallelDescriptor::ReduceIntMax(done); // the rejecting rank never arrives
		amrex::AllPrint() << std::format("[{}] AFTER REJECTION ELSEWHERE on rank {}\n", test_tag, me);
		return;
	}
	if (which == "nonmonotone") {
		bad.F_mass[2] = 0.29;
	} else if (which == "nonfinite") {
		bad.F_mass[5] = std::numeric_limits<double>::quiet_NaN();
	} else {
		ssp::fail(std::format("problem.reject = \"{}\" must be nonmonotone or nonfinite", which));
	}
	amrex::AllPrint() << std::format("[{}] constructing a DeviceTable from an invalid table ({}) on rank {}\n", test_tag, which, me);
	const ssp::DeviceTable dt(bad);
	// Never reached: the constructor ends the run. The tests forbid both lines.
	amrex::AllPrint() << std::format("[{}] AFTER REJECTED CONSTRUCTOR on rank {}\n", test_tag, me);
	const std::vector<double> out = evaluateOnDevice(dt.view(), {1.5 * gyr_s}, {2.0 * gyr_s}, {0.015});
	amrex::AllPrint() << std::format("[{}] USED REJECTED VIEW: {}\n", test_tag, out.front());
}
} // namespace

auto problem_main() -> int
{
	const amrex::ParmParse pp("problem");
	std::string mode;
	pp.get("mode", mode);
	// The FP traps of this process as set by amrex.fpe_trap_* (the CTest cases with traps require this line).
	const amrex::FPExcept fpx = amrex::getFPExcept();
	amrex::Print() << std::format("[{}] FP traps: invalid {} zero {} overflow {}\n", test_tag, amrex::any(fpx & amrex::FPExcept::invalid) ? 1 : 0,
				      amrex::any(fpx & amrex::FPExcept::zero) ? 1 : 0, amrex::any(fpx & amrex::FPExcept::overflow) ? 1 : 0);
	if (mode == "synthetic") {
		runTwoZTableChecks();
		runIrregularTableChecks();
		runDeviceViewChecks();
	} else if (mode == "reject") {
		std::string which;
		int reject_rank = -1;
		pp.get("reject", which);
		pp.query("reject_rank", reject_rank);
		runRejection(which, reject_rank);
	} else {
		ssp::fail(std::format("problem.mode = \"{}\" must be synthetic or reject", mode));
	}
	amrex::ParallelDescriptor::ReduceIntMax(failure_count);
	amrex::Print() << std::format("[{}] {} failure(s)\n", test_tag, failure_count);
	return (failure_count == 0) ? 0 : 1;
}
