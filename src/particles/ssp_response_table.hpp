// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef SSP_RESPONSE_TABLE_HPP_
#define SSP_RESPONSE_TABLE_HPP_

/// \file ssp_response_table.hpp
/// \brief Cumulative continuous-return response of a simple stellar population (SSP), per unit SSP birth mass.
///
/// A response table defines, on nodes in age a [s] and metallicity Z (mass fraction),
///     F_mass(a, Z)  cumulative total returned (ejected) gas mass per unit SSP birth mass, and
///     F_i(a, Z)     cumulative ejected mass of tracked isotope i per unit SSP birth mass (total ejecta, not net yield).
/// The mass returned by one SSP particle over an age interval (a0, a1] is M_birth [F(a1, Z) - F(a0, Z)]. It is
/// evaluated as the integral of the per-segment slopes over the interval (increment()), which avoids the cancellation
/// of two nearly equal cumulative values for short intervals (relative error ~ eps instead of ~ eps F / dF).
///
/// Interpolation: linear in age within an age segment, then linear in Z between the two bracketing Z nodes. Both
/// operations are convex combinations with non-negative weights, so monotonicity and the per-segment isotope budget
/// sum_i dF_i <= dF_mass carry over from the nodes to every sub-interval. Within an age segment the interpolant is
/// limited to [F(node_lo), F(node_hi)] solely to remove a one-ulp overshoot of the floating-point formula; the table
/// itself must already be monotone, so this never hides a negative return. Both axes are searched by bisection.
///
/// Domain: ages in [a_first, a_last] and Z in [Z_first, Z_last] (one Z node: Z must equal it exactly). There is no
/// extrapolation and no clamping: queries outside the domain are errors that callers must reject before modifying state.
///
/// Why not quokka::DataTable: DataTable (src/util/DataTable.hpp) interpolates on uniform linear or logarithmic grids
/// only, and returns point values. A response is tabulated on irregular age nodes (for example the death ages of the
/// stellar masses that bound the tabulated yields), and its users need the increment over an age interval, evaluated
/// stably from the per-segment slopes. Resampling the nodes onto a uniform grid would change the represented
/// response, so this header keeps its own small table with the same host/device-view pattern.
///
/// This header defines the table, its validation, its device view and its hash. It selects no response: tables are
/// built by the caller.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "AMReX.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuQualifiers.H"

namespace quokka::ssp_response
{

/// Ends the run with `message`. amrex::Abort can return on some MPI stacks (observed with two ranks on macOS/MPICH),
/// so the abort is followed by std::abort(): no caller ever continues after a rejected response.
[[noreturn]] inline void fail(std::string const &message)
{
	amrex::Abort(message);
	std::abort();
}

// Relative tolerance for the per-segment isotope budget sum_i dF_i <= dF_mass (accounts for decimal input rounding).
inline constexpr double isotope_budget_rtol = 1.0e-12;

// Host representation of a response table.
struct Table {
	std::string model_id;		   // model name
	std::string covers;		   // which mass-loss processes F_mass contains (documentation; checked into metadata)
	std::vector<double> ages;	   // [s], strictly increasing, >= 2 nodes
	std::vector<double> metallicities; // strictly increasing, >= 1 node
	std::vector<std::string> isotopes; // tracked isotope names, in the order of the state layout
	std::vector<double> F_mass;	   // [iZ * nA + iA]
	std::vector<double> F_iso;	   // [(i * nZ + iZ) * nA + iA]
	// Canonical identity of the table's source, set by whoever builds the table (for example a file pin and declared
	// policies); hashed only when non-empty, so a table without one keeps its hash.
	std::string provenance;

	[[nodiscard]] auto nA() const -> int { return static_cast<int>(ages.size()); }
	[[nodiscard]] auto nZ() const -> int { return static_cast<int>(metallicities.size()); }
	[[nodiscard]] auto nIso() const -> int { return static_cast<int>(isotopes.size()); }
	[[nodiscard]] auto mass(int iZ, int iA) const -> double { return F_mass[(static_cast<std::size_t>(iZ) * nA()) + iA]; }
	[[nodiscard]] auto iso(int i, int iZ, int iA) const -> double { return F_iso[((static_cast<std::size_t>(i) * nZ() + iZ) * nA()) + iA]; }
};

// Validate a table. Returns an empty string if valid, otherwise a description of the first violation.
inline auto validate(Table const &t) -> std::string
{
	const int nA = t.nA();
	const int nZ = t.nZ();
	const int nI = t.nIso();
	if (nA < 2) {
		return "at least two age nodes are required";
	}
	if (nZ < 1) {
		return "at least one metallicity node is required";
	}
	if (t.F_mass.size() != static_cast<std::size_t>(nA) * nZ) {
		return std::format("F_mass has {} values, expected nZ * nA = {}", t.F_mass.size(), static_cast<std::size_t>(nA) * nZ);
	}
	if (t.F_iso.size() != static_cast<std::size_t>(nI) * nA * nZ) {
		return std::format("isotope tables have {} values, expected nIso * nZ * nA = {}", t.F_iso.size(), static_cast<std::size_t>(nI) * nA * nZ);
	}
	for (int iA = 0; iA < nA; ++iA) {
		if (!std::isfinite(t.ages[iA]) || t.ages[iA] < 0.0 || (iA > 0 && !(t.ages[iA] > t.ages[iA - 1]))) {
			return std::format("age nodes must be finite, non-negative and strictly increasing (node {})", iA);
		}
	}
	for (int iZ = 0; iZ < nZ; ++iZ) {
		if (!std::isfinite(t.metallicities[iZ]) || t.metallicities[iZ] < 0.0 || t.metallicities[iZ] >= 1.0 ||
		    (iZ > 0 && !(t.metallicities[iZ] > t.metallicities[iZ - 1]))) {
			return std::format("metallicity nodes must lie in [0, 1) and be strictly increasing (node {})", iZ);
		}
	}
	for (int i = 0; i < nI; ++i) {
		for (int j = 0; j < i; ++j) {
			if (t.isotopes[i] == t.isotopes[j]) {
				return std::format("isotope {} is listed twice", t.isotopes[i]);
			}
		}
	}
	for (int iZ = 0; iZ < nZ; ++iZ) {
		for (int iA = 0; iA < nA; ++iA) {
			const double fm = t.mass(iZ, iA);
			if (!std::isfinite(fm) || fm < 0.0 || fm > 1.0) {
				return std::format("F_mass(Z node {}, age node {}) = {} is outside [0, 1]", iZ, iA, fm);
			}
			if (iA > 0 && fm < t.mass(iZ, iA - 1)) {
				return std::format("F_mass decreases between age nodes {} and {} at Z node {} (negative return)", iA - 1, iA, iZ);
			}
			const double budget = fm * (1.0 + isotope_budget_rtol);
			// A single value above the budget already makes the sum exceed it (the sum of non-negative values is at least
			// each of them, also in floating point). Such values are not summed, so a finite but huge value is reported
			// below instead of overflowing the sum; the decision and the message are those of the sum check.
			bool above_budget = false;
			double iso_sum = 0.0;
			double diso_sum = 0.0;
			for (int i = 0; i < nI; ++i) {
				const double fi = t.iso(i, iZ, iA);
				if (!std::isfinite(fi) || fi < 0.0) {
					return std::format("F_{}(Z node {}, age node {}) = {} is negative or not finite", t.isotopes[i], iZ, iA, fi);
				}
				if (iA > 0 && fi < t.iso(i, iZ, iA - 1)) {
					return std::format("F_{} decreases between age nodes {} and {} at Z node {} (negative return)", t.isotopes[i], iA - 1,
							   iA, iZ);
				}
				if (fi > budget) {
					above_budget = true;
				}
				if (!above_budget) {
					iso_sum += fi;
					if (iA > 0) {
						diso_sum += fi - t.iso(i, iZ, iA - 1); // both values <= the budgets of their (valid) nodes
					}
				}
			}
			if (above_budget || iso_sum > budget) {
				return std::format("sum of isotope F exceeds F_mass at Z node {}, age node {}", iZ, iA);
			}
			if (iA > 0 && diso_sum > (fm - t.mass(iZ, iA - 1)) * (1.0 + isotope_budget_rtol)) {
				return std::format("isotope returns exceed the total returned mass between age nodes {} and {} at Z node {}", iA - 1, iA, iZ);
			}
		}
	}
	return {};
}

// Device-usable, trivially copyable view of a table: pointers into storage owned by a DeviceTable, valid while that
// DeviceTable exists and is not uploaded again.
struct View {
	const double *ages = nullptr;
	const double *Z = nullptr;
	const double *F_mass = nullptr;
	const double *F_iso = nullptr;
	int nA = 0;
	int nZ = 0;
	int nIso = 0;

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto inDomain(double age, double metallicity) const -> bool
	{
		const bool age_ok = (age >= ages[0]) && (age <= ages[nA - 1]);
		const bool z_ok = (nZ == 1) ? (metallicity == Z[0]) : ((metallicity >= Z[0]) && (metallicity <= Z[nZ - 1]));
		return age_ok && z_ok;
	}

	// Segment s in [0, n - 2] of the strictly increasing nodes x[0..n-1] (n >= 2) that contains v, by bisection: the
	// largest s <= n - 2 with x[s] <= v, or 0 if there is none (v below x[0], or v not a number). A value equal to an
	// interior node selects the segment starting there; the last node selects the last segment.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto nodeSegment(const double *x, int n, double v) -> int
	{
		int lo = 0;
		int hi = n - 1;
		while (hi - lo > 1) {
			const int mid = (lo + hi) / 2;
			if (x[mid] <= v) {
				lo = mid;
			} else {
				hi = mid;
			}
		}
		return lo;
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageSegment(double age) const -> int { return nodeSegment(ages, nA, age); }

	// Lower Z node of the bracketing pair (nZ >= 2).
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto zSegment(double metallicity) const -> int { return nodeSegment(Z, nZ, metallicity); }

	// Interpolate the curve `f` (stride nA per Z node, offset to Z node 0) in age for Z node iZ.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageInterp(const double *f, int iZ, int s, double age) const -> double
	{
		const double f0 = f[(iZ * nA) + s];
		const double f1 = f[(iZ * nA) + s + 1];
		const double t = (age - ages[s]) / (ages[s + 1] - ages[s]);
		const double v = f0 + (t * (f1 - f0));
		return (v > f1) ? f1 : v; // remove a one-ulp overshoot only; f1 >= f0 by validation
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto interp(const double *f, double age, double metallicity) const -> double
	{
		const int s = ageSegment(age);
		if (nZ == 1) {
			return ageInterp(f, 0, s, age);
		}
		const int z0 = zSegment(metallicity);
		const double w1 = (metallicity - Z[z0]) / (Z[z0 + 1] - Z[z0]);
		const double w0 = 1.0 - w1;
		return (w0 * ageInterp(f, z0, s, age)) + (w1 * ageInterp(f, z0 + 1, s, age));
	}

	// Increment of the age-interpolated curve over (a0, a1] for Z node iZ, evaluated stably as the integral of the
	// per-segment slopes (no subtraction of two nearly equal cumulative values). Non-negative by construction for a
	// validated (monotone) table; relative rounding error of a few eps per touched segment.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto ageIncrement(const double *f, int iZ, double a0, double a1) const -> double
	{
		if (!(a1 > a0)) {
			return 0.0;
		}
		double sum = 0.0;
		for (int s = ageSegment(a0); s < nA - 1; ++s) {
			const double lo = (a0 > ages[s]) ? a0 : ages[s];
			const double hi = (a1 < ages[s + 1]) ? a1 : ages[s + 1];
			if (hi > lo) {
				const double slope = (f[(iZ * nA) + s + 1] - f[(iZ * nA) + s]) / (ages[s + 1] - ages[s]);
				sum += slope * (hi - lo);
			}
			if (a1 <= ages[s + 1]) {
				break;
			}
		}
		return sum;
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto increment(const double *f, double a0, double a1, double metallicity) const -> double
	{
		if (nZ == 1) {
			return ageIncrement(f, 0, a0, a1);
		}
		const int z0 = zSegment(metallicity);
		const double w1 = (metallicity - Z[z0]) / (Z[z0 + 1] - Z[z0]);
		const double w0 = 1.0 - w1;
		return (w0 * ageIncrement(f, z0, a0, a1)) + (w1 * ageIncrement(f, z0 + 1, a0, a1));
	}

	// Callers must check inDomain() first.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto mass(double age, double metallicity) const -> double { return interp(F_mass, age, metallicity); }
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto massIncrement(double a0, double a1, double metallicity) const -> double
	{
		return increment(F_mass, a0, a1, metallicity);
	}
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto isoIncrement(int i, double a0, double a1, double metallicity) const -> double
	{
		return increment(F_iso + (static_cast<std::ptrdiff_t>(i) * nZ * nA), a0, a1, metallicity);
	}
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto iso(int i, double age, double metallicity) const -> double
	{
		return interp(F_iso + (static_cast<std::ptrdiff_t>(i) * nZ * nA), age, metallicity);
	}
};

// Owns device copies of a validated table and a host copy. Construction and upload() are local to the calling rank: an
// invalid table ends the run (fail()). Callers that need one decision on all ranks validate collectively first.
class DeviceTable
{
      public:
	DeviceTable() = default;
	explicit DeviceTable(Table const &t) { upload(t); }

	void upload(Table const &t)
	{
		if (const std::string err = validate(t); !err.empty()) {
			fail("Invalid SSP response table: " + err);
		}
		copy(t.ages, ages_);
		copy(t.metallicities, Z_);
		copy(t.F_mass, F_mass_);
		copy(t.F_iso, F_iso_);
		host_ = t;
	}

	// View of the device copies (for device kernels; on a CPU build the same memory is host memory).
	[[nodiscard]] auto view() const -> View
	{
		return View{.ages = ages_.dataPtr(),
			    .Z = Z_.dataPtr(),
			    .F_mass = F_mass_.dataPtr(),
			    .F_iso = F_iso_.dataPtr(),
			    .nA = host_.nA(),
			    .nZ = host_.nZ(),
			    .nIso = host_.nIso()};
	}

	// Host view backed by the host copy (for host-side evaluation, e.g. startup consistency checks).
	[[nodiscard]] auto hostView() const -> View
	{
		return View{.ages = host_.ages.data(),
			    .Z = host_.metallicities.data(),
			    .F_mass = host_.F_mass.data(),
			    .F_iso = host_.F_iso.data(),
			    .nA = host_.nA(),
			    .nZ = host_.nZ(),
			    .nIso = host_.nIso()};
	}

	[[nodiscard]] auto table() const -> Table const & { return host_; }

      private:
	static void copy(std::vector<double> const &src, amrex::Gpu::DeviceVector<double> &dst)
	{
		dst.resize(src.size());
		if (!src.empty()) {
			amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(), dst.begin());
		}
	}
	amrex::Gpu::DeviceVector<double> ages_;
	amrex::Gpu::DeviceVector<double> Z_;
	amrex::Gpu::DeviceVector<double> F_mass_;
	amrex::Gpu::DeviceVector<double> F_iso_;
	Table host_;
};

// FNV-1a hash over the model identity, isotope names and the exact bit patterns of all node values.
inline auto hash(Table const &t) -> std::uint64_t
{
	std::uint64_t h = 0xcbf29ce484222325ULL;
	const auto mix_bytes = [&h](const void *data, std::size_t n) {
		const auto *b = static_cast<const unsigned char *>(data);
		for (std::size_t k = 0; k < n; ++k) {
			h ^= b[k];
			h *= 0x100000001b3ULL;
		}
	};
	const auto mix_str = [&](std::string const &s) {
		mix_bytes(s.data(), s.size());
		const unsigned char sep = 0;
		mix_bytes(&sep, 1);
	};
	const auto mix_vec = [&](std::vector<double> const &v) {
		const std::uint64_t n = v.size();
		mix_bytes(&n, sizeof(n));
		for (double const x : v) {
			const auto bits = std::bit_cast<std::uint64_t>(x);
			mix_bytes(&bits, sizeof(bits));
		}
	};
	mix_str(t.model_id);
	mix_str(t.covers);
	for (auto const &name : t.isotopes) {
		mix_str(name);
	}
	mix_vec(t.ages);
	mix_vec(t.metallicities);
	mix_vec(t.F_mass);
	mix_vec(t.F_iso);
	if (!t.provenance.empty()) {
		mix_str(t.provenance);
	}
	return h;
}

} // namespace quokka::ssp_response

#endif // SSP_RESPONSE_TABLE_HPP_
