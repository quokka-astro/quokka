// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef FIXED_STELLAR_DISK_HPP_
#define FIXED_STELLAR_DISK_HPP_

/// \file fixed_stellar_disk.hpp
/// \brief Deterministic host-side sampler of a fixed stellar disk: the mass plan of a finite box and the position and
/// mass of every source.
///
/// Vertical profile about the midplane, with zeta = (z - midplane) / scaleHeight:
///     rho(z) = Sigma / (2 h) (1 + zeta^2)^(-3/2),      g(zeta) = zeta / sqrt(1 + zeta^2) in (-1, 1),
/// where g is the integral of rho / (Sigma / 2) from the midplane and Sigma is the present-day surface density of the
/// full vertical column. A box [lo, hi) with any (also asymmetric) z extent holds the current mass
///     boxMass = Sigma f Lx Ly,      f = [g(zeta_hi) - g(zeta_lo)] / 2.
/// The disk is uniform in x and y. Nothing is renormalized to the box: the mass outside its z range is not sampled.
///
/// Mass split, with r = boxMass / targetMass:
///  - r within the relative tolerance exact_multiple_rtol of an integer n >= 1: n sources of boxMass / n each;
///  - otherwise floor(r) sources of targetMass and one last source with the remainder boxMass - floor(r) targetMass.
///    For r < 1 this is a single source holding boxMass.
/// Sources are numbered 0 .. count - 1; the zero-based index is the persistent identity of a source. Sources
/// 0 .. count - 2 carry Plan::fullMass and source count - 1 carries Plan::lastMass.
///
/// Positions: inverse-CDF sampling of the truncated profile in z and uniform sampling in x and y, from the counter-based
/// generator "splitmix64-counter-v2" keyed by (seed, index, stream) with streams 0, 1, 2 for x, y, z. A source is a pure
/// function of (Config, lo, hi, Plan, index): it does not depend on the order of evaluation, on other sources or on any
/// parallel decomposition, and nothing is allocated.
///
/// Units: CGS throughout (cm, g, s); metallicity is a mass fraction. This header reads no input, selects no physical
/// value and has no dependency beyond the C++ standard library.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>

namespace quokka::fixed_disk
{

// Relative tolerance within which boxMass / targetMass counts as an integer.
inline constexpr double exact_multiple_rtol = 1.0e-10;

// Exclusive upper limit of boxMass / targetMass (the largest 32-bit signed integer), so that every source index fits
// in an int particle component and the conversion of the count to an integer is exact. An engineering limit of the
// representation, not a physical one.
inline constexpr double max_mass_ratio = 2147483647.0;

// Exclusive upper limit of |zeta| at the z faces of the box. g(zeta) rounds to exactly +-1 from |zeta| ~ 9.5e7 on, where
// the inverse CDF is not representable; faces at or beyond 2^27 scale heights are rejected before g is evaluated.
inline constexpr double max_abs_zeta = 0x1.0p+27;

// Description of the disk. Value-initialization gives zeros; there are no physical defaults, and makePlan rejects a
// zero in any field that must be positive.
struct Config {
	double surfaceDensity = 0.0;	// present-day surface density of the full vertical column, Sigma [g cm^-2]
	double scaleHeight = 0.0;	// scale height h of the profile [cm]
	double midplane = 0.0;		// z coordinate of the midplane [cm]
	double targetMass = 0.0;	// target current mass of one source [g]
	double age = 0.0;		// age of the population at the start [s]
	double metallicity = 0.0;	// metallicity Z (mass fraction)
	double survivingFraction = 0.0; // current mass / birth mass of the population, in (0, 1]
	std::uint64_t seed = 0;		// seed of the counter-based generator
};

using Point = std::array<double, 3>; // x, y, z [cm]

// One source. Its zero-based index is its persistent identity.
struct Source {
	Point position{};	  // inside [lo, hi) in every direction [cm]
	double currentMass = 0.0; // present-day represented mass [g]
	double birthMass = 0.0;	  // currentMass / survivingFraction [g]
};

// Mass plan of a box. Sources 0 .. count - 2 carry fullMass and source count - 1 carries lastMass; for count = 1,
// lastMass is the mass of the only source. For an exact multiple lastMass equals fullMass.
struct Plan {
	std::uint64_t count = 0; // number of sources (>= 1 in a valid plan)
	double boxMass = 0.0;	 // current mass of the disk inside the box [g]
	double fullMass = 0.0;	 // current mass of every source but the last [g]
	double lastMass = 0.0;	 // current mass of the last source [g]
};

namespace detail
{
// Cumulative profile g(zeta) = zeta / sqrt(1 + zeta^2): integral of rho / (Sigma / 2) from the midplane.
inline auto cumulativeProfile(double zeta) -> double { return zeta / std::sqrt(1.0 + (zeta * zeta)); }

// Inverse of cumulativeProfile for |q| < 1.
inline auto inverseCumulativeProfile(double q) -> double { return q / std::sqrt((1.0 - q) * (1.0 + q)); }

inline auto splitmix64(std::uint64_t x) -> std::uint64_t
{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31U);
}

// Map 64 random bits to a double strictly inside (0, 1), with no rounding:
// k = bits >> 12 < 2^52 converts exactly; k + 0.5 < 2^52 is exact because doubles below 2^52 have spacing <= 0.5;
// scaling by 2^-52 is exact. The result is (k + 1/2) 2^-52, in [2^-53, 1 - 2^-53].
inline auto uniformFromBits(std::uint64_t bits) -> double { return (static_cast<double>(bits >> 12U) + 0.5) * 0x1.0p-52; }

// Uniform variate strictly inside (0, 1), a pure function of (seed, index, stream).
inline auto counterUniform(std::uint64_t seed, std::uint64_t index, std::uint64_t stream) -> double
{
	return uniformFromBits(splitmix64(splitmix64(splitmix64(seed) ^ index) ^ stream));
}

// Keep a coordinate inside the half-open interval [lo, hi).
inline auto clampHalfOpen(double v, double lo, double hi) -> double
{
	if (v < lo) {
		return lo;
	}
	if (v >= hi) {
		// A few ulp of the box size below hi. When the box lies far from the origin (|hi| >> hi - lo) that offset is
		// below the spacing of doubles at hi and the subtraction returns hi itself; take the next double towards lo.
		const double below = hi - (4.0 * std::numeric_limits<double>::epsilon() * (hi - lo));
		return (below < hi) ? below : std::nextafter(hi, lo);
	}
	return v;
}

// Height [cm] of the quantile q of the cumulative profile. |q| < 1 except when a z face is so far from the midplane that
// q rounds to +-1; the inverse is then infinite, which clampHalfOpen maps to the face. Those two cases return the face
// directly, without the division by zero.
inline auto heightFromQuantile(double q, double midplane, double scale_height, double zlo, double zhi) -> double
{
	if (q >= 1.0) {
		return zhi;
	}
	if (q <= -1.0) {
		return zlo;
	}
	return midplane + (scale_height * inverseCumulativeProfile(q));
}

inline auto finitePositive(double v) -> bool { return std::isfinite(v) && v > 0.0; }
} // namespace detail

// Mass plan of the disk `cfg` inside the box [lo, hi) [cm]. Returns an empty string and fills `plan` on success;
// otherwise returns the reason and leaves `plan` untouched. Checks every field of `cfg` (including age and
// metallicity, which the sampler itself does not use), the box, the representability of the profile at the z faces
// and every derived mass.
inline auto makePlan(Config const &cfg, Point const &lo, Point const &hi, Plan &plan) -> std::string
{
	if (!detail::finitePositive(cfg.surfaceDensity)) {
		return "fixed_disk: surfaceDensity must be finite and positive [g cm^-2].";
	}
	if (!detail::finitePositive(cfg.scaleHeight)) {
		return "fixed_disk: scaleHeight must be finite and positive [cm].";
	}
	if (!std::isfinite(cfg.midplane)) {
		return "fixed_disk: midplane must be finite [cm].";
	}
	if (!detail::finitePositive(cfg.targetMass)) {
		return "fixed_disk: targetMass must be finite and positive [g].";
	}
	if (!detail::finitePositive(cfg.age)) {
		return "fixed_disk: age must be finite and positive [s].";
	}
	if (!std::isfinite(cfg.metallicity) || cfg.metallicity < 0.0 || cfg.metallicity >= 1.0) {
		return "fixed_disk: metallicity must be a mass fraction in [0, 1).";
	}
	if (!std::isfinite(cfg.survivingFraction) || cfg.survivingFraction <= 0.0 || cfg.survivingFraction > 1.0) {
		return "fixed_disk: survivingFraction must lie in (0, 1].";
	}
	for (std::size_t d = 0; d < lo.size(); ++d) {
		if (!std::isfinite(lo[d]) || !std::isfinite(hi[d]) || !(lo[d] < hi[d]) || !std::isfinite(hi[d] - lo[d])) {
			return std::format("fixed_disk: the box needs finite bounds with lo < hi and a finite extent in direction {} [cm].", d);
		}
	}

	// Profile at the z faces. The negated comparisons also reject a NaN or infinite zeta.
	const double zeta_lo = (lo[2] - cfg.midplane) / cfg.scaleHeight;
	const double zeta_hi = (hi[2] - cfg.midplane) / cfg.scaleHeight;
	if (!(std::abs(zeta_lo) < max_abs_zeta) || !(std::abs(zeta_hi) < max_abs_zeta)) {
		return std::format("fixed_disk: a z face of the box lies {:.3g} scale heights or more from the midplane; the vertical profile is not "
				   "representable there.",
				   max_abs_zeta);
	}
	const double g_lo = detail::cumulativeProfile(zeta_lo);
	const double g_hi = detail::cumulativeProfile(zeta_hi);
	if (!(std::abs(g_lo) < 1.0) || !(std::abs(g_hi) < 1.0)) {
		return "fixed_disk: the cumulative vertical profile rounds to +-1 at a z face of the box (face too many scale heights from the "
		       "midplane); its inverse is not representable there.";
	}
	if (!(g_lo < g_hi)) {
		return "fixed_disk: the box encloses no representable stellar mass (the cumulative vertical profile is equal at both z faces).";
	}

	// Finite-box current mass: Sigma times the enclosed fraction of the column times the xy area.
	const double Lx = hi[0] - lo[0];
	const double Ly = hi[1] - lo[1];
	const double enclosed_fraction = 0.5 * (g_hi - g_lo);
	const double box_mass = cfg.surfaceDensity * enclosed_fraction * Lx * Ly;
	if (!detail::finitePositive(box_mass)) {
		return std::format("fixed_disk: the current mass of the disk inside the box is {} g; it must be finite and positive.", box_mass);
	}

	const double ratio = box_mass / cfg.targetMass;
	if (!(ratio < max_mass_ratio)) { // also rejects an overflowed ratio, before any conversion to an integer
		return std::format("fixed_disk: the box holds {:.6e} sources of targetMass; fewer than {:.0f} are supported. Increase targetMass.", ratio,
				   max_mass_ratio);
	}

	Plan p;
	p.boxMass = box_mass;
	const double nearest = std::round(ratio);
	if (nearest >= 1.0 && std::abs(ratio - nearest) <= exact_multiple_rtol * ratio) {
		// Exact multiple: equal sources, no remainder.
		p.count = static_cast<std::uint64_t>(nearest);
		p.fullMass = box_mass / nearest;
		p.lastMass = p.fullMass;
	} else {
		// floor(ratio) sources of targetMass and one remainder source (the only source if the box holds less than targetMass).
		const double n_full = std::floor(ratio);
		p.count = static_cast<std::uint64_t>(n_full) + 1;
		p.fullMass = cfg.targetMass;
		p.lastMass = box_mass - (n_full * cfg.targetMass);
	}
	if (!detail::finitePositive(p.fullMass) || !detail::finitePositive(p.lastMass)) {
		return std::format("fixed_disk: the mass split gives source masses {} g and {} g (last source); both must be finite and positive.", p.fullMass,
				   p.lastMass);
	}
	if (!std::isfinite(p.fullMass / cfg.survivingFraction) || !std::isfinite(p.lastMass / cfg.survivingFraction)) {
		return "fixed_disk: a source birth mass (current mass / survivingFraction) is not finite.";
	}
	plan = p;
	return {};
}

// Source `id` of the plan. The cohort prefix offsets only the random streams. Precondition: `plan` was filled by a successful makePlan(cfg, lo, hi, plan) with
// the same cfg, lo and hi, and id < plan.count. Nothing is checked here.
inline auto sample(Config const &cfg, Point const &lo, Point const &hi, Plan const &plan, std::uint64_t id, std::uint64_t prefix = 0) -> Source
{
	const double ux = detail::counterUniform(cfg.seed, prefix + id, 0);
	const double uy = detail::counterUniform(cfg.seed, prefix + id, 1);
	const double uz = detail::counterUniform(cfg.seed, prefix + id, 2);
	const double g_lo = detail::cumulativeProfile((lo[2] - cfg.midplane) / cfg.scaleHeight);
	const double g_hi = detail::cumulativeProfile((hi[2] - cfg.midplane) / cfg.scaleHeight);
	const double q = g_lo + (uz * (g_hi - g_lo));
	const double z = detail::heightFromQuantile(q, cfg.midplane, cfg.scaleHeight, lo[2], hi[2]);

	Source s;
	s.position = {detail::clampHalfOpen(lo[0] + (ux * (hi[0] - lo[0])), lo[0], hi[0]), detail::clampHalfOpen(lo[1] + (uy * (hi[1] - lo[1])), lo[1], hi[1]),
		      detail::clampHalfOpen(z, lo[2], hi[2])};
	s.currentMass = (id + 1 < plan.count) ? plan.fullMass : plan.lastMass;
	s.birthMass = s.currentMass / cfg.survivingFraction;
	return s;
}

} // namespace quokka::fixed_disk

#endif // FIXED_STELLAR_DISK_HPP_
