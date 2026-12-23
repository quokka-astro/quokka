// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef STELLAR_DISK_HPP_
#define STELLAR_DISK_HPP_

/// \file stellar_disk.hpp
/// \brief Integrate a horizontally uniform stellar population over a finite vertical slab. All quantities are in CGS.

#include <algorithm>
#include <cmath>
#include <format>
#include <vector>

#include "AMReX_BLassert.H"
#include "AMReX_ParmParse.H"
#include "util/fundamental_constants.hpp"
#include "util/time_units.hpp"

namespace quokka::stellar_disk
{

struct Mass {
	double current;
	double birth;
};

/// One coeval population. Surface density refers to the entire present-day column.
struct Cohort {
	int id;
	double age;
	double metallicity;
	double surfaceDensity;
	double survivingFraction;
	double scaleHeight;
	double midplane;

	[[nodiscard]] auto valid() const -> bool
	{
		return id >= 0 && std::isfinite(age) && age >= 0. && metallicity >= 0. && metallicity < 1. && std::isfinite(surfaceDensity) &&
		       surfaceDensity > 0. && survivingFraction > 0. && survivingFraction <= 1. && std::isfinite(scaleHeight) && scaleHeight > 0. &&
		       std::isfinite(midplane);
	}

	/// Integral of (1 + u^2)^(-3/2) / 2 between the two faces, u = (z - midplane) / scaleHeight.
	[[nodiscard]] auto columnFraction(double lower, double upper) const -> double
	{
		AMREX_ALWAYS_ASSERT(lower < upper);
		const double lo = lower - midplane;
		const double hi = upper - midplane;
		const double rLo = std::hypot(scaleHeight, lo);
		const double rHi = std::hypot(scaleHeight, hi);
		const double sinLo = lo / rLo;
		const double sinHi = hi / rHi;
		if (lo <= 0. && hi >= 0.) {
			return 0.5 * (sinHi - sinLo);
		}

		// For theta = atan(offset / scaleHeight), avoid subtracting nearly equal sines.
		// sin(b) - sin(a) = sin(b-a) * (cos(a) + cos(b)) / (1 + cos(b-a)).
		const double cosLo = scaleHeight / rLo;
		const double cosHi = scaleHeight / rHi;
		// Divide the slab width by the larger radius so both factors stay bounded.
		const double sinDelta = ((upper - lower) / std::max(rLo, rHi)) * std::max(cosLo, cosHi);
		const double cosDelta = sinLo * sinHi + cosLo * cosHi;
		return 0.5 * sinDelta * (cosLo + cosHi) / (1. + cosDelta);
	}

	[[nodiscard]] auto mass(double area, double lower, double upper) const -> Mass
	{
		AMREX_ALWAYS_ASSERT(valid() && area > 0.);
		// Scale the larger factor first to avoid intermediate overflow or premature underflow.
		const auto [smaller, larger] = std::minmax(surfaceDensity, area);
		const double current = smaller * (larger * columnFraction(lower, upper));
		const double birth = current / survivingFraction;
		AMREX_ALWAYS_ASSERT(current > 0. && std::isfinite(birth));
		return {.current = current, .birth = birth};
	}
};

/// Read one or more cohorts. Weight the full column before truncating each profile at the box faces.
inline auto readCohorts() -> std::vector<Cohort>
{
	quokka::registerTimeUnitConstants();
	const amrex::ParmParse disk("old_stars");
	double sigma = 0.;
	double midplane = 0.;
	disk.get("surface_density_Msun_pc2", sigma);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!disk.contains("midplane_z"), "Use old_stars.midplane_z_cm for the midplane height in cm");
	disk.query("midplane_z_cm", midplane);
	AMREX_ALWAYS_ASSERT(std::isfinite(sigma) && sigma > 0.);
	sigma *= C::M_solar / (C::parsec * C::parsec);

	const amrex::ParmParse pp("old_stars.cohorts");
	int n = 0;
	pp.get("n", n);
	AMREX_ALWAYS_ASSERT(n > 0);
	for (auto const *key : {"id", "age", "metallicity", "current_mass_weight", "surviving_fraction", "scale_height_pc"}) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(pp.countval(key) == n, key);
	}

	std::vector<int> ids;
	std::vector<double> age(n);
	std::vector<double> metallicity;
	std::vector<double> weight;
	std::vector<double> fraction;
	std::vector<double> height;
	pp.getarr("id", ids);
	pp.getarrWithParser("age", n, age.data());
	pp.getarr("metallicity", metallicity);
	pp.getarr("current_mass_weight", weight);
	pp.getarr("surviving_fraction", fraction);
	pp.getarr("scale_height_pc", height);

	std::vector<Cohort> cohorts;
	double sum = 0.;
	for (int i = 0; i < n; ++i) {
		const Cohort group{.id = ids[i],
				   .age = age[i],
				   .metallicity = metallicity[i],
				   .surfaceDensity = sigma * weight[i],
				   .survivingFraction = fraction[i],
				   .scaleHeight = height[i] * C::parsec,
				   .midplane = midplane};
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(group.valid(), std::format("Invalid stellar cohort at index {}", i));
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(i == 0 || ids[i] > ids[i - 1], std::format("Stellar cohort IDs must increase at index {}", i));
		cohorts.push_back(group);
		sum += weight[i];
	}
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(sum - 1.) <= 1.e-12, "Stellar column weights must sum to one");
	return cohorts;
}

} // namespace quokka::stellar_disk

#endif // STELLAR_DISK_HPP_
