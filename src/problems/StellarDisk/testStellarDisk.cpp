// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testStellarDisk.cpp
/// \brief Check finite-column normalization without drawing individual stars.

#include <cmath>

#include "AMReX_BLassert.H"
#include "particles/stellar_disk.hpp"

namespace
{
void checkMass(double measured, double solarMasses) { AMREX_ALWAYS_ASSERT(std::abs(measured / C::M_solar - solarMasses) < 1.e-12 * solarMasses); }
} // namespace

auto problem_main() -> int
{
	const auto disk = quokka::stellar_disk::readCohorts();
	AMREX_ALWAYS_ASSERT(disk.size() == 2);
	AMREX_ALWAYS_ASSERT(disk[0].id == 3 && disk[0].age == 5. * quokka::Gyr_in_s && disk[0].metallicity == 0.014);
	AMREX_ALWAYS_ASSERT(disk[1].id == 7 && disk[1].age == 7. * quokka::Gyr_in_s && disk[1].metallicity == 0.008);

	// The two profiles enclose 3/5 and 4/5 of their respective columns between +/- 300 pc.
	const double side = 200. * C::parsec;
	const double z = 300. * C::parsec;
	constexpr double center = 1.e20;
	AMREX_ALWAYS_ASSERT(disk[0].midplane == center && disk[1].midplane == center);
	const auto first = disk[0].mass(side * side, center - z, center + z);
	const auto second = disk[1].mass(side * side, center - z, center + z);
	checkMass(first.current, 6000.);
	checkMass(first.birth, 7500.);
	checkMass(second.current, 24000.);
	checkMass(second.birth, 40000.);

	// Move the midplane, truncate below it, and split the remaining column into unequal slabs.
	auto shifted = disk.front();
	shifted.midplane = z;
	const auto inner = shifted.mass(side * side, z, 2. * z);
	const auto outer = shifted.mass(side * side, 2. * z, 3. * z);
	const auto both = shifted.mass(side * side, z, 3. * z);
	checkMass(inner.current, 3000.);
	checkMass(inner.birth + outer.birth, both.birth / C::M_solar);
	shifted.survivingFraction = 0.;
	AMREX_ALWAYS_ASSERT(!shifted.valid());

	// Far from the midplane the two cumulative fractions round to the same value.
	auto unit = disk.front();
	unit.midplane = 0.;
	unit.scaleHeight = 1.;
	unit.surfaceDensity = 1.;
	unit.survivingFraction = 1.;
	constexpr double tail = 1.875e-17;
	AMREX_ALWAYS_ASSERT(std::abs(unit.mass(1., 1.e8, 2.e8).current / tail - 1.) < 1.e-12);
	AMREX_ALWAYS_ASSERT(std::abs(unit.mass(1., -2.e8, -1.e8).current / tail - 1.) < 1.e-12);

	// The full column can overflow, or the area times the slab fraction can underflow.
	unit.surfaceDensity = 1.e308;
	AMREX_ALWAYS_ASSERT(std::abs(unit.mass(2., 0., 0.75).current / 6.e307 - 1.) < 1.e-12);
	AMREX_ALWAYS_ASSERT(std::abs(unit.mass(1.e-300, 0., 1.e-30).current / 5.e-23 - 1.) < 1.e-12);
	return 0;
}
