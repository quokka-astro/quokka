// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <vector>

#include "AMReX_BLassert.H"
#include "AMReX_ParmParse.H"
#include "particles/agb_returns.hpp"

namespace
{
using quokka::Myr_in_s;
namespace agb = quokka::agb;

void check(double value, double expected)
{
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(value - expected) <= 2.e-12 * std::abs(expected), std::format("Got {}, expected {}", value, expected));
}

void checkIntegral()
{
	// Half the initial mass returns to the gas. The first isotope is constant per star,
	// the second increases linearly with initial mass and the third is absent.
	const agb::Model low{.initialMass = 1., .lifetime = 6. * Myr_in_s, .ejecta = {.mass = 0.5, .isotopes = {0.1, 0.2, 0.}}};
	const agb::Model high{.initialMass = 1.25, .lifetime = 4. * Myr_in_s, .ejecta = {.mass = 0.625, .isotopes = {0.1, 0.25, 0.}}};
	agb::Ejecta result{.mass = 0., .isotopes = {0., 0., 0.}};
	agb::detail::addBin(low, high, 3. * Myr_in_s, 5. * Myr_in_s, result);
	// Integrate from mass 1.125 to 1.25. Normalization from quadrature in log mass over the full IMF.
	constexpr double normalization = 0.22445570511793642;
	const double mass = normalization * (std::pow(1.125, -0.3) - std::pow(1.25, -0.3)) / 0.3;
	const double number = normalization * (std::pow(1.125, -1.3) - std::pow(1.25, -1.3)) / 1.3;
	check(result.mass, 0.5 * mass);
	check(result.isotopes[0], 0.1 * number);
	check(result.isotopes[1], 0.2 * mass);
	check(result.isotopes[2], 0.);

	agb::Ejecta small{.mass = 0., .isotopes = {0., 0., 0.}};
	agb::detail::addBin(low, high, 5. * Myr_in_s, 5. * Myr_in_s + 1., small);
	check(small.mass, 0.5 * normalization * std::pow(1.125, -1.3) * 0.125 / Myr_in_s);
}

void checkK16(std::string const &path, std::vector<std::string> const &names)
{
	agb::K16 table;
	const auto error = table.load(path, names);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
	const double start = 300. * Myr_in_s;
	const double end = 12185. * Myr_in_s;
	agb::Ejecta full;
	AMREX_ALWAYS_ASSERT(table.returns(start, end, 0.014, 1., 1., full).empty());
	// Independent 64-point Gauss-Legendre integration in age, split at every stellar lifetime.
	check(full.mass, 0.14479283585531386);
	AMREX_ALWAYS_ASSERT(full.isotopes.size() == 3);
	check(full.isotopes[0], 0.0007805909921921642);
	check(full.isotopes[1], 0.00024398185379858792);
	check(full.isotopes[2], 0.0008722462021144909);

	agb::Ejecta first;
	agb::Ejecta second;
	const double split = 1186. * Myr_in_s;
	AMREX_ALWAYS_ASSERT(table.returns(start, split, 0.014, 100., 80., first).empty());
	AMREX_ALWAYS_ASSERT(table.returns(split, end, 0.014, 100., 80. - first.mass, second).empty());
	check(first.mass + second.mass, 100. * full.mass);
	for (std::size_t i = 0; i < 3; ++i) {
		check(first.isotopes[i] + second.isotopes[i], 100. * full.isotopes[i]);
	}

	AMREX_ALWAYS_ASSERT(!table.load(path, {"C12", "c12"}).empty());
	AMREX_ALWAYS_ASSERT(!table.load(path, {"missing"}).empty());
	AMREX_ALWAYS_ASSERT(!table.returns(start, end, 0.014, 1., 0.01, full).empty());
	AMREX_ALWAYS_ASSERT(!table.returns(start, end, 0.008, 1., 1., full).empty());
	AMREX_ALWAYS_ASSERT(!table.returns(start - 10., end, 0.014, 1., 1., full).empty());
	AMREX_ALWAYS_ASSERT(!table.returns(start, end + 128., 0.014, 1., 1., full).empty());
	check(full.mass, 0.14479283585531386);
	AMREX_ALWAYS_ASSERT(table.returns(start, start, 0.014, 1., 0., full).empty());
	check(full.mass, 0.);
	AMREX_ALWAYS_ASSERT(table.load(path, {"Eu151", "ba138"}).empty());
	AMREX_ALWAYS_ASSERT(table.returns(start, end, 0.014, 1., 1., full).empty());
	check(full.isotopes[0], 4.706743839412636e-11);
	check(full.isotopes[1], 2.89977465289935e-8);
}
} // namespace

auto problem_main() -> int
{
	checkIntegral();
	const amrex::ParmParse pp("agb");
	std::vector<std::string> names;
	pp.getarr("isotopes", names);
	std::vector<std::size_t> columns;
	AMREX_ALWAYS_ASSERT(agb::detail::selectColumns({"o16", "c12", "n14"}, names, columns).empty());
	AMREX_ALWAYS_ASSERT(columns == std::vector<std::size_t>({1, 2, 0}));

	std::string path;
	if (pp.query("table", path) != 0) {
		checkK16(path, names);
	}
	return 0;
}
