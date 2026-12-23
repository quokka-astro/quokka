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
	const agb::Model low{.initialMass = 1., .lifetime = 6.25 * Myr_in_s, .ejecta = {.mass = 0.5, .isotopes = {0.1, 0.2, 0.}}};
	const agb::Model high{.initialMass = 1.25, .lifetime = 4. * Myr_in_s, .ejecta = {.mass = 0.625, .isotopes = {0.1, 0.25, 0.}}};
	const std::vector<agb::Model> models{low, high};
	agb::Ejecta result;
	AMREX_ALWAYS_ASSERT(agb::detail::integrate(models, high.lifetime, 5. * Myr_in_s, 0.014, 1., 1., result).empty());
	// Here t = 6.25 Myr / m^2. Integrate from m(5 Myr) to 1.25.
	const double m = std::sqrt(6.25 / 5.);
	constexpr double normalization = 0.22445570511793642;
	const double mass = normalization * (std::pow(m, -0.3) - std::pow(1.25, -0.3)) / 0.3;
	const double number = normalization * (std::pow(m, -1.3) - std::pow(1.25, -1.3)) / 1.3;
	check(result.mass, 0.5 * mass);
	check(result.isotopes[0], 0.1 * number);
	check(result.isotopes[1], 0.2 * mass);
	check(result.isotopes[2], 0.);

	AMREX_ALWAYS_ASSERT(!agb::detail::integrate(models, high.lifetime, low.lifetime, 0.014, 1., 0., result).empty());
	AMREX_ALWAYS_ASSERT(!agb::detail::integrate(models, high.lifetime - 1., low.lifetime, 0.014, 1., 1., result).empty());
	AMREX_ALWAYS_ASSERT(!agb::detail::integrate(models, high.lifetime, low.lifetime + 1., 0.014, 1., 1., result).empty());
	check(result.mass, 0.5 * mass);

	// Over one second the mass interval is about 4e-15 solar masses.
	agb::Ejecta small;
	AMREX_ALWAYS_ASSERT(agb::detail::integrate(models, 5. * Myr_in_s, 5. * Myr_in_s + 1., 0.014, 1., 1., small).empty());
	check(small.mass, 0.5 * normalization * std::pow(m, -0.3) / (10. * Myr_in_s));
}

void checkK16(std::string const &path, std::vector<std::string> const &names)
{
	agb::K16 table;
	const auto error = table.load(path, names);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
	const double start = 282. * Myr_in_s;
	const double end = 12186. * Myr_in_s;
	agb::Ejecta full;
	AMREX_ALWAYS_ASSERT(table.returns(start, end, 0.014, 1., 1., full).empty());
	// Independent 64-point Gauss-Legendre integration in age, split at every stellar lifetime.
	check(full.mass, 0.14695185020476073);
	AMREX_ALWAYS_ASSERT(full.isotopes.size() == 3);
	check(full.isotopes[0], 0.0008011065344556809);
	check(full.isotopes[1], 0.0002484370736305482);
	check(full.isotopes[2], 0.0008845433155499752);

	agb::Ejecta first;
	agb::Ejecta second;
	const double split = 300. * Myr_in_s;
	AMREX_ALWAYS_ASSERT(table.returns(start, split, 0.014, 100., 80., first).empty());
	AMREX_ALWAYS_ASSERT(table.returns(split, end, 0.014, 100., 80. - first.mass, second).empty());
	check(first.mass, 100. * 0.002418589649066171);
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
	check(full.mass, 0.14695185020476073);
	AMREX_ALWAYS_ASSERT(table.returns(start, start, 0.014, 1., 0., full).empty());
	check(full.mass, 0.);
	AMREX_ALWAYS_ASSERT(table.load(path, {"Eu151", "ba138"}).empty());
	AMREX_ALWAYS_ASSERT(table.returns(start, end, 0.014, 1., 1., full).empty());
	check(full.isotopes[0], 4.7714650338154153e-11);
	check(full.isotopes[1], 2.9423084145206387e-8);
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
	if (pp.query("corrupt_table", path) != 0) {
		agb::K16 table;
		AMREX_ALWAYS_ASSERT(table.load(path, names).find("checksum mismatch") != std::string::npos);
		agb::Ejecta out;
		AMREX_ALWAYS_ASSERT(!table.returns(300. * Myr_in_s, 400. * Myr_in_s, 0.014, 1., 1., out).empty());
	}
	if (pp.query("table", path) != 0) {
		checkK16(path, names);
	}
	return 0;
}
