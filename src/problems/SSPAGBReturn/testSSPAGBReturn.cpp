// SPDX-License-Identifier: MIT
/// \file testSSPAGBReturn.cpp
/// \brief Source-only test. No mesh deposition, gas evolution or physical yield selection.
#include "AMReX_Print.H"
#include "particles/ssp_agb_increment.hpp"
#include "particles/ssp_agb_ledger.hpp"
#include "util/time_units.hpp"

#include <cmath>
#include <fstream>
#include <limits>

namespace
{
namespace disk = quokka::fixed_disk;
namespace ssp = quokka::ssp_response;
constexpr double start = 5. * quokka::Gyr_in_s;
constexpr double dt = quokka::Myr_in_s;
constexpr auto survival = "synthetic initial inventory includes all losses through 5 Gyr";

auto fixture() -> ssp::Table
{
	return {.model_id = "test-only",
		.covers = "AGB",
		.ages = {start, start + dt, start + 3 * dt},
		.metallicities = {0.014},
		.isotopes = {"C12", "N14"},
		.F_mass = {1. / 8, 3. / 16, 1. / 4},
		.F_iso = {2. / 128, 3. / 128, 5. / 128, 0., 1. / 256, 2. / 256},
		.provenance = "synthetic total ejecta per full birth mass"};
}

void checkSingleSource(ssp::View const &view)
{
	ssp::Release out;
	AMREX_ALWAYS_ASSERT(ssp::agbIncrement(view, start, start, 0.014, 32., 0., out).empty());
	AMREX_ALWAYS_ASSERT(out.mass == 0. && out.isotopes == std::vector<double>(2, 0.));
	AMREX_ALWAYS_ASSERT(ssp::agbIncrement(view, start, start + 2 * dt, 0.014, 32., 3., out).empty());
	AMREX_ALWAYS_ASSERT(out.mass == 3. && out.isotopes[0] == 0.5 && out.isotopes[1] == 0.1875);
	AMREX_ALWAYS_ASSERT(!ssp::agbIncrement(view, start, start + 2 * dt, 0.014, 32., 2.99, out).empty());
	AMREX_ALWAYS_ASSERT(!ssp::agbIncrement(view, start, start + dt, std::nextafter(0.014, 1.), 32., 30., out).empty());
	AMREX_ALWAYS_ASSERT(!ssp::agbIncrement(view, start + dt, start, 0.014, 32., 30., out).empty());
	AMREX_ALWAYS_ASSERT(!ssp::agbIncrement(view, start, start + dt, 0.014, std::numeric_limits<double>::quiet_NaN(), 30., out).empty());
	AMREX_ALWAYS_ASSERT(out.mass == 3. && out.isotopes[0] == 0.5 && out.isotopes[1] == 0.1875);
	const double tiny = std::nextafter(start, start + dt);
	AMREX_ALWAYS_ASSERT(ssp::agbIncrement(view, start, tiny, 0.014, 32., 30., out).empty());
	AMREX_ALWAYS_ASSERT(std::abs(out.mass / (2. * (tiny - start) / dt) - 1.) < 1.e-14);
}

void checkStep(disk::Population const &pop, disk::AGBLedger const &ledger, bool first)
{
	// By hand, the first step spans half the first segment. The second covers
	// the other half plus half of the next, twice as long, segment.
	for (std::size_t i = 0; i < pop.rows().size(); ++i) {
		const auto &row = pop.rows()[i];
		const auto r = ledger.lastRelease(i);
		const double birth = row[4];
		AMREX_ALWAYS_ASSERT(std::abs(r.mass / birth - (first ? 1. / 32 : 1. / 16)) < 1.e-15);
		AMREX_ALWAYS_ASSERT(std::abs(r.isotopes[0] / birth - (first ? 1. / 256 : 3. / 256)) < 1.e-15);
		AMREX_ALWAYS_ASSERT(std::abs(r.isotopes[1] / birth - (first ? 1. / 512 : 2. / 512)) < 1.e-15);
		AMREX_ALWAYS_ASSERT(std::abs((row[3] - ledger.remaining(i)) / birth - (first ? 1. / 32 : 3. / 32)) < 1.e-15);
	}
}

// One source per group. The two ages fall on opposite sides of the change in slope.
void checkGroups(disk::Population const &pop, ssp::DeviceTable const &table)
{
	AMREX_ALWAYS_ASSERT(pop.groupCount() == 2 && pop.rows().size() == 2);
	disk::AGBLedger ledger(pop, table);
	const auto &names = table.table().isotopes;
	constexpr auto prior = "synthetic survival through each initial age";
	AMREX_ALWAYS_ASSERT(ledger.initialize(names, prior, 0.).empty());
	AMREX_ALWAYS_ASSERT(ledger.advance(0., dt).empty());
	for (std::size_t i = 0; i < 2; ++i) {
		const double h = i == 0 ? 400. : 225.;
		const double fraction = 0.5 * (300. / std::hypot(300., h) + 500. / std::hypot(500., h));
		const double current = 200. * 200. * C::M_solar * (i == 0 ? 0.25 : 0.75) * fraction;
		const double birth = current / (i == 0 ? 0.8 : 0.6);
		const double returned = i == 0 ? 1. / 16 : 1. / 32;
		AMREX_ALWAYS_ASSERT(pop.groupIndex(i) == i && std::abs(pop.rows()[i][4] / birth - 1.) < 1.e-13);
		AMREX_ALWAYS_ASSERT(std::abs(ledger.lastRelease(i).mass / birth - returned) < 1.e-13);
		AMREX_ALWAYS_ASSERT(std::abs(ledger.remaining(i) / birth - (current / birth - returned)) < 1.e-13);
	}
	disk::AGBLedger restored(pop, table);
	const auto saved = YAML::Load(YAML::Dump(ledger.checkpoint()));
	AMREX_ALWAYS_ASSERT(restored.initialize(names, prior, dt, &saved).empty());
	// Only the older group exceeds coverage. Neither group may advance.
	AMREX_ALWAYS_ASSERT(!restored.advance(dt, 3. * dt).empty());
	AMREX_ALWAYS_ASSERT(YAML::Dump(restored.checkpoint()) == YAML::Dump(saved));
}

void checkFailures(disk::Population const &pop, ssp::DeviceTable const &table, disk::AGBLedger &ledger)
{
	const auto before = YAML::Dump(ledger.checkpoint());
	const bool hadInterval = ledger.hasInterval();
	const bool fault = amrex::ParallelDescriptor::MyProc() == amrex::ParallelDescriptor::NProcs() - 1;
	AMREX_ALWAYS_ASSERT(!ledger.advance(0., dt).empty());
	AMREX_ALWAYS_ASSERT(!ledger.advance(dt / 2, 4 * dt).empty());
	AMREX_ALWAYS_ASSERT(!ledger.advance(dt / 2, fault ? dt / 2 : dt).empty());
	if (amrex::ParallelDescriptor::NProcs() > 1) {
		AMREX_ALWAYS_ASSERT(!ledger.advance(dt / 2, fault ? dt : 2. * dt).empty());
	}
	AMREX_ALWAYS_ASSERT(before == YAML::Dump(ledger.checkpoint()));
	disk::AGBLedger candidate(pop, table);
	auto node = ledger.checkpoint();
	const auto &layout = table.table().isotopes;
	AMREX_ALWAYS_ASSERT(!candidate.initialize({"N14", "C12"}, survival, dt / 2, &node).empty());
	AMREX_ALWAYS_ASSERT(!candidate.initialize(layout, "different", dt / 2, &node).empty());
	AMREX_ALWAYS_ASSERT(!candidate.initialize(layout, survival, dt, &node).empty());
	if (fault) {
		node["mass_fraction"] = 0.;
	}
	AMREX_ALWAYS_ASSERT(!candidate.initialize(layout, survival, dt / 2, &node).empty());
	node = ledger.checkpoint();
	auto altered = fixture();
	if (amrex::ParallelDescriptor::NProcs() > 1) {
		if (fault) {
			altered.F_mass.back() = 0.3;
		}
		const ssp::DeviceTable different(altered);
		disk::AGBLedger inconsistent(pop, different);
		AMREX_ALWAYS_ASSERT(!inconsistent.initialize(layout, survival, 0.).empty());
	}
	altered.provenance += " modified";
	const ssp::DeviceTable changed(altered);
	disk::AGBLedger other(pop, changed);
	AMREX_ALWAYS_ASSERT(!other.initialize(layout, survival, dt / 2, &node).empty());
	altered.F_mass.back() = 0.875;
	const ssp::DeviceTable excessive(altered);
	disk::AGBLedger tooMuch(pop, excessive);
	AMREX_ALWAYS_ASSERT(!tooMuch.initialize(layout, survival, 0.).empty());
	AMREX_ALWAYS_ASSERT(candidate.initialize(layout, survival, dt / 2, &node).empty());
	AMREX_ALWAYS_ASSERT(ledger.hasInterval() == hadInterval && !candidate.hasInterval());
	if (hadInterval) {
		checkStep(pop, ledger, true);
	}
}
} // namespace

auto problem_main() -> int
{
	quokka::registerTimeUnitConstants();
	int restart = 0;
	amrex::ParmParse("test").query("restart", restart);
	amrex::Vector<std::string> layout;
	amrex::ParmParse("old_agb").getarr("isotopes", layout);
	const ssp::DeviceTable table(fixture());
	checkSingleSource(table.hostView());
	constexpr auto file = "fixed_agb.yaml";
	YAML::Node metadata = restart != 0 ? YAML::LoadFile(file) : YAML::Node(YAML::NodeType::Map);
	const amrex::RealBox bounds({0., 0., -300. * C::parsec}, {200. * C::parsec, 200. * C::parsec, 500. * C::parsec});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 63}), bounds, 0, {1, 1, 1});
	disk::Population pop;
	pop.initialize(geom, metadata, restart != 0);
	int groups = 0;
	amrex::ParmParse("test").query("groups", groups);
	if (groups != 0) {
		checkGroups(pop, table);
		return 0;
	}
	AMREX_ALWAYS_ASSERT(pop.rows().size() == 703);
	disk::AGBLedger ledger(pop, table);
	auto saved = metadata["old_agb"];
	const auto error = ledger.initialize(layout, survival, restart != 0 ? dt / 2 : 0., restart != 0 ? &saved : nullptr);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error.c_str());
	AMREX_ALWAYS_ASSERT(!ledger.hasInterval());
	for (std::size_t i = 0; i < pop.rows().size(); ++i) {
		const auto &row = pop.rows()[i];
		const double spent = restart != 0 ? row[4] / 32. : 0.;
		AMREX_ALWAYS_ASSERT(ledger.remaining(i) == row[3] - spent);
	}
	if (restart == 0) {
		AMREX_ALWAYS_ASSERT(ledger.advance(0., dt / 2).empty());
		checkStep(pop, ledger, true);
		metadata["old_agb"] = ledger.checkpoint();
		if (amrex::ParallelDescriptor::IOProcessor()) {
			std::ofstream stream(file);
			stream << metadata << '\n';
			stream.close();
			AMREX_ALWAYS_ASSERT(stream.good());
		}
	}
	checkFailures(pop, table, ledger);
	AMREX_ALWAYS_ASSERT(ledger.advance(dt / 2, 2 * dt).empty());
	checkStep(pop, ledger, false);
	disk::AGBLedger single(pop, table);
	AMREX_ALWAYS_ASSERT(single.initialize(layout, survival, 0.).empty());
	AMREX_ALWAYS_ASSERT(single.advance(0., 2 * dt).empty());
	AMREX_ALWAYS_ASSERT(YAML::Dump(single.checkpoint()) == YAML::Dump(ledger.checkpoint()));
	amrex::Print() << "AGB source checks passed for " << pop.rows().size() << " sources\n";
	return 0;
}
