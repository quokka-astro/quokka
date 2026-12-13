// SPDX-License-Identifier: MIT
/// \file testFixedAGBDeposit.cpp
/// \brief Deposition with periodic xy and periodic or open z. No hydro advance, cooling, gravity or other feedback.
/// The response is an artificial fixture unless old_agb.table names an external K16 file (particles/fixed_agb_k16.hpp).
/// The population, the gas and the wind are artificial test values in both cases.
#include "AMReX_VisMF.H"
#include "QuokkaSimulation.hpp"
#include "particles/fixed_agb_k16.hpp"
#include "particles/fixed_agb_schedule.hpp"
#include "particles/fixed_agb_transfer.hpp"
#include "util/time_units.hpp"

#include <cmath>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>

struct DepositProblem {};
template <> struct Physics_Traits<DepositProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numPassiveScalars = 11;
};
namespace
{
using DiskHydro = HydroSystem<DepositProblem>;
namespace disk = quokka::fixed_disk;
using Transfer = disk::AGBTransfer<DepositProblem>;
constexpr double dt = quokka::Myr_in_s;
constexpr double start = 5. * quokka::Gyr_in_s;
constexpr std::array<double, 4> wind{2.e5, -3.e5, 4.e5, 1.e12}; // test values, CGS

void save(YAML::Node meta, Transfer const &transfer, std::string const &path)
{
	if (amrex::ParallelDescriptor::IOProcessor()) {
		meta["transfer"] = transfer.checkpoint();
		std::ofstream stream(path);
		stream << meta << '\n';
		stream.close();
		AMREX_ALWAYS_ASSERT(stream.good());
	}
}

// A source at the cell centre has W(1 cell)/W(0) = (1 - 1/2)^4 (1 + 4/2) = 3/16.
// Exercise the overdraw path with the same kernel and check that it has no side effects.
void checkKernel()
{
	amrex::Gpu::DeviceScalar<int> result(0);
	auto *ok = result.dataPtr();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) {
		disk::Particles::ParticleType p{};
		for (int d = 0; d < 3; ++d) {
			p.pos(d) = 2.5;
		}
		const amrex::GpuArray<double, 3> lo{0., 0., 0.};
		const amrex::GpuArray<double, 3> inv{1., 1., 1.};
		amrex::GpuArray<double, 125> cells{};
		const amrex::Array4<double> scratch(cells.data(), amrex::Dim3{.x = 0, .y = 0, .z = 0}, amrex::Dim3{.x = 5, .y = 5, .z = 5}, 1);
		const double q = 0x1p-40;
		const double amount = 1.;
		double debit = -1.;
		p.rdata(disk::currentMass) = 0.25;
		if (disk::depositAGB(p, lo, inv, scratch, &amount, &q, 1, &debit) || debit != -1. || p.rdata(disk::currentMass) != 0.25) {
			return;
		}
		for (const double m : cells) {
			if (m != 0.) {
				return;
			}
		}
		p.rdata(disk::currentMass) = 2.;
		if (!disk::depositAGB(p, lo, inv, scratch, &amount, &q, 1, &debit)) {
			return;
		}
		double sum = 0.;
		for (const double m : cells) {
			sum += m;
		}
		if (sum == debit && std::abs(q * sum - 1.) < 64. * q && scratch(2, 2, 2, 0) > 0. &&
		    std::abs(scratch(1, 2, 2, 0) - 3. * scratch(2, 2, 2, 0) / 16.) <= 1. && scratch(0, 2, 2, 0) == 0.) {
			*ok = 1;
		}
	});
	AMREX_ALWAYS_ASSERT(result.dataValue() == 1);
}

void checkRejection(Transfer &transfer, disk::Particles &pc, amrex::MultiFab &state, disk::Population const &pop)
{
	// Invalidate the gas on one rank after the mass stencil has been constructed.
	amrex::MultiFab invalid(state.boxArray(), state.DistributionMap(), state.nComp(), 0);
	amrex::MultiFab::Copy(invalid, state, 0, 0, state.nComp(), 0);
	// A narrow disk can leave whole ranks untouched. Inject the fault on one
	// rank that received ejecta from these fixed sources in the first step.
	const int rank = amrex::ParallelDescriptor::MyProc();
	int owner = state.max(DiskHydro::nvar_ - 1, 0, true) > 0. ? rank : -1;
	amrex::ParallelDescriptor::ReduceIntMax(owner);
	AMREX_ALWAYS_ASSERT(owner >= 0);
	const bool fault = rank == owner;
	if (fault) {
		invalid.setVal(-1., DiskHydro::density_index, 1, 0);
	}
	const auto snapshot = transfer.checkpoint();
	const auto error = transfer.advance(pc, invalid, dt, 2. * dt);
	AMREX_ALWAYS_ASSERT(error == "invalid gas after AGB return");
	AMREX_ALWAYS_ASSERT(YAML::Dump(snapshot) == YAML::Dump(transfer.checkpoint()));
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(pc, pop, snapshot["remaining_g"].as<std::vector<double>>()));
	if (fault) {
		AMREX_ALWAYS_ASSERT(invalid.min(0, 0, true) == -1. && invalid.max(0, 0, true) == -1.);
		amrex::MultiFab::Copy(invalid, state, 0, 0, 1, 0);
	}
	amrex::MultiFab::Subtract(invalid, state, 0, 0, state.nComp(), 0);
	for (int c = 0; c < state.nComp(); ++c) {
		AMREX_ALWAYS_ASSERT(invalid.norm0(c) == 0.);
	}
}

// Reject initialization errors unconditionally: a failed assertion can return on some MPI stacks, and a run
// must never continue with a rejected table or with the fixture in its place.
void require(bool ok, std::string const &what)
{
	if (!ok) {
		quokka::ssp_response::fail("FixedAGBDeposit: " + what);
	}
}

auto copyOf(amrex::MultiFab const &state) -> amrex::MultiFab
{
	amrex::MultiFab copy(state.boxArray(), state.DistributionMap(), state.nComp(), 0);
	amrex::MultiFab::Copy(copy, state, 0, 0, state.nComp(), 0);
	return copy;
}

auto sameGas(amrex::MultiFab const &a, amrex::MultiFab const &b) -> bool
{
	auto diff = copyOf(a);
	amrex::MultiFab::Subtract(diff, b, 0, 0, a.nComp(), 0);
	for (int c = 0; c < a.nComp(); ++c) {
		if (diff.norm0(c) != 0.) {
			return false;
		}
	}
	return true;
}

// Set the density to 2^60 times the total birth mass divided by one cell volume. Every increment then rounds away, rho + dm == rho,
// and AGBTransfer itself rejects the step as unresolved. All other fields are those of the gas.
auto denseCopy(amrex::MultiFab const &state, disk::Population const &pop, double volume) -> amrex::MultiFab
{
	double birth = 0.;
	for (auto const &row : pop.rows()) {
		birth += row[4];
	}
	auto dense = copyOf(state);
	dense.setVal(std::ldexp(birth / volume, 60), DiskHydro::density_index, 1, 0);
	return dense;
}

// Start from the ordinary deposit fixture at dt. Force two unresolved attempts on a dense copy,
// then settle the entire interval on the original mesh. The existing end-state oracle still applies.
void checkSchedule(Transfer &transfer, disk::Particles &pc, amrex::MultiFab &state, disk::Population const &pop, double volume)
{
	using Schedule = disk::AGBSchedule;
	constexpr double rejected = 1.75 * dt;
	constexpr double later = 1.875 * dt;
	constexpr double cap = 2. * dt - rejected;
	const auto before = transfer.checkpoint();
	const auto gas = copyOf(state);
	auto dense = denseCopy(state, pop, volume);
	const auto denseGas = copyOf(dense);
	const auto unchanged = [&]() {
		require(YAML::Dump(before) == YAML::Dump(transfer.checkpoint()), "changed AGB ledger");
		require(sameGas(dense, denseGas) && sameGas(state, gas), "changed gas before AGB commit");
		require(disk::detail::validParticles(pc, pop, before["remaining_g"].as<std::vector<double>>()), "changed AGB inventory");
	};

	Schedule strict;
	require(strict.initialize(dt, dt, 0.).empty(), "strict schedule");
	require(strict.advance(transfer, pc, dense, dt, rejected, false) == disk::agb_unresolved_error && !strict.pending(), "zero cap deferred");
	unchanged();
	for (const double limit : {std::nextafter(cap, 0.), cap}) {
		Schedule schedule;
		require(schedule.initialize(dt, dt, limit).empty(), "fresh AGB schedule");
		require(schedule.advance(transfer, pc, dense, dt, rejected, false).empty() && schedule.pending(), "first deferral");
		require(schedule.advance(transfer, pc, dense, rejected, later, false).empty() && schedule.committed() == dt, "second deferral");
		unchanged();

		const auto record = YAML::Load(YAML::Dump(schedule.checkpoint()));
		require(record["first_reject_s"].as<double>() == rejected, "first rejection time moved");
		auto changed = YAML::Clone(record);
		changed["first_reject_s"] = later;
		Schedule restored;
		require(!restored.initialize(later, dt, limit, &changed).empty(), "accepted altered rejection time");
		require(!restored.initialize(later, dt, limit).empty(), "accepted missing schedule");
		require(!restored.initialize(later, dt, 2. * limit, &record).empty(), "accepted changed cap");
		require(restored.initialize(later, dt, limit, &record).empty() && restored.pending(), "pending restart");
		if (limit < cap) {
			require(restored.advance(transfer, pc, state, later, 2. * dt, false) == "AGB deferral exceeds the cap", "late AGB return");
		} else {
			require(restored.advance(transfer, pc, dense, later, 2. * dt, true) == "unsettled AGB return at the final step",
				"dropped final AGB return");
			if (amrex::ParallelDescriptor::NProcs() > 1) {
				const bool final = amrex::ParallelDescriptor::IOProcessor();
				require(!restored.advance(transfer, pc, state, later, 2. * dt, final).empty(), "accepted inconsistent ranks");
			}
		}
		require(YAML::Dump(record) == YAML::Dump(restored.checkpoint()), "changed schedule on failure");
		unchanged();
		if (limit == cap) {
			require(restored.advance(transfer, pc, state, later, 2. * dt, true).empty() && !restored.pending() && restored.committed() == 2. * dt,
				"failed to settle at the cap");
			const auto settled = YAML::Load(YAML::Dump(restored.checkpoint()));
			Schedule next;
			require(next.initialize(2. * dt, 2. * dt, limit, &settled).empty() && !next.pending(), "settled restart");
		}
	}
}

// Read the external table named by old_agb.table. The contents are pinned and the isotopes are chosen by name:
// any other text and any duplicate or unknown name must be rejected and must leave the caller's table alone.
auto loadK16(std::string const &path, std::vector<std::string> const &layout) -> quokka::ssp_response::Table
{
	using quokka::ssp_response::hash;
	require(layout.size() == 2, "this driver needs exactly two isotope slots");
	quokka::ssp_response::Table table;
	const auto error = disk::readK16(path, layout, table);
	require(error.empty(), error);
	require(table.ages.front() == 300. * quokka::Myr_in_s && table.ages.back() == 12185. * quokka::Myr_in_s && table.F_mass.front() == 0. &&
		    table.isotopes == layout && table.metallicities == std::vector<double>{disk::k16_metallicity},
		"unexpected domain or layout of the table");
	std::ifstream stream(path, std::ios::binary);
	const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
	const auto rejects = [&](std::string const &changed, std::vector<std::string> const &names) {
		auto probe = table;
		return !disk::k16Table(changed, names, probe).empty() && hash(probe) == hash(table);
	};
	require(text.size() == disk::k16_bytes, "could not reread the complete K16 table");
	auto digit = text; // one digit of the last number
	digit[digit.size() - 2] = digit[digit.size() - 2] == '1' ? '2' : '1';
	require(rejects(digit, layout) && rejects(text.substr(0, text.size() - 1), layout) && rejects(text + "\n", layout) && rejects("", layout),
		"contents other than the pinned file were accepted");
	require(rejects(text, {layout[0], layout[0]}) && rejects(text, {"C12", "c12"}) && rejects(text, {"C12", "Fe999"}) && rejects(text, {"C12", ""}) &&
		    rejects(text, {"C12", "returned_Msun"}) && rejects(text, {"C12", "lifetime_yr"}),
		"a duplicate or unknown isotope was accepted");
	quokka::ssp_response::Table probe;

	// The order of the layout is the order of the table, and it is part of the identity.
	const std::vector<std::string> reversed(layout.rbegin(), layout.rend());
	const auto nA = static_cast<std::ptrdiff_t>(table.ages.size());
	require(disk::k16Table(text, reversed, probe).empty() && hash(probe) != hash(table) && probe.F_mass == table.F_mass &&
		    std::equal(probe.F_iso.begin(), probe.F_iso.begin() + nA, table.F_iso.begin() + nA) &&
		    std::equal(probe.F_iso.begin() + nA, probe.F_iso.end(), table.F_iso.begin()),
		"the reversed layout does not reverse the isotope columns");
	return table;
}

// Sum the two exterior contributions for each field. These are parts of the injection
// stencil, not fluxes of gas through the faces.
auto outside(YAML::Node const &snapshot, bool openZ) -> std::array<double, 3>
{
	require(snapshot["outside_g"].IsDefined() == openZ, "unexpected outside ledger");
	if (!openZ) {
		return {};
	}
	const auto m = snapshot["outside_g"].as<std::array<double, 6>>();
	for (const int b : {0, 3}) {
		require(m[b] >= 0. && m[b + 1] >= 0. && m[b + 2] >= 0. && m[b + 1] + m[b + 2] <= m[b] * (1. + quokka::ssp_response::isotope_budget_rtol),
			"invalid exterior budget");
	}
	return {m[0] + m[3], m[1] + m[4], m[2] + m[5]};
}

// Mass on the mesh in component `comp` [g] against `expected` [g]: nothing where nothing is expected.
void checkMesh(amrex::MultiFab const &state, int comp, double volume, double expected, std::string const &what)
{
	const double mass = state.sum(comp) * volume;
	require(expected > 0. ? std::abs(mass / expected - 1.) < 1.e-10 : mass == 0.,
		std::format("{}: {:.17g} g on the mesh, {:.17g} g expected", what, mass, expected));
}

// In the periodic two-group fixture, one Myr spans different table segments.
// Check that the mixture retains both compositions and each parent pays its own debit.
void checkGroups(Transfer &transfer, disk::Particles &pc, amrex::MultiFab &state, disk::Population const &pop, double volume)
{
	AMREX_ALWAYS_ASSERT(pop.groupCount() == 2 && pop.rows().size() == 2);
	const double a = pop.rows()[0][4];
	const double b = pop.rows()[1][4];
	const double mass = a / 32. + b / 16.;
	const auto integrated = [&](int c) { return state.sum(c) * volume; };
	const double initialMass = integrated(DiskHydro::density_index);
	const double energy = integrated(DiskHydro::energy_index);
	const std::array momentum{integrated(DiskHydro::x1Momentum_index), integrated(DiskHydro::x2Momentum_index), integrated(DiskHydro::x3Momentum_index)};
	AMREX_ALWAYS_ASSERT(transfer.advance(pc, state, 0., dt).empty());
	const auto remaining = transfer.checkpoint()["remaining_g"].as<std::vector<double>>();
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(pc, pop, remaining));
	AMREX_ALWAYS_ASSERT(std::abs((pop.rows()[0][3] - remaining[0]) / a - 1. / 32.) < 1.e-11);
	AMREX_ALWAYS_ASSERT(std::abs((pop.rows()[1][3] - remaining[1]) / b - 1. / 16.) < 1.e-11);
	checkMesh(state, DiskHydro::nvar_ - 1, volume, mass, "old AGB mass tracer");
	for (const int offset : {0, 6, 8}) {
		checkMesh(state, DiskHydro::scalar0_index + offset, volume, (a + 3. * b) / 256., "C12");
		checkMesh(state, DiskHydro::scalar0_index + offset + 1, volume, (a + 2. * b) / 512., "N14");
	}
	double specific = wind[3];
	for (int d = 0; d < 3; ++d) {
		specific += 0.5 * wind[d] * wind[d];
		const double change = integrated(DiskHydro::x1Momentum_index + d) - momentum[d];
		AMREX_ALWAYS_ASSERT(std::abs(change / (mass * wind[d]) - 1.) < 1.e-9);
	}
	AMREX_ALWAYS_ASSERT(std::abs((integrated(DiskHydro::density_index) - initialMass) / mass - 1.) < 1.e-9);
	AMREX_ALWAYS_ASSERT(std::abs((integrated(DiskHydro::energy_index) - energy) / (mass * specific) - 1.) < 1.e-9);
}

// Real table, after the three intervals (0, dt/2], (dt/2, dt], (dt, 2 dt]: the debit of every source, the model
// ledger and the masses on the mesh must be the increments of the table from the initial age.
void checkK16(disk::Population const &pop, quokka::ssp_response::DeviceTable const &table, YAML::Node const &final, amrex::MultiFab const &state, double volume,
	      std::array<double, 3> const &lost)
{
	const auto view = table.hostView();
	auto const &c = pop.config();
	auto const &rows = pop.rows();
	const auto mass = final["remaining_g"].as<std::vector<double>>();
	const double fm = view.massIncrement(c.age, c.age + 2 * dt, c.metallicity);
	const std::vector<double> fi{view.isoIncrement(0, c.age, c.age + 2 * dt, c.metallicity), view.isoIncrement(1, c.age, c.age + 2 * dt, c.metallicity)};
	require(final["model"]["mass_fraction"].as<double>() == fm && final["model"]["isotope_fractions"].as<std::vector<double>>() == fi,
		"the model ledger differs from the table");
	double birthMax = 0.;
	double birthSum = 0.;
	for (auto const &row : rows) {
		birthMax = std::max(birthMax, row[4]);
		birthSum += row[4];
	}
	// A source deposits within 62.5 quanta of its release in every interval (fixed_agb_deposition.hpp); allow twice
	// that, and the rounding of the balance.
	double quanta = 0.;
	for (const auto &[begin, end] : {std::pair{0., dt / 2}, std::pair{dt / 2, dt}, std::pair{dt, 2 * dt}}) {
		quanta += disk::agbQuantum(birthMax * view.massIncrement(c.age + begin, c.age + end, c.metallicity), rows.size());
	}
	double total = 0.;
	double worst = 0.;
	double inventory = 0.;
	for (std::size_t i = 0; i < mass.size(); ++i) {
		inventory += rows[i][3];
		const double debit = rows[i][3] - mass[i];
		const double expected = rows[i][4] * fm;
		const double error = std::abs(debit - expected);
		require(error <= 125. * quanta + 4. * std::numeric_limits<double>::epsilon() * rows[i][3],
			std::format("source {}: debit {:.17g} g, table {:.17g} g", i, debit, expected));
		worst = std::max(worst, error / expected);
		total += debit;
	}
	// Every interval subtracts a small debit from a large balance, which rounds to the spacing of the balance: the
	// loss of the inventory equals the grid plus exterior mass only within that accumulated absolute roundoff.
	const double tracer = state.sum(DiskHydro::nvar_ - 1) * volume + lost[0];
	const double roundoff = 4. * std::numeric_limits<double>::epsilon() * inventory;
	require(fm > 0. && std::abs(tracer - total) <= roundoff + 1.e-12 * total,
		std::format("the combined tracer {:.17g} g differs from the inventory loss {:.17g} g by more than {:.3e} g", tracer, total,
			    roundoff + 1.e-12 * total));
	checkMesh(state, DiskHydro::nvar_ - 1, volume, birthSum * fm - lost[0], "returned mass");
	for (int i = 0; i < 2; ++i) {
		for (const int offset : {0, 6, 8}) {
			checkMesh(state, DiskHydro::scalar0_index + offset + i, volume, birthSum * fi[i] - lost[1 + i], table.table().isotopes[i]);
		}
	}
	for (int comp = DiskHydro::scalar0_index + 2; comp < DiskHydro::scalar0_index + 6; ++comp) {
		require(state.min(comp) == 1.e-28 && state.max(comp) == 1.e-28, "a scalar of another channel changed");
	}
	amrex::Print() << std::format("K16 table {} hash {} layout {} {}: age {:.17g} s, returned fraction {:.17g}, isotope fractions {:.17g} {:.17g}\n",
				      table.table().model_id, quokka::ssp_response::hash(table.table()), table.table().isotopes[0], table.table().isotopes[1],
				      c.age, fm, fi[0], fi[1])
		       << std::format("K16 inventory loss {:.17g} g of birth mass {:.17g} g: relative to the table {:.3e}, largest of a source {:.3e}; "
				      "combined tracer relative to the table {:.3e}, combined tracer minus inventory loss {:.3e} g (bound {:.3e} g)\n",
				      total, birthSum, total / (birthSum * fm) - 1., worst, tracer / (birthSum * fm) - 1., tracer - total,
				      roundoff + 1.e-12 * total);
}
} // namespace

auto problem_main() -> int
{
	quokka::registerTimeUnitConstants();
	checkKernel();
	bool restart = false;
	bool dump = false;
	bool openZ = false;
	amrex::ParmParse("test").query("open_z", openZ);
	amrex::ParmParse("test").query("restart", restart);
	amrex::ParmParse("test").query("dump", dump);
	amrex::Vector<std::string> layout;
	amrex::ParmParse("old_agb").getarr("isotopes", layout);
	// Opt-in real response. A path that is given is used or the run ends; it never falls back to the fixture.
	std::string path;
	const bool real = amrex::ParmParse("old_agb").query("table", path) != 0;
	const amrex::RealBox bounds({0., 0., -300. * C::parsec}, {200. * C::parsec, 200. * C::parsec, 500. * C::parsec});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 63}), bounds, 0, {1, 1, openZ ? 0 : 1});
	amrex::BoxArray grids(geom.Domain());
	grids.maxSize(8);
	const amrex::DistributionMapping dm(grids);
	constexpr auto file = "source.yaml";
	YAML::Node meta = restart ? YAML::LoadFile(file) : YAML::Node(YAML::NodeType::Map);
	disk::Population pop;
	pop.initialize(geom, meta, restart);
	auto pc = pop.distribute(geom, dm, grids);
	AMREX_ALWAYS_ASSERT(pc != nullptr);
	const quokka::ssp_response::Table fixture{.model_id = "test-only",
						  .covers = "AGB",
						  .ages = {start, start + dt / 2, start + dt, start + 2 * dt},
						  .metallicities = {0.014},
						  .isotopes = {"C12", "N14"},
						  .F_mass = {.125, .125, .15625, .21875},
						  .F_iso = {0., 0., 1. / 256, 4. / 256, 0., 0., 1. / 512, 3. / 512},
						  .provenance = "artificial deposition test"};
	const quokka::ssp_response::DeviceTable table(real ? loadK16(path, layout) : fixture);
	if (real) {
		// Check the full two-step window before writing any checkpoint.
		const auto &config = pop.config();
		require(config.age >= 300. * quokka::Myr_in_s && config.age <= 12180. * quokka::Myr_in_s &&
			    table.hostView().inDomain(config.age + 2. * dt, config.metallicity),
			"K16 requires an initial age of 300-12180 Myr, Z=0.014 and table coverage for both steps");
		// Readable identity of the response next to the ledger, which stores the same hash.
		const auto identity = quokka::ssp_response::hash(table.table());
		if (restart) {
			require(std::as_const(meta)["agb_response"]["table_hash"].as<std::uint64_t>(0) == identity,
				"the checkpoint was written with another table");
		} else {
			meta["agb_response"]["model_id"] = table.table().model_id;
			meta["agb_response"]["covers"] = table.table().covers;
			meta["agb_response"]["provenance"] = table.table().provenance;
			meta["agb_response"]["isotopes"] = table.table().isotopes;
			meta["agb_response"]["table_hash"] = identity;
		}
	}
	Transfer transfer(pop, table);
	const auto saved = meta["transfer"];
	const auto *const survival =
	    real ? "artificial test population: the surviving fraction is an input, not a result of the K16 table" : "synthetic previous losses";
	const auto error = transfer.initialize(*pc, layout, survival, wind, restart ? dt : 0., restart ? &saved : nullptr);
	require(error.empty(), error);
	const double volume = std::pow(geom.CellSize(0), 3);
	amrex::MultiFab state(grids, dm, DiskHydro::nvar_, 0);
	if (restart) {
		amrex::VisMF::Read(state, "mesh");
	} else {
		state.setVal(0.);
		state.setVal(1.e-24, 0, 1, 0);
		state.setVal(1.e-19, 1, 1, 0);
		state.setVal(1.005e-12, DiskHydro::energy_index, 1, 0);
		state.setVal(1.e-12, DiskHydro::internalEnergy_index, 1, 0);
		state.setVal(1.e-28, DiskHydro::scalar0_index + 2, 4, 0);
		int groups = 0;
		amrex::ParmParse("test").query("groups", groups);
		if (groups != 0) {
			checkGroups(transfer, *pc, state, pop, volume);
			return 0;
		}
		AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, 0., dt / 2).empty());
		if (real) { // the first half interval of a real table returns whatever the table says
			auto const &c = pop.config();
			double birth = 0.;
			for (auto const &row : pop.rows()) {
				birth += row[4];
			}
			checkMesh(state, DiskHydro::nvar_ - 1, volume,
				  birth * table.hostView().massIncrement(c.age, c.age + dt / 2, c.metallicity) - outside(transfer.checkpoint(), openZ)[0],
				  "first half interval");
		} else {
			AMREX_ALWAYS_ASSERT(state.sum(DiskHydro::nvar_ - 1) == 0.);
		}
		AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, dt / 2, dt).empty());
		save(meta, transfer, file);
		amrex::VisMF::Write(state, "mesh");
	}
	checkRejection(transfer, *pc, state, pop);
	bool schedule = false;
	amrex::ParmParse("test").query("schedule", schedule);
	if (schedule) {
		checkSchedule(transfer, *pc, state, pop, volume);
	} else {
		AMREX_ALWAYS_ASSERT(transfer.advance(*pc, state, dt, 2 * dt).empty());
	}
	const auto final = transfer.checkpoint();
	const auto mass = final["remaining_g"].as<std::vector<double>>();
	AMREX_ALWAYS_ASSERT(disk::detail::validParticles(*pc, pop, mass));
	const auto lost = outside(final, openZ);
	if (openZ && !real) {
		// The synthetic catalogue deliberately overlaps both faces.
		const auto edges = final["outside_g"].as<std::array<double, 6>>();
		require(edges[0] > 0. && edges[3] > 0., "expected both z edges to receive ejecta");
	}
	if (real) {
		checkK16(pop, table, final, state, volume, lost);
	} else {
		double total = 0.;
		for (std::size_t i = 0; i < mass.size(); ++i) {
			const double debit = pop.rows()[i][3] - mass[i];
			AMREX_ALWAYS_ASSERT(std::abs(debit / pop.rows()[i][4] - 3. / 32) < 1.e-11);
			total += debit;
		}
		AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::nvar_ - 1) * volume + lost[0]) / total - 1.) < 1.e-12);
		for (const int offset : {0, 6, 8}) {
			AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::scalar0_index + offset) * volume + lost[1]) / total - 1. / 6) < 1.e-11);
			AMREX_ALWAYS_ASSERT(std::abs((state.sum(DiskHydro::scalar0_index + offset + 1) * volume + lost[2]) / total - 1. / 16) < 1.e-11);
		}
	}
	if (dump) {
		save(meta, transfer, "final.yaml");
		amrex::VisMF::Write(state, "final");
	}
	amrex::Print() << "AGB deposition and debit checks passed for " << mass.size() << " sources\n";
	return 0;
}
