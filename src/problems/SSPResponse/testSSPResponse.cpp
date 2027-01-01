// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testSSPResponse.cpp
/// \brief Cumulative ejecta and interval returns on an irregular age grid.

#include <cmath>
#include <format>
#include <limits>
#include <string>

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

constexpr double gyr_s = 3.15576e16;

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

void checkIsotopeBudget()
{
	// The isotopes account for all returned mass at both nodes. Subtracting the rounded
	// columns separately overestimates the 3e-6 mass increment by about 9e-12 in relative terms.
	ssp::Table table{.model_id = "complete",
			 .covers = "unit test",
			 .ages = {10. * gyr_s, 11. * gyr_s},
			 .metallicities = {0.014},
			 .isotopes = {"H1", "He4", "C12"},
			 .F_mass = {0.315697, 0.315700},
			 .F_iso = {0.219999, 0.220000, 0.089999, 0.090000, 0.005699, 0.005700},
			 .provenance = "synthetic"};
	AMREX_ALWAYS_ASSERT(ssp::validate(table).empty());

	// Both node totals still fit, but the increment now exceeds the allowed roundoff.
	table.F_iso[0] -= 5.e-13;
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());
}

void checkResponse()
{
	static_assert(gyr_s == quokka::Gyr_in_s);
	auto table = syntheticTable();
	const ssp::DeviceTable owner(table);
	const auto h = owner.hostView();
	constexpr double z = 0.015;
	AMREX_ALWAYS_ASSERT(h.mass(8. * gyr_s, 0.02) == 0.38);
	AMREX_ALWAYS_ASSERT(h.iso(1, 3. * gyr_s, z) == 0.);
	AMREX_ALWAYS_ASSERT(!h.inDomain(0., z) && !h.inDomain(gyr_s, 0.03));

	// Half a Gyr on the first segment, then a full Gyr on the second.
	constexpr double a = 1.5 * gyr_s;
	constexpr double b = 3. * gyr_s;
	AMREX_ALWAYS_ASSERT(std::abs(h.mass(a, z) - 0.285) < 1.e-15);
	AMREX_ALWAYS_ASSERT(std::abs(h.massIncrement(a, b, z) - 0.0425) < 1.e-15);
	AMREX_ALWAYS_ASSERT(std::abs(h.isoIncrement(0, a, b, z) - 0.0011) < 1.e-17);
	AMREX_ALWAYS_ASSERT(h.massIncrement(b, b, z) == 0.);

	// Eight seconds at 2 Gyr is one double-precision spacing. Subtracting cumulative values loses this release.
	constexpr double expected = 0.015 * 8. / gyr_s;
	AMREX_ALWAYS_ASSERT(std::abs(h.massIncrement(2. * gyr_s, 2. * gyr_s + 8., 0.01) / expected - 1.) < 1.e-14);
	const auto v = owner.view();
	amrex::Gpu::DeviceScalar<int> result(0);
	auto *ok = result.dataPtr();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) {
		if (std::abs(v.massIncrement(a, b, z) - 0.0425) < 1.e-15 && std::abs(v.isoIncrement(0, a, b, z) - 0.0011) < 1.e-17) {
			*ok = 1;
		}
	});
	AMREX_ALWAYS_ASSERT(result.dataValue() == 1);

	// The final isotope increment exceeds the mass increment even though the node totals fit.
	table.F_iso[3] = 0.02;
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());
	table.F_iso[3] = 0.4;
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());
	table = syntheticTable();
	table.F_iso[0] = -0.01;
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());
	table = syntheticTable();
	table.isotopes[1] = "C12";
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());
	table = syntheticTable();
	table.ages[1] = table.ages[0];
	AMREX_ALWAYS_ASSERT(!ssp::validate(table).empty());

	const auto identity = ssp::hash(owner.table());
	table = syntheticTable();
	table.F_mass[0] = 0.24;
	AMREX_ALWAYS_ASSERT(ssp::hash(table) != identity);
	const ssp::DeviceTable single({.model_id = "single",
				       .covers = "test",
				       .ages = {0., gyr_s},
				       .metallicities = {z},
				       .isotopes = {"C12"},
				       .F_mass = {0., .4},
				       .F_iso = {0., .01},
				       .provenance = "synthetic"});
	AMREX_ALWAYS_ASSERT(single.hostView().inDomain(0., z) && !single.hostView().inDomain(0., 0.01));
	AMREX_ALWAYS_ASSERT(single.hostView().isoIncrement(0, 0., gyr_s, z) == .01);
}

constexpr const char *test_tag = "SSPResponse test";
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
	// Never reached: the constructor ends the run. The tests forbid this line.
	amrex::AllPrint() << std::format("[{}] AFTER REJECTED CONSTRUCTOR on rank {}\n", test_tag, me);
}
} // namespace ssp_response_test

auto problem_main() -> int
{
	using ssp_response_test::test_tag;
	const amrex::ParmParse pp("problem");
	std::string mode;
	pp.get("mode", mode);
	// The FP traps of this process as set by amrex.fpe_trap_* (the CTest cases with traps require this line).
	const amrex::FPExcept fpx = amrex::getFPExcept();
	amrex::Print() << std::format("[{}] FP traps: invalid {} zero {} overflow {}\n", test_tag, amrex::any(fpx & amrex::FPExcept::invalid) ? 1 : 0,
				      amrex::any(fpx & amrex::FPExcept::zero) ? 1 : 0, amrex::any(fpx & amrex::FPExcept::overflow) ? 1 : 0);
	if (mode == "synthetic") {
		ssp_response_test::checkIsotopeBudget();
		ssp_response_test::checkResponse();
	} else if (mode == "reject") {
		std::string which;
		int reject_rank = -1;
		pp.get("reject", which);
		pp.query("reject_rank", reject_rank);
		ssp_response_test::runRejection(which, reject_rank);
	} else {
		quokka::ssp_response::fail(std::format("problem.mode = \"{}\" must be synthetic or reject", mode));
	}
	amrex::Print() << "SSP response checks passed\n";
	return 0;
}
