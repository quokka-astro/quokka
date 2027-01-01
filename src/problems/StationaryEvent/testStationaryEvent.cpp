// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testStationaryEvent.cpp
/// \brief Exercise a mixed list of prescribed events without evolving the gas.

#include "QuokkaSimulation.hpp"
#include "particles/particle_stationary_event.hpp"

#include <algorithm>
#include <utility>
#include <vector>

struct EventProblem {};
template <> struct Physics_Traits<EventProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
};

namespace
{
namespace se = quokka::stationary_event;
using Container = se::Container;

// Check both the payload and unique ownership, independently of the domain decomposition.
void check(Container const &pc, double end, std::vector<se::Event> const &expected)
{
	const auto local = se::localDue(pc, end);
	int count = static_cast<int>(local.size());
	amrex::ParallelDescriptor::ReduceIntSum(count);
	AMREX_ALWAYS_ASSERT(std::cmp_equal(count, expected.size()));
	for (auto const &e : expected) {
		int owners = static_cast<int>(std::ranges::count(local, e));
		amrex::ParallelDescriptor::ReduceIntSum(owners);
		AMREX_ALWAYS_ASSERT(owners == 1);
	}
}
} // namespace

auto problem_main() -> int
{
	using quokka::ParticleType;
	const amrex::RealBox bounds({0., 0., 0.}, {16., 16., 16.});
	const amrex::Geometry geom(amrex::Box({0, 0, 0}, {15, 15, 15}), bounds, 0, {1, 1, 0});
	amrex::BoxArray grids(geom.Domain());
	grids.maxSize(8);
	const amrex::DistributionMapping dm(grids);
	Container events({geom}, {dm}, {grids}, {});
	amrex::Vector<amrex::ParticleReal> times;
	amrex::ParmParse("events").getarr("times", times);
	AMREX_ALWAYS_ASSERT(times.size() == 2 && times[0] > 0. && times[1] > times[0]);
	const se::Event ia{.channel = se::Channel::SNIa,
			   .id = 7,
			   .source = 4,
			   .time = times[0],
			   .position = {1.5, 2.5, 1.5},
			   .mass = 2.,
			   .thermalEnergy = 10.,
			   .velocity = {2., 3., 4.}};
	const se::Event nsm{.channel = se::Channel::NSM,
			    .id = 7,
			    .source = 4,
			    .time = times[0],
			    .position = {13.5, 14.5, 12.5},
			    .mass = 0.25,
			    .thermalEnergy = 3.,
			    .velocity = {-2., -3., -4.}};
	auto later = ia;
	later.id = 8;
	later.time = times[1];
	AMREX_ALWAYS_ASSERT(!se::seed(events, {ia, ia}));
	auto invalid = nsm;
	invalid.position[2] = geom.ProbHi(2);
	AMREX_ALWAYS_ASSERT(!se::seed(events, {ia, invalid}));
	AMREX_ALWAYS_ASSERT(events.TotalNumberOfParticles() == 0);
	AMREX_ALWAYS_ASSERT(se::seed(events, {later, nsm, ia}));
	// Verify that each event lies in its owning rank's tile before any explicit redistribution.
	AMREX_ALWAYS_ASSERT(events.OK());
	check(events, times[1], {ia, nsm, later});
	AMREX_ALWAYS_ASSERT(!se::seed(events, {ia}));

	quokka::PhysicsParticleRegister<EventProblem> reg;
	reg.registerParticleType<ParticleType::StationaryEvent>(&events);
	auto *descriptor = reg.getParticleDescriptor(ParticleType::StationaryEvent);
	AMREX_ALWAYS_ASSERT(descriptor->getMassIndex() == -1 && descriptor->getEvolutionStageIndex() == -1);
	AMREX_ALWAYS_ASSERT(!reg.HasMassiveParticles() && !reg.HasFormationParticles());
	amrex::MultiFab rhs(grids, dm, 2, 1);
	amrex::MultiFab acc(grids, dm, 3, 1);
	amrex::MultiFab gas(grids, dm, HydroSystem<EventProblem>::nvar_, 0);
	rhs.setVal(0.);
	acc.setVal(2.);
	gas.setVal(3.);
	reg.depositMass({&rhs}, 0, 1.);
	AMREX_ALWAYS_ASSERT(rhs.norm0(0) == 0. && rhs.norm0(1) == 0. && reg.computeMaxParticleSpeed(0).value == 0.);
	const auto [count, speed] = reg.depositSN(gas, nullptr, 0, 0., times[1]);
	AMREX_ALWAYS_ASSERT(count == 0 && speed == 0.);
	for (int j = 0; j < gas.nComp(); ++j) {
		AMREX_ALWAYS_ASSERT(gas.min(j) == 3. && gas.max(j) == 3.);
	}
	reg.kickParticlesAtLevel(0, 1., acc);
	reg.driftParticlesAllLevels(1., 0);
	reg.redistribute(0);
	reg.printParticleStatistics();
	check(events, 0., {});
	check(events, times[0], {ia, nsm});
	// Discard the first proposal and try the same interval again.
	check(events, times[0], {ia, nsm});
	se::retire(events, times[0]);
	check(events, times[1], {later});

	const std::string checkpoint = "chk_stationary_event";
	reg.writeCheckpoint(checkpoint, true);
	Container restored({geom}, {dm}, {grids}, {});
	restored.Restart(checkpoint, "StationaryEvent_particles");
	check(restored, times[0], {});
	check(restored, times[1], {later});
	se::retire(restored, times[1]);
	AMREX_ALWAYS_ASSERT(restored.TotalNumberOfParticles() == 0);
	return 0;
}
