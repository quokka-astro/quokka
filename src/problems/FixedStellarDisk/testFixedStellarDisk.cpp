// SPDX-License-Identifier: MIT
/// \file testFixedStellarDisk.cpp
/// \brief A fixed stellar population in a gas box with nonzero self-gravity.

#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "particles/fixed_stellar_sources.hpp"
#include "util/time_units.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

struct DiskProblem {};

template <> struct quokka::EOS_Traits<DiskProblem> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = C::m_p;
};

template <> struct HydroSystem_Traits<DiskProblem> {
	static constexpr bool reconstruct_eint = true;
};

template <> struct Physics_Traits<DiskProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
};

template <> void QuokkaSimulation<DiskProblem>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	using Hydro = HydroSystem<DiskProblem>;
	const auto dx = grid.dx_;
	const auto lo = grid.prob_lo_;
	const auto state = grid.array_;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = (lo[0] + (i + 0.5) * dx[0]) / C::parsec - 80.0;
		const double y = (lo[1] + (j + 0.5) * dx[1]) / C::parsec - 110.0;
		const double z = (lo[2] + (k + 0.5) * dx[2]) / C::parsec - 60.0;
		const double rho = 1.e-24 + 3.e-22 * std::exp(-(x * x + y * y + z * z) / 1600.0);
		const double eint = rho / C::m_p * C::k_B * 1.e4 / (quokka::EOS_Traits<DiskProblem>::gamma - 1.);
		state(i, j, k, Hydro::density_index) = rho;
		state(i, j, k, Hydro::x1Momentum_index) = 0.;
		state(i, j, k, Hydro::x2Momentum_index) = 0.;
		state(i, j, k, Hydro::x3Momentum_index) = 0.;
		state(i, j, k, Hydro::internalEnergy_index) = eint;
		state(i, j, k, Hydro::energy_index) = eint;
	});
}

namespace
{
namespace disk = quokka::fixed_disk;

class DiskSimulation final : public QuokkaSimulation<DiskProblem>
{
      public:
	disk::Population disk_;
	void postInitialization() override
	{
		QuokkaSimulation<DiskProblem>::postInitialization();
		disk_.initialize(Geom(0), simulationMetadata_, false);
	}
	void prepareRestartMetadata(YAML::Node &metadata) override
	{
		QuokkaSimulation<DiskProblem>::prepareRestartMetadata(metadata);
		disk_.initialize(Geom(0), metadata, true);
	}
};

void checkMassPlan()
{
	// g(3/4) = 3/5, so the box contains 18 g of the 30 g column.
	const disk::Point lo{0, 0, -3};
	const disk::Point hi{2, 3, 3};
	disk::Config c{
	    .surfaceDensity = 5, .scaleHeight = 4, .midplane = 0, .targetMass = 6, .age = 1, .metallicity = 0.01, .survivingFraction = 0.6, .seed = 42};
	disk::Plan plan;
	AMREX_ALWAYS_ASSERT(disk::makePlan(c, lo, hi, plan).empty());
	AMREX_ALWAYS_ASSERT(plan.count == 3 && plan.lastMass == 6);
	c.targetMass = 7;
	AMREX_ALWAYS_ASSERT(disk::makePlan(c, lo, hi, plan).empty());
	AMREX_ALWAYS_ASSERT(plan.count == 3 && plan.lastMass == 4);
	c.targetMass = 20;
	AMREX_ALWAYS_ASSERT(disk::makePlan(c, lo, hi, plan).empty());
	AMREX_ALWAYS_ASSERT(plan.count == 1 && plan.lastMass == 18);
	const auto source = disk::sample(c, lo, hi, plan, 0);
	AMREX_ALWAYS_ASSERT(source.birthMass == 30);
	// Independent SplitMix64 reference for (seed=42, id=0). Apply the forward CDF to the sampled z.
	const auto &pos = source.position;
	const double g = pos[2] / std::hypot(4., pos[2]);
	AMREX_ALWAYS_ASSERT(std::abs(pos[0] / 2. - 0.3869742762400409) < 1.e-14);
	AMREX_ALWAYS_ASSERT(std::abs(pos[1] / 3. - 0.7129353372857995) < 1.e-14);
	AMREX_ALWAYS_ASSERT(std::abs((g + 0.6) / 1.2 - 0.8658305167106973) < 1.e-14);
	c.survivingFraction = 0;
	AMREX_ALWAYS_ASSERT(!disk::makePlan(c, lo, hi, plan).empty() && plan.count == 1);
}

// The two columns have 10,000 and 30,000 solar masses. The fractions within
// |z| <= 300 pc are 3/5 and 4/5. Each fits in a single residual source.
void checkTwoCohorts(disk::Population const &pop)
{
	AMREX_ALWAYS_ASSERT(pop.groupCount() == 2 && pop.rows().size() == 2);
	for (std::size_t i = 0; i < 2; ++i) {
		AMREX_ALWAYS_ASSERT(pop.groupIndex(i) == i);
		auto const &group = pop.groupConfig(i);
		AMREX_ALWAYS_ASSERT(group.age == (i == 0 ? 5. : 7.) * quokka::Gyr_in_s);
		AMREX_ALWAYS_ASSERT(group.metallicity == (i == 0 ? 0.014 : 0.008));
		auto const &row = pop.rows()[i];
		AMREX_ALWAYS_ASSERT(std::abs(row[3] / C::M_solar / (i == 0 ? 6000. : 24000.) - 1.) < 1.e-12);
		AMREX_ALWAYS_ASSERT(std::abs(row[4] / C::M_solar / (i == 0 ? 7500. : 40000.) - 1.) < 1.e-12);
	}
}

void checkInventory(disk::Particles &pc, disk::Population const &pop)
{
	AMREX_ALWAYS_ASSERT(pc.OK());
	std::vector<int> hits(pop.rows().size());
	for (disk::Particles::ParIterType it(pc, 0); it.isValid(); ++it) {
		auto const &aos = it.GetArrayOfStructs();
		amrex::Gpu::HostVector<disk::Particles::ParticleType> host(aos.numParticles());
		amrex::Gpu::copy(amrex::Gpu::deviceToHost, aos().begin(), aos().end(), host.begin());
		for (auto const &p : host) {
			AMREX_ALWAYS_ASSERT(p.id() > 0 && p.cpu() == 0);
			const auto id = static_cast<std::size_t>(p.id() - 1);
			AMREX_ALWAYS_ASSERT(id < hits.size());
			++hits[id];
			auto const &row = pop.rows()[id];
			for (int d = 0; d < 3; ++d) {
				AMREX_ALWAYS_ASSERT(p.pos(d) == row[d]);
			}
			AMREX_ALWAYS_ASSERT(p.rdata(disk::currentMass) == row[3] && p.rdata(disk::birthMass) == row[4]);
			auto const &group = pop.groupConfig(pop.groupIndex(id));
			AMREX_ALWAYS_ASSERT(p.rdata(disk::initialAge) == group.age && p.rdata(disk::metallicity) == group.metallicity);
		}
	}
	amrex::ParallelDescriptor::ReduceIntSum(hits.data(), static_cast<int>(hits.size()));
	AMREX_ALWAYS_ASSERT(std::ranges::all_of(hits, [](int n) { return n == 1; }));
}
} // namespace

auto problem_main() -> int
{
	checkMassPlan();
	DiskSimulation sim;
	AMREX_ALWAYS_ASSERT(sim.maxLevel() == 0);
	sim.setInitialConditions();
	int expected = -1;
	if (amrex::ParmParse("test").query("expected_sources", expected) != 0) {
		AMREX_ALWAYS_ASSERT(expected >= 0 && sim.disk_.rows().size() == static_cast<std::size_t>(expected));
	}
	bool twoCohorts = false;
	amrex::ParmParse("test").query("two_cohorts", twoCohorts);
	if (twoCohorts) {
		checkTwoCohorts(sim.disk_);
	}
	auto pc = sim.disk_.distribute(sim.Geom(0), sim.DistributionMap(0), sim.boxArray(0));
	if (pc) {
		checkInventory(*pc, sim.disk_);
	}
	sim.evolve();
	AMREX_ALWAYS_ASSERT(sim.phi[0].max(0) > sim.phi[0].min(0));
	if (pc) {
		checkInventory(*pc, sim.disk_);
	}
	amrex::Print() << "Fixed disk sources = " << sim.disk_.rows().size() << "\n";
	return 0;
}
