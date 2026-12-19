// SPDX-License-Identifier: MIT
#ifndef FIXED_STELLAR_SOURCES_HPP_
#define FIXED_STELLAR_SOURCES_HPP_

#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Particles.H"
#include "particles/fixed_stellar_disk.hpp"
#include "util/fundamental_constants.hpp"
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace quokka::fixed_disk
{
// Fixed sources deliberately do not enter the dynamical particle registry. There are no
// velocities, gravity, creation or consumption in this initializer. The vector index is
// the stable source ID, independent of the rank that owns the particle after redistribution.
inline constexpr int currentMass = 0;
inline constexpr int birthMass = 1;
inline constexpr int initialAge = 2;
inline constexpr int metallicity = 3;
inline constexpr int fieldCount = 4;
using Particles = amrex::ParticleContainer<fieldCount>;
using Row = std::array<double, 5>; // x, y, z, present mass, birth mass (CGS)

// A weight refers to the present-day column, before truncation at the z faces.
struct Cohort {
	int id = 0;
	double weight = 1.;
	Config config{};
};
inline auto readGroups(bool grouped) -> std::vector<Cohort>
{
	const amrex::ParmParse pp("old_stars");
	Config common{};
	amrex::Long seed = 0;
	pp.get("seed", seed);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(seed >= 0, "old_stars.seed must be nonnegative");
	common.seed = static_cast<std::uint64_t>(seed);
	pp.get("surface_density_Msun_pc2", common.surfaceDensity);
	pp.get("particle_mass_Msun", common.targetMass);
	pp.query("midplane_z", common.midplane);
	common.surfaceDensity *= C::M_solar / (C::parsec * C::parsec);
	common.targetMass *= C::M_solar;
	if (!grouped) {
		pp.getWithParser("age", common.age);
		pp.get("metallicity", common.metallicity);
		pp.get("surviving_fraction", common.survivingFraction);
		pp.get("scale_height_pc", common.scaleHeight);
		common.scaleHeight *= C::parsec;
		return {{0, 1., common}};
	}
	for (auto const *key : {"age", "metallicity", "surviving_fraction", "scale_height_pc"}) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!pp.contains(key), "mixed single and grouped old_stars");
	}
	const amrex::ParmParse table("old_stars.cohorts");
	int n = 0;
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(table.query("n", n) != 0 && n > 0 && n <= 64, "expected 1 to 64 old_stars cohorts");
	for (auto const *key : {"id", "age", "metallicity", "current_mass_weight", "surviving_fraction", "scale_height_pc"}) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(table.countval(key) == n, "wrong old_stars cohort column length");
	}
	std::vector<int> ids;
	std::vector<double> age(n);
	std::vector<double> z;
	std::vector<double> w;
	std::vector<double> s;
	std::vector<double> h;
	table.getarr("id", ids);
	table.getarrWithParser("age", n, age.data());
	table.getarr("metallicity", z);
	table.getarr("current_mass_weight", w);
	table.getarr("surviving_fraction", s);
	table.getarr("scale_height_pc", h);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(std::accumulate(w.begin(), w.end(), 0.) - 1.) <= 1.e-12, "invalid old_stars cohort weight sum");
	std::vector<Cohort> groups;
	for (int i = 0; i < n; ++i) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ids[i] >= 0 && (i == 0 || ids[i] > ids[i - 1]) && w[i] > 0., "invalid old_stars cohort order or weight");
		auto c = common;
		c.surfaceDensity *= w[i];
		c.scaleHeight = h[i] * C::parsec;
		c.age = age[i];
		c.metallicity = z[i];
		c.survivingFraction = s[i];
		groups.push_back({ids[i], w[i], c});
	}
	return groups;
}

// Small, immutable populations only. The ordinary Quokka metadata writer persists every
// source, including the initial checkpoint. Restore the stored values without resampling.
// A mutable feedback inventory will need its own checkpoint writer.
class Population
{
      public:
	void initialize(amrex::Geometry const &geom, YAML::Node &metadata, bool restart)
	try {
		static_assert(AMREX_SPACEDIM == 3);
		int enabled = 0;
		amrex::ParmParse("old_stars").query("enabled", enabled);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(enabled == 0 || enabled == 1, "old_stars.enabled must be 0 or 1");
		int reference = enabled;
		amrex::ParallelDescriptor::Bcast(&reference, 1);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(enabled == reference, "inconsistent fixed disk enablement across ranks");
		if (restart) {
			for (const auto &entry : metadata) {
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!entry.first.as<std::string>().starts_with("old_stellar_population"),
								 "unsupported legacy stellar inventory");
			}
		}
		constexpr char const *key = "fixed_stellar_disk";
		YAML::Node const saved = std::as_const(metadata)[key];
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!restart || saved.IsDefined() == (enabled == 1), "fixed disk enablement changed on restart");
		if (enabled == 0) {
			return;
		}
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rows_.empty(), "fixed disk is already initialized");
		const auto keys = amrex::ParmParse::getEntries("old_stars.cohorts");
		const bool grouped = !keys.empty();
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!grouped || keys.size() == 7, "expected n and six old_stars cohort columns");
		groups_ = readGroups(grouped);
		const Point lo{geom.ProbLo(0), geom.ProbLo(1), geom.ProbLo(2)};
		const Point hi{geom.ProbHi(0), geom.ProbHi(1), geom.ProbHi(2)};
		YAML::Node node;
		node["schema"] = grouped ? "fixed-cohorts-v1" : "fixed-ssp-v1";
		node["seed"] = groups_.front().config.seed;
		if (restart) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(saved["sources"].IsSequence() && saved["sources"].size() <= 100000, "invalid fixed disk source count");
			rows_ = saved["sources"].as<std::vector<Row>>();
		}
		// FNV-1a over IEEE-754 bytes in fixed order, including the implicit ID order.
		std::uint64_t hash = 14695981039346656037ULL;
		const auto mix = [&hash](std::uint64_t bits) {
			for (int i = 0; i < 8; ++i) {
				hash = (hash ^ (bits & 255U)) * 1099511628211ULL;
				bits >>= 8U;
			}
		};
		bool validMasses = true;
		mix(groups_.front().config.seed);
		if (grouped) {
			mix(groups_.size());
		}
		for (std::size_t k = 0; k < groups_.size(); ++k) {
			auto const &[id, weight, c] = groups_[k];
			Plan plan{};
			const auto error = makePlan(c, lo, hi, plan);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error.c_str());
			const auto prefix = indices_.size();
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(plan.count <= 100000 - prefix, "fixed disk exceeds the small-catalog metadata limit");
			const std::array<double, 13> model{c.surfaceDensity,
							   c.scaleHeight,
							   c.midplane,
							   c.targetMass,
							   c.age,
							   c.metallicity,
							   c.survivingFraction,
							   lo[0],
							   lo[1],
							   lo[2],
							   hi[0],
							   hi[1],
							   hi[2]};
			if (grouped) {
				YAML::Node group;
				group["id"] = id;
				group["weight"] = weight;
				group["count"] = plan.count;
				group["parameters_cgs"] = model;
				node["groups"].push_back(group);
				mix(static_cast<std::uint64_t>(id));
				mix(std::bit_cast<std::uint64_t>(weight));
				mix(plan.count);
			} else {
				node["parameters_cgs"] = model;
			}
			for (const double x : model) {
				mix(std::bit_cast<std::uint64_t>(x));
			}
			for (std::size_t i = 0; i < plan.count; ++i) {
				if (!restart) {
					const auto source = sample(c, lo, hi, plan, i, prefix);
					rows_.push_back({source.position[0], source.position[1], source.position[2], source.currentMass, source.birthMass});
				}
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(prefix + i < rows_.size(), "incomplete fixed disk inventory");
				indices_.push_back(k);
				auto const &row = rows_[prefix + i];
				for (int d = 0; d < 3; ++d) {
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(row[d] >= lo[d] && row[d] < hi[d], "fixed disk position outside domain");
				}
				const double mass = i + 1 == plan.count ? plan.lastMass : plan.fullMass;
				validMasses = validMasses && row[3] == mass && row[4] == mass / c.survivingFraction;
				for (const double x : row) {
					mix(std::bit_cast<std::uint64_t>(x));
				}
			}
		}
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(indices_.size() == rows_.size(), "invalid fixed disk inventory length");
		auto expected = hash;
		amrex::ParallelDescriptor::Bcast(&expected, 1);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hash == expected, "inconsistent fixed disk inventory across ranks");
		if (restart) {
			const bool valid = saved["schema"].as<std::string>() == node["schema"].as<std::string>() &&
					   saved["seed"].as<std::uint64_t>() == groups_.front().config.seed && saved["checksum"].as<std::uint64_t>() == hash;
			const auto *field = grouped ? "groups" : "parameters_cgs";
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(valid && YAML::Dump(saved[field]) == YAML::Dump(node[field]), "incompatible fixed disk checkpoint");
		}
		// Check the saved masses only after confirming that the model has not changed.
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(validMasses, "invalid fixed disk source masses");
		if (!restart) {
			node["sources"] = rows_;
			node["checksum"] = hash;
			metadata[key] = node;
		}
		checksum_ = hash;
	}

	catch (YAML::Exception const &error) {
		amrex::Abort(std::string("invalid fixed disk metadata: ") + error.what());
	}

	// Called after the checkpoint grids have been rebuilt. Repartition exactly once.
	[[nodiscard]] auto distribute(amrex::Geometry const &geom, amrex::DistributionMapping const &dm, amrex::BoxArray const &ba) const
	    -> std::unique_ptr<Particles>
	{
		if (rows_.empty()) {
			return nullptr;
		}
		auto pc = std::make_unique<Particles>(geom, dm, ba);
		amrex::Vector<Particles::ParticleType> host;
		for (std::size_t id = amrex::ParallelDescriptor::MyProc(); id < rows_.size(); id += amrex::ParallelDescriptor::NProcs()) {
			auto const &row = rows_[id];
			Particles::ParticleType p{};
			p.id() = static_cast<amrex::Long>(id + 1);
			p.cpu() = 0;
			for (int d = 0; d < 3; ++d) {
				p.pos(d) = row[d];
			}
			p.rdata(currentMass) = row[3];
			p.rdata(birthMass) = row[4];
			p.rdata(initialAge) = groupConfig(groupIndex(id)).age;
			p.rdata(metallicity) = groupConfig(groupIndex(id)).metallicity;
			host.push_back(p);
		}
		Particles::AoS local;
		local.resize(host.size());
		amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), local().begin());
		pc->AddParticlesAtLevel(local, 0);
		return pc;
	}

	[[nodiscard]] auto groupCount() const -> std::size_t { return groups_.size(); }
	[[nodiscard]] auto groupIndex(std::size_t source) const -> std::size_t { return indices_.at(source); }
	[[nodiscard]] auto groupConfig(std::size_t k) const -> Config const & { return groups_.at(k).config; }
	[[nodiscard]] auto checksum() const -> std::uint64_t { return checksum_; }
	[[nodiscard]] auto config() const -> Config const &
	{
		AMREX_ALWAYS_ASSERT(groups_.size() == 1);
		return groupConfig(0);
	}
	[[nodiscard]] auto rows() const -> std::vector<Row> const & { return rows_; }

      private:
	std::uint64_t checksum_ = 0;
	std::vector<Cohort> groups_;
	std::vector<std::size_t> indices_;
	std::vector<Row> rows_;
};
} // namespace quokka::fixed_disk
#endif
