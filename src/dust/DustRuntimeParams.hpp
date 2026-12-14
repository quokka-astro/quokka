// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef DUST_RUNTIME_PARAMS_HPP_
#define DUST_RUNTIME_PARAMS_HPP_

#include "AMReX_Gpu.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_Vector.H"
#include "dust/GrainSizeEvolution.hpp"
#include "yaml-cpp/yaml.h"
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace quokka::dust
{

enum class GirkScheme { Automatic, GL4, T2A1, T1A2, TP25Resolved, Midpoint };

struct EnergyWeights {
	amrex::Real drag = 1.0;
	amrex::Real Omega = 1.0;
};

struct CoefficientIterationConfig {
	bool enabled = false;
	amrex::Real alphaRelativeTolerance = 1.0e-6;
	amrex::Real chargeAbsoluteTolerance = 1.0e-12;
	amrex::Real chargeRelativeTolerance = 1.0e-6;
	int maxIterations = 20;
};

inline auto girkSchemeName(GirkScheme scheme) -> char const *
{
	switch (scheme) {
		case GirkScheme::Automatic:
			return "automatic";
		case GirkScheme::GL4:
			return "GL4";
		case GirkScheme::T2A1:
			return "T2A1";
		case GirkScheme::T1A2:
			return "T1A2";
		case GirkScheme::TP25Resolved:
			return "TP25-R";
		case GirkScheme::Midpoint:
			return "Midpoint";
	}
	return "unknown";
}

inline auto parseGirkScheme(std::string const &name) -> GirkScheme
{
	for (auto scheme : {GirkScheme::Automatic, GirkScheme::GL4, GirkScheme::T2A1, GirkScheme::T1A2, GirkScheme::TP25Resolved, GirkScheme::Midpoint}) {
		if (name == girkSchemeName(scheme)) {
			return scheme;
		}
	}
	amrex::Abort("dust.girk_scheme must be automatic, GL4, T2A1, T1A2, TP25-R, or Midpoint.");
	return GirkScheme::Automatic;
}

template <unsigned int nDustGroups> void queryPositiveArray(amrex::ParmParse const &pp, char const *name, amrex::GpuArray<amrex::Real, nDustGroups> &values)
{
	static_assert(nDustGroups > 0);

	amrex::Vector<amrex::Real> parsed_values;
	if (pp.queryarr(name, parsed_values) != 0) {
		if (parsed_values.size() != nDustGroups) {
			amrex::Abort(std::string("dust.") + name + " must contain exactly " + std::to_string(nDustGroups) + " value(s).");
		}

		for (unsigned int g = 0; g < nDustGroups; ++g) {
			values[g] = parsed_values[g];
		}
	}

	for (unsigned int g = 0; g < nDustGroups; ++g) {
		if (!std::isfinite(static_cast<double>(values[g])) || values[g] <= 0.0) {
			amrex::Abort(std::string("dust.") + name + " values must be finite and positive.");
		}
	}
}

// read optional problem-specific grain parameters used by Kwok stopping-time dust problems
template <unsigned int nDustGroups>
void readDustGrainParams(amrex::GpuArray<amrex::Real, nDustGroups> &grain_radius, amrex::GpuArray<amrex::Real, nDustGroups> &grain_density)
{
	amrex::ParmParse const pp("dust");
	queryPositiveArray(pp, "grain_radius", grain_radius);
	queryPositiveArray(pp, "grain_density", grain_density);
}

// Read each material's GSD parameters from the input file.
// Material labels are used for output, not GPU calculations.
template <typename problem_t>
void readGsdMaterialParams(gsd::MaterialConfiguration<problem_t> &config, std::array<std::string, DustGsdTraits<problem_t>::nMaterials> &labels)
{
	int edgeOffset = 0;
	for (int s = 0; s < DustGsdTraits<problem_t>::nMaterials; ++s) {
		std::string const prefix = "dust.gsd.material" + std::to_string(s);
		amrex::ParmParse const pp(prefix);
		auto &material = config.materials_[s];
		labels[s] = "material" + std::to_string(s);
		pp.query("label", labels[s]);
		pp.get("rho_gr", material.grainDensity_);
		pp.query("unresolved_speed", material.velocity_.unresolvedSpeed_);
		pp.get("v_coag", material.thresholds_.coagulationSpeed_);
		pp.get("v_shat", material.thresholds_.shatteringSpeed_);
		pp.get("specific_disruption_energy", material.fragments_.disruptionEnergy_);
		amrex::Vector<amrex::Real> edges;
		pp.getarr("bin_edges", edges);
		int const bins = DustGsdTraits<problem_t>::binsPerMaterial[s];
		if (edges.size() != bins + 1 || !std::isfinite(material.grainDensity_) || material.grainDensity_ <= 0 ||
		    !std::isfinite(material.velocity_.unresolvedSpeed_) || material.velocity_.unresolvedSpeed_ < 0 ||
		    material.thresholds_.Evaluate({}, 0, {}) == gsd::CollisionOutcome::invalid || !material.fragments_.IsValid()) {
			amrex::Abort(prefix + ": invalid material parameters or bin count.");
		}
		for (int b = 0; b <= bins; ++b) {
			if (!std::isfinite(edges[b]) || edges[b] <= 0 || (b > 0 && edges[b] <= edges[b - 1])) {
				amrex::Abort(prefix + ": bin_edges must be finite, positive and increasing.");
			}
			config.edges_[edgeOffset + b] = edges[b];
		}
		edgeOffset += bins + 1;
	}
}

// Grain mass bounds [M], stored as (min, max) for each dust group.
template <typename problem_t>
auto ComputeGsdMassBounds(gsd::MaterialConfiguration<problem_t> const &config)
    -> amrex::GpuArray<amrex::Real, 2 * gsd::MaterialConfiguration<problem_t>::nGroups>
{
	amrex::GpuArray<amrex::Real, 2 * gsd::MaterialConfiguration<problem_t>::nGroups> bounds{};
	int group = 0;
	for (int s = 0; s < DustGsdTraits<problem_t>::nMaterials; ++s) {
		amrex::Real const coefficient = gsd::MassCoefficient(config.materials_[s].grainDensity_);
		for (int b = 0; b < DustGsdTraits<problem_t>::binsPerMaterial[s]; ++b, ++group) {
			amrex::Real const lowerRadius = config.edges_[group + s];
			amrex::Real const upperRadius = config.edges_[group + s + 1];
			amrex::Real const lo = coefficient * lowerRadius * lowerRadius * lowerRadius;
			amrex::Real const hi = coefficient * upperRadius * upperRadius * upperRadius;
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(lo) && std::isfinite(hi) && lo > 0 && hi > lo,
							 "GSD particle mass bounds must be finite, positive and increasing.");
			bounds[2 * group] = lo;
			bounds[2 * group + 1] = hi;
		}
	}
	return bounds;
}

template <typename problem_t>
auto BuildGsdMetadata(gsd::MaterialConfiguration<problem_t> const &config, std::array<std::string, DustGsdTraits<problem_t>::nMaterials> const &labels,
		      amrex::Vector<std::string> const &componentNames) -> YAML::Node
{
	YAML::Node metadata;
	metadata["layout_version"] = 3;
	for (auto const &name : componentNames) {
		metadata["components"].push_back(name);
	}
	int group = 0;
	int edge = 0;
	for (int s = 0; s < DustGsdTraits<problem_t>::nMaterials; ++s) {
		auto const &material = config.materials_[s];
		int const bins = DustGsdTraits<problem_t>::binsPerMaterial[s];
		YAML::Node entry;
		entry["label"] = labels[s];
		entry["first_group"] = group;
		entry["rho_gr"] = material.grainDensity_;
		entry["v_coag"] = material.thresholds_.coagulationSpeed_;
		entry["v_shat"] = material.thresholds_.shatteringSpeed_;
		entry["specific_disruption_energy"] = material.fragments_.disruptionEnergy_;
		entry["unresolved_speed"] = material.velocity_.unresolvedSpeed_;
		for (int b = 0; b <= bins; ++b) {
			entry["bin_edges"].push_back(config.edges_[edge + b]);
		}
		metadata["materials"].push_back(entry);
		group += bins;
		edge += bins + 1;
	}
	return metadata;
}

inline void ValidateGsdRestartMetadata(YAML::Node const &savedGsd, YAML::Node const &currentGsd)
{
	if (!savedGsd.IsDefined() && !currentGsd.IsDefined()) {
		return;
	}
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(savedGsd.IsDefined() && currentGsd.IsDefined(), "Checkpoint dust GSD layout does not match this simulation.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(savedGsd["layout_version"].as<int>() == currentGsd["layout_version"].as<int>() &&
					     savedGsd["components"].as<std::vector<std::string>>() == currentGsd["components"].as<std::vector<std::string>>() &&
					     savedGsd["materials"].size() == currentGsd["materials"].size(),
					 "Checkpoint dust GSD layout does not match this simulation.");
	constexpr std::array<char const *, 4> modelKeys{"v_coag", "v_shat", "specific_disruption_energy", "unresolved_speed"};
	for (std::size_t s = 0; s < currentGsd["materials"].size(); ++s) {
		auto const saved = savedGsd["materials"][s];
		auto const current = currentGsd["materials"][s];
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(saved["first_group"].as<int>() == current["first_group"].as<int>() &&
						     saved["rho_gr"].as<amrex::Real>() == current["rho_gr"].as<amrex::Real>() &&
						     saved["bin_edges"].as<std::vector<amrex::Real>>() == current["bin_edges"].as<std::vector<amrex::Real>>(),
						 "Checkpoint dust GSD layout or material grid does not match this simulation.");
		auto const oldLabel = saved["label"].as<std::string>();
		auto const newLabel = current["label"].as<std::string>();
		if (oldLabel != newLabel) {
			amrex::Print() << "WARNING: dust GSD material " << s << " label changed from " << oldLabel << " to " << newLabel
				       << "; using the current label without reordering state.\n";
		}
		for (auto const *key : modelKeys) {
			auto const before = saved[key].as<amrex::Real>();
			auto const after = current[key].as<amrex::Real>();
			if (before != after) {
				amrex::Print() << "WARNING: dust GSD material " << s << " restart parameter " << key << " changed from " << before << " to "
					       << after << "; using the current input value.\n";
			}
		}
	}
}

} // namespace quokka::dust

#endif // DUST_RUNTIME_PARAMS_HPP_
