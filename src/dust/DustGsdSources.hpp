// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file DustGsdSources.hpp
/// \brief Handles GSD collision sources, drag properties, and collision budgets.

#ifndef DUST_GSD_SOURCES_HPP_
#define DUST_GSD_SOURCES_HPP_

#include "AMReX_MultiFab.H"
#include "AMReX_ParmParse.H"
#include "GrainSizeEvolution.hpp"
#include "hydro/hydro_system.hpp"
#include "yaml-cpp/yaml.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

// Empty for problems without GSD.
template <typename problem_t, bool Enabled = Physics_Traits<problem_t>::is_dust_gsd_enabled> struct DustGsdSources {};

template <typename problem_t> struct DustGsdSources<problem_t, true> {
	using Real = amrex::Real;
	using Configuration = quokka::dust::gsd::MaterialConfiguration<problem_t>;
	static constexpr int nMaterials = Configuration::nMaterials;
	static constexpr int nGroups = Configuration::nGroups;
	// Component indices for collision diagnostics.
	// NOLINTNEXTLINE(cppcoreguidelines-use-enum-class)
	enum Diagnostic : int {
		belowNumber,
		belowMass,
		belowPx,
		belowPy,
		belowPz,
		aboveNumber,
		aboveMass,
		abovePx,
		abovePy,
		abovePz,
		escapedKineticEnergy,
		coagulationEvents,
		shatteringEvents,
		collisionDissipation,
		nDiagnostics
	};
	// Component indices for collision failure flags.
	// NOLINTNEXTLINE(cppcoreguidelines-use-enum-class)
	enum FailureComponent : int {
		anyFailure,
		invalidInput,
		sourceEvaluation,
		substepLimit,
		retryLimit,
		stalledTime,
		energyClosure,
		gasEnergy,
		nFailureComponents
	};
	static constexpr std::array<char const *, nFailureComponents> failureNames{"any failure", "invalid input",   "source evaluation", "substep limit",
										   "retry limit", "time stagnation", "energy closure",	  "gas energy"};
	using Budget = std::array<std::array<Real, nDiagnostics>, nMaterials>;
	static constexpr std::array<char const *, nDiagnostics> diagnosticNames{"below_number",
										"below_mass",
										"below_px",
										"below_py",
										"below_pz",
										"above_number",
										"above_mass",
										"above_px",
										"above_py",
										"above_pz",
										"escaped_kinetic_energy",
										"coagulation_events",
										"shattering_events",
										"collision_dissipation"};

	Configuration config_{};
	quokka::dust::gsd::ReconstructionOptions reconstruction_{};
	quokka::dust::gsd::EvolutionOptions evolution_{};
	bool collisionsEnabled_ = false;
	bool printCounters_ = false;
	// Volume-integrated collision budgets.
	Budget acceptedBudget_{}; // Cumulative totals from accepted hydro steps.
	Budget pendingBudget_{};  // Totals from the current trial hydro step.

	void ReadEvolutionParameters()
	{
		using quokka::dust::gsd::Integrator;
		amrex::ParmParse const pp("dust.gsd");
		pp.query("collisions_enabled", collisionsEnabled_);
		pp.query("print_counters", printCounters_);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!collisionsEnabled_ || Physics_Traits<problem_t>::is_hydro_enabled,
						 "GSD collisions require hydro source integration.");
		std::string integrator = "ssprk2";
		pp.query("integrator", integrator);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(integrator == "ssprk2" || integrator == "euler", "dust.gsd.integrator must be ssprk2 or euler.");
		evolution_.integrator_ = integrator == "ssprk2" ? Integrator::ssprk2 : Integrator::euler;
		pp.query("safety_factor", evolution_.safetyFactor_);
		pp.query("max_step", evolution_.maxStep_);
		pp.query("max_substeps", evolution_.maxSubsteps_);
		pp.query("max_retries", evolution_.maxRetries_);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(evolution_.safetyFactor_) && evolution_.safetyFactor_ > 0 && evolution_.safetyFactor_ <= 1 &&
						     std::isfinite(evolution_.maxStep_) && evolution_.maxStep_ > 0 && evolution_.maxSubsteps_ > 0 &&
						     evolution_.maxRetries_ >= 0,
						 "Invalid dust.gsd collision integration parameters.");
	}

	void PrepareEvolutionMetadata(YAML::Node &metadata)
	{
		YAML::Node options;
		options["collisions_enabled"] = collisionsEnabled_;
		options["integrator"] = evolution_.integrator_ == quokka::dust::gsd::Integrator::ssprk2 ? "ssprk2" : "euler";
		options["safety_factor"] = evolution_.safetyFactor_;
		options["max_step"] = evolution_.maxStep_;
		options["max_substeps"] = evolution_.maxSubsteps_;
		options["max_retries"] = evolution_.maxRetries_;
		// Thermalize resolved kinetic energy losses unless the gas is isothermal.
		options["energy_closure"] = HydroSystem<problem_t>::is_eos_isothermal() ? "remove_resolved_loss" : "thermalize_resolved_loss";
		auto const savedOptions = metadata["dust_gsd_evolution"];
		if (savedOptions.IsDefined() &&
		    (savedOptions["collisions_enabled"].as<bool>() != collisionsEnabled_ ||
		     savedOptions["integrator"].as<std::string>() != options["integrator"].as<std::string>() ||
		     savedOptions["safety_factor"].as<Real>() != evolution_.safetyFactor_ || savedOptions["max_step"].as<Real>() != evolution_.maxStep_ ||
		     savedOptions["max_substeps"].as<int>() != evolution_.maxSubsteps_ || savedOptions["max_retries"].as<int>() != evolution_.maxRetries_ ||
		     savedOptions["energy_closure"].as<std::string>() != options["energy_closure"].as<std::string>())) {
			amrex::Print() << "WARNING: dust GSD evolution options changed; using current input.\n"
				       << "Previous: " << savedOptions << "\nCurrent: " << options << '\n';
		}
		metadata["dust_gsd_evolution"] = options;
		auto const savedBudget = metadata["dust_gsd_budget"];
		if (savedBudget.IsDefined()) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(savedBudget.IsSequence() && savedBudget.size() == nMaterials, "Invalid checkpoint dust GSD budget.");
			for (int s = 0; s < nMaterials; ++s) {
				for (int n = 0; n < nDiagnostics; ++n) {
					acceptedBudget_[s][n] = savedBudget[s][diagnosticNames[n]].template as<Real>();
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(acceptedBudget_[s][n]), "Nonfinite checkpoint dust GSD budget.");
				}
			}
		}
		WriteBudgetMetadata(metadata);
	}

	void WriteBudgetMetadata(YAML::Node &metadata) const
	{
		YAML::Node budget;
		for (int s = 0; s < nMaterials; ++s) {
			YAML::Node material; // NOLINT(misc-const-correctness): populated through YAML node indexing.
			for (int n = 0; n < nDiagnostics; ++n) {
				material[diagnosticNames[n]] = acceptedBudget_[s][n];
			}
			budget.push_back(material);
		}
		metadata["dust_gsd_budget"] = budget;
	}

	void CommitPendingBudget(YAML::Node &metadata)
	{
		for (int s = 0; s < nMaterials; ++s) {
			for (int n = 0; n < nDiagnostics; ++n) {
				acceptedBudget_[s][n] += pendingBudget_[s][n];
			}
		}
		pendingBudget_ = {};
		WriteBudgetMetadata(metadata);
	}

	// properties stores the drag radius [L] in component 2*group
	// and the grain material density [M/L^3] in component 2*group+1.
	auto PrepareDragProperties(amrex::MultiFab const &state, amrex::MultiFab &properties) const -> bool
	{
		using quokka::dust::gsd::BinMoments;
		using quokka::dust::gsd::BinState;
		using quokka::dust::gsd::ComputeDragRadius;
		using quokka::dust::gsd::ComputeMoments;
		using quokka::dust::gsd::ReconstructBin;
		using quokka::dust::gsd::Status;
		auto const input = state.const_arrays();
		auto const output = properties.arrays();
		auto const config = config_;
		auto const reconstruction = reconstruction_;
		amrex::GpuArray<int, nMaterials> materialBins{};
		for (int s = 0; s < nMaterials; ++s) {
			materialBins[s] = DustGsdTraits<problem_t>::binsPerMaterial[s];
		}
		amrex::iMultiFab failed(state.boxArray(), state.DistributionMap(), 1, 0);
		failed.setVal(0);
		auto const flags = failed.arrays();
		amrex::ParallelFor(properties, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
			int group = 0;
			for (int s = 0; s < nMaterials; ++s) {
				for (int g = 0; g < materialBins[s]; ++g, ++group) {
					int const component =
					    Physics_Indices<problem_t>::dustFirstIndex + Physics_Indices<problem_t>::numDustVarsPerGroup * group;
					// Spectrum reconstruction does not require momentum.
					BinState const bin{
					    .number_ = input[b](i, j, k, component + 4), .density_ = input[b](i, j, k, component), .momentum_ = {}};
					Real const density = config.materials_[s].grainDensity_;
					// Each material has one more edge than bins.
					int const edge = group + s;
					auto const rebuilt = ReconstructBin(bin, {config.edges_[edge], config.edges_[edge + 1], density}, reconstruction);
					BinMoments moments{};
					if (rebuilt.status_ != Status::success || ComputeMoments(rebuilt.spectrum_, moments) != Status::success) {
						flags[b](i, j, k) = 1;
						return;
					}
					Real radius = 0;
					if (bin.number_ > 0) {
						if (moments.second_ <= 0) {
							flags[b](i, j, k) = 1;
							return;
						}
						radius = ComputeDragRadius(moments);
						if (!std::isfinite(radius) || radius <= 0) {
							flags[b](i, j, k) = 1;
							return;
						}
					}
					output[b](i, j, k, 2 * group) = radius;
					output[b](i, j, k, 2 * group + 1) = density;
				}
			}
		});
		return failed.max(0) == 0;
	}

	// Commit the candidate state only if all cells succeed.
	// Accumulate diagnostics in the pending budget until the hydro step is accepted.
	auto AdvanceCollisions(amrex::MultiFab &state, Real dt, Real cellVolume) -> bool
	{
		using quokka::dust::gsd::AdvanceMaterialCollisions;
		using quokka::dust::gsd::BinState;
		using quokka::dust::gsd::EvolutionFailure;
		using quokka::dust::gsd::Status;
		if (!collisionsEnabled_) {
			return true;
		}
		amrex::MultiFab candidate(state.boxArray(), state.DistributionMap(), state.nComp(), 0);
		amrex::MultiFab diagnostics(state.boxArray(), state.DistributionMap(), nMaterials * nDiagnostics + (printCounters_ ? 4 : 0), 0);
		amrex::iMultiFab failed(state.boxArray(), state.DistributionMap(), nFailureComponents, 0);
		amrex::MultiFab::Copy(candidate, state, 0, 0, state.nComp(), 0);
		diagnostics.setVal(0);
		failed.setVal(0);
		auto const output = candidate.arrays();
		auto const diag = diagnostics.arrays();
		auto const flag = failed.arrays();
		auto const config = config_;
		auto const reconstruction = reconstruction_;
		auto const evolution = evolution_;
		bool const printCounters = printCounters_;
		amrex::GpuArray<int, nMaterials> materialBins{};
		for (int s = 0; s < nMaterials; ++s) {
			materialBins[s] = DustGsdTraits<problem_t>::binsPerMaterial[s];
		}
		constexpr int dust = Physics_Indices<problem_t>::dustFirstIndex;
		constexpr int stride = Physics_Indices<problem_t>::numDustVarsPerGroup;
		amrex::ParallelFor(candidate, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
			auto const u = output[b];
			amrex::GpuArray<BinState, nGroups> bins{};
			for (int g = 0; g < nGroups; ++g) {
				bins[g].density_ = u(i, j, k, dust + stride * g);
				bins[g].number_ = u(i, j, k, dust + stride * g + 4);
				for (int d = 0; d < 3; ++d) {
					bins[g].momentum_[d] = u(i, j, k, dust + stride * g + 1 + d);
				}
			}
			auto const before = bins;
			auto const result = AdvanceMaterialCollisions<problem_t>(bins, config, dt, reconstruction, evolution);
			if (result.status_ != Status::success) {
				flag[b](i, j, k, anyFailure) = 1;
				FailureComponent cause = invalidInput;
				switch (result.failure_.failure_) {
					case EvolutionFailure::none:
						break;
					case EvolutionFailure::source:
						cause = sourceEvaluation;
						break;
					case EvolutionFailure::substepLimit:
						cause = substepLimit;
						break;
					case EvolutionFailure::retryLimit:
						cause = retryLimit;
						break;
					case EvolutionFailure::stalledTime:
						cause = stalledTime;
						break;
				}
				flag[b](i, j, k, cause) = 1;
				return;
			}
			if (printCounters) {
				// Sum substep and retry counts over all materials in each cell.
				constexpr int base = nMaterials * nDiagnostics;
				Real minStep = std::numeric_limits<Real>::max();
				Real maxStep = 0;
				for (int s = 0; s < nMaterials; ++s) {
					diag[b](i, j, k, base) += result.materials_[s].substeps_;
					diag[b](i, j, k, base + 1) += result.materials_[s].retries_;
					minStep = std::min(minStep, result.materials_[s].minAcceptedStep_);
					maxStep = std::max(maxStep, result.materials_[s].maxAcceptedStep_);
				}
				diag[b](i, j, k, base + 2) = maxStep > 0 ? minStep : 0;
				diag[b](i, j, k, base + 3) = maxStep;
			}
			Real totalDissipation = 0;
			int offset = 0;
			for (int s = 0; s < nMaterials; ++s) {
				auto const &materialResult = result.materials_[s];
				Real initialKinetic = 0;
				Real finalKinetic = 0;
				for (int g = 0; g < materialBins[s]; ++g) {
					initialKinetic += quokka::dust::gsd::detail::BinKineticEnergyDensity(before[offset + g]);
					finalKinetic += quokka::dust::gsd::detail::BinKineticEnergyDensity(bins[offset + g]);
				}
				offset += materialBins[s];
				Real const dissipation = initialKinetic - finalKinetic - materialResult.escapedKineticEnergy_;
				Real const tolerance =
				    256 * std::numeric_limits<Real>::epsilon() * (initialKinetic + finalKinetic + materialResult.escapedKineticEnergy_);
				if (!std::isfinite(dissipation) || dissipation < -tolerance) {
					flag[b](i, j, k, energyClosure) = 1;
					flag[b](i, j, k, anyFailure) = 1;
					return;
				}
				// Retain roundoff-level negative values to preserve energy conservation.
				totalDissipation += dissipation;
				int const base = s * nDiagnostics;
				diag[b](i, j, k, base + belowNumber) = materialResult.below_.number_;
				diag[b](i, j, k, base + belowMass) = materialResult.below_.density_;
				diag[b](i, j, k, base + aboveNumber) = materialResult.above_.number_;
				diag[b](i, j, k, base + aboveMass) = materialResult.above_.density_;
				for (int d = 0; d < 3; ++d) {
					diag[b](i, j, k, base + belowPx + d) = materialResult.below_.momentum_[d];
					diag[b](i, j, k, base + abovePx + d) = materialResult.above_.momentum_[d];
				}
				diag[b](i, j, k, base + escapedKineticEnergy) = materialResult.escapedKineticEnergy_;
				diag[b](i, j, k, base + coagulationEvents) = materialResult.coagulationEvents_;
				diag[b](i, j, k, base + shatteringEvents) = materialResult.shatteringEvents_;
				diag[b](i, j, k, base + collisionDissipation) = dissipation;
			}
			if constexpr (!HydroSystem<problem_t>::is_eos_isothermal()) {
				constexpr int energy = HydroSystem<problem_t>::energy_index;
				constexpr int internalEnergy = HydroSystem<problem_t>::internalEnergy_index;
				u(i, j, k, energy) += totalDissipation;
				u(i, j, k, internalEnergy) += totalDissipation;
				if (!std::isfinite(u(i, j, k, energy)) || !std::isfinite(u(i, j, k, internalEnergy)) || u(i, j, k, internalEnergy) <= 0) {
					flag[b](i, j, k, anyFailure) = 1;
					flag[b](i, j, k, gasEnergy) = 1;
					return;
				}
			}
			for (int g = 0; g < nGroups; ++g) {
				u(i, j, k, dust + stride * g) = bins[g].density_;
				u(i, j, k, dust + stride * g + 4) = bins[g].number_;
				for (int d = 0; d < 3; ++d) {
					u(i, j, k, dust + stride * g + 1 + d) = bins[g].momentum_[d];
				}
			}
		});
		if (failed.max(anyFailure) != 0) {
			// Count failures across all MPI ranks.
			for (int cause = 1; cause < nFailureComponents; ++cause) {
				auto const count = failed.sum(cause);
				if (count > 0) {
					amrex::Print() << "GSD collision advance rejected: " << failureNames[cause] << " in " << count << " cells.\n";
				}
			}
			return false;
		}

		// Integrate collision diagnostics over cell volumes.
		Budget candidatePending{};
		for (int s = 0; s < nMaterials; ++s) {
			for (int n = 0; n < nDiagnostics; ++n) {
				Real const increment = diagnostics.sum(s * nDiagnostics + n) * cellVolume;
				candidatePending[s][n] = pendingBudget_[s][n] + increment;
				if (!std::isfinite(candidatePending[s][n]) || !std::isfinite(acceptedBudget_[s][n] + candidatePending[s][n])) {
					amrex::Print()
					    << "GSD collision advance rejected: nonfinite budget for material " << s << ", " << diagnosticNames[n] << '\n';
					return false;
				}
			}
		}
		amrex::MultiFab::Copy(state, candidate, 0, 0, state.nComp(), 0);
		pendingBudget_ = candidatePending;
		if (printCounters_) {
			constexpr int base = nMaterials * nDiagnostics;
			auto const substeps = diagnostics.max(base);
			auto const retries = diagnostics.max(base + 1);
			auto const minStep = diagnostics.min(base + 2);
			auto const maxStep = diagnostics.max(base + 3);
			amrex::Print() << "GSD collision counters (successful source call): max_cell_substeps=" << substeps << " max_cell_retries=" << retries
				       << " min_step=" << minStep << " max_step=" << maxStep << '\n';
		}
		return true;
	}
};
#endif
