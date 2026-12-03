// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file GrainSizeEvolution.hpp
/// \brief Defines local grain collision sources, conservative deposition, and time integration.

#ifndef GRAIN_SIZE_EVOLUTION_HPP_
#define GRAIN_SIZE_EVOLUTION_HPP_

#include "dust/GrainSizeDistribution.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

template <typename problem_t> struct Physics_Traits;

// Material bin counts are compile-time; radii and physical parameters are runtime values.
template <typename problem_t> struct DustGsdTraits {
	static constexpr int nMaterials = 1;
	static constexpr std::array<int, 1> binsPerMaterial{Physics_Traits<problem_t>::nDustGroups};
};

namespace quokka::dust::gsd
{
// A single-material pair. Radii [L], particle masses [M], bin velocities [L/T].
struct CollisionPair {
	int i_ = 0;
	int j_ = 0;
	Real radiusI_ = 0;
	Real radiusJ_ = 0;
	Real massI_ = 0;
	Real massJ_ = 0;
	amrex::GpuArray<Real, 3> velocityI_{};
	amrex::GpuArray<Real, 3> velocityJ_{};
};

// Optional local gas conditions for collision models; unused by the current models.
struct CollisionEnvironment {};

// Single-speed approximation combining resolved drift and an unresolved relative RMS speed.
struct RelativeVelocity {
	Real unresolvedSpeed_ = 0; // Unresolved relative RMS speed [L/T], currently zero by default.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto Evaluate(CollisionPair const &pair, CollisionEnvironment const & /*unused*/) const -> Real
	{
		if (!std::isfinite(unresolvedSpeed_) || unresolvedSpeed_ < 0) {
			return std::numeric_limits<Real>::quiet_NaN();
		}
		Real const drift = std::hypot(std::hypot(pair.velocityI_[0] - pair.velocityJ_[0], pair.velocityI_[1] - pair.velocityJ_[1]),
					      pair.velocityI_[2] - pair.velocityJ_[2]);
		return std::hypot(drift, unresolvedSpeed_);
	}
};

struct MomentAveragedCrossSection {
	// Mean cross section: <sigma_ij> = pi * [M2_i/N_i + 2*(M1_i/N_i)*(M1_j/N_j) + M2_j/N_j].
	[[nodiscard]] AMREX_GPU_HOST_DEVICE static auto Evaluate([[maybe_unused]] CollisionPair const &pair, BinMoments const &a, BinMoments const &b,
								 [[maybe_unused]] Real speed, [[maybe_unused]] CollisionEnvironment const &environment) -> Real
	{
		return pi * (a.second_ / a.number_ + 2 * (a.first_ / a.number_) * (b.first_ / b.number_) + b.second_ / b.number_);
	}
};

enum class CollisionOutcome : std::uint8_t { none, coagulation, shattering, invalid };

// Coagulation for v < min(v_coag, v_shat); shattering for v > v_shat; otherwise no reaction.
struct CollisionThreshold {
	Real coagulationSpeed_ = 0;
	Real shatteringSpeed_ = 0;
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto Evaluate([[maybe_unused]] CollisionPair const &pair, Real speed,
							  [[maybe_unused]] CollisionEnvironment const &environment) const -> CollisionOutcome
	{
		if (!std::isfinite(coagulationSpeed_) || !std::isfinite(shatteringSpeed_) || coagulationSpeed_ < 0 || shatteringSpeed_ < 0) {
			return CollisionOutcome::invalid;
		}
		Real const coagulation = coagulationSpeed_ < shatteringSpeed_ ? coagulationSpeed_ : shatteringSpeed_;
		if (speed < coagulation) {
			return CollisionOutcome::coagulation;
		}
		if (speed > shatteringSpeed_) {
			return CollisionOutcome::shattering;
		}
		return CollisionOutcome::none;
	}
};

template <int N> struct GrainGrid {
	static_assert(N > 0);
	amrex::GpuArray<Real, N + 1> edges_{}; // Half-open bins, final bin includes the upper edge [L].
	Real grainDensity_ = 0;		       // [M/L^3], one material.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto IsValid() const -> bool
	{
		if (!std::isfinite(grainDensity_) || grainDensity_ <= 0) {
			return false;
		}
		Real previousMass = 0;
		for (int k = 0; k <= N; ++k) {
			Real const mass = MassCoefficient(grainDensity_) * edges_[k] * edges_[k] * edges_[k];
			if (!std::isfinite(edges_[k]) || edges_[k] <= 0 || !std::isfinite(mass) || mass <= previousMass ||
			    (k > 0 && edges_[k] <= edges_[k - 1])) {
				return false;
			}
			previousMass = mass;
		}
		return true;
	}
};

// Collision rates of change of number, mass, and momentum densities
// for one material in a cell, including escape from the size grid.
template <int N> struct CollisionSource {
	amrex::GpuArray<BinState, N> bins_{};
	BinState below_{};
	BinState above_{};
	Real escapedKineticEnergy_ = 0; // Resolved kinetic energy leaving the size grid per volume per time.
	Real coagulationRate_ = 0;	// Events / volume / time.
	Real shatteringRate_ = 0;
	amrex::GpuArray<Real, N> massLoss_{}; // Mass density loss rate before adding collision products.
	int endpointApproximations_ = 0;
	int boundaryRoundoffs_ = 0;
	Status status_ = Status::invalidInput;
};

namespace detail
{
AMREX_GPU_HOST_DEVICE inline void AccumulateBinSource(BinState &target, Real numberDensityRate, Real massDensityRate, amrex::GpuArray<Real, 3> const &velocity)
{
	target.number_ += numberDensityRate;
	target.density_ += massDensityRate;
	for (int d = 0; d < 3; ++d) {
		target.momentum_[d] += massDensityRate * velocity[d];
	}
}

AMREX_GPU_HOST_DEVICE inline auto BinKineticEnergyDensity(BinState const &state) -> Real
{
	Real energy = 0;
	if (state.density_ > 0) {
		for (int d = 0; d < 3; ++d) {
			energy += 0.5 * state.momentum_[d] * (state.momentum_[d] / state.density_);
		}
	}
	return energy;
}

AMREX_GPU_HOST_DEVICE inline auto KineticEnergyDensityRate(Real massDensityRate, amrex::GpuArray<Real, 3> const &velocity) -> Real
{
	Real energyDensityRate = 0;
	for (int d = 0; d < 3; ++d) {
		energyDensityRate += 0.5 * massDensityRate * velocity[d] * velocity[d];
	}
	return energyDensityRate;
}

template <int N> AMREX_GPU_HOST_DEVICE auto MassEdges(GrainGrid<N> const &grid) -> amrex::GpuArray<Real, N + 1>
{
	amrex::GpuArray<Real, N + 1> edges{};
	for (int k = 0; k <= N; ++k) {
		edges[k] = MassCoefficient(grid.grainDensity_) * grid.edges_[k] * grid.edges_[k] * grid.edges_[k];
	}
	return edges;
}

template <int N>
AMREX_GPU_HOST_DEVICE auto DepositPoint(amrex::GpuArray<Real, N + 1> const &edges, Real mass, Real rate, amrex::GpuArray<Real, 3> const &velocity,
					CollisionSource<N> &source) -> Status
{
	if (rate == 0 || mass == 0) {
		return Status::success;
	}
	if (!std::isfinite(mass) || mass < 0) {
		return Status::nonFinite;
	}
	// Compare masses directly: an internal edge belongs to its right bin; the final edge stays inside.
	int lo = 0;
	int hi = N + 1;
	while (lo < hi) {
		int const mid = lo + (hi - lo) / 2;
		if (edges[mid] <= mass) {
			lo = mid + 1;
		} else {
			hi = mid;
		}
	}
	int const bin = mass == edges[N] ? N - 1 : lo - 1;
	// NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): select the bin or either out-of-grid tail.
	BinState &target = bin < 0 ? source.below_ : (bin == N ? source.above_ : source.bins_[bin]);
	AccumulateBinSource(target, rate, rate * mass, velocity);
	if (bin < 0 || bin == N) {
		source.escapedKineticEnergy_ += KineticEnergyDensityRate(rate * mass, velocity);
	}
	return Status::success;
}
} // namespace detail

// Shattering outcome for one parent grain: ejected and remnant masses [M], fragment radius bounds [L].
struct FragmentDistribution {
	Real ejectedMass_ = 0;
	Real remnantMass_ = 0;
	Real lowerRadius_ = 0;
	Real upperRadius_ = 0;
	Status status_ = Status::invalidInput;
};

// Impact energy sets the ejected mass; dn/da is proportional to a^-3.3.
struct ShatteringFragments {
	Real disruptionEnergy_ = 0; // Specific disruption energy Q_D* [L^2/T^2].
	static constexpr Real beta = 3.3;

	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto IsValid() const -> bool { return std::isfinite(disruptionEnergy_) && disruptionEnergy_ > 0; }

	template <int N>
	AMREX_GPU_HOST_DEVICE auto Evaluate(CollisionPair const &pair, int parent, Real speed, GrainGrid<N> const &grid) const -> FragmentDistribution
	{
		FragmentDistribution result;
		if (!IsValid()) {
			return result;
		}
		Real const mass = parent == 0 ? pair.massI_ : pair.massJ_;
		Real const other = parent == 0 ? pair.massJ_ : pair.massI_;
		result.remnantMass_ = mass;
		if (speed > 0) {
			// phi = E_coll/(m_parent * Q_D*) = v^2/(2*Q_D*) * other/(mass+other),
			// where mass is the parent mass and other is the impactor mass.
			Real const logRatio = other >= mass ? -std::log1p(mass / other) : std::log(other) - std::log(mass) - std::log1p(other / mass);
			Real const logPhi = 2 * std::log(speed) - std::log(disruptionEnergy_) - std::numbers::ln2_v<Real> + logRatio;
			Real const small = std::exp(-std::abs(logPhi));
			Real const smallFraction = small / (1 + small);
			Real const largeFraction = 1 / (1 + small);
			// m_ej = m_parent * phi/(1+phi), m_rem = m_parent/(1+phi).
			result.ejectedMass_ = mass * (logPhi <= 0 ? smallFraction : largeFraction);
			result.remnantMass_ = mass * (logPhi <= 0 ? largeFraction : smallFraction);
			// Reject an impact if its positive ejected mass underflows to zero.
			if (result.ejectedMass_ == 0) {
				result.status_ = Status::nonFinite;
				return result;
			}
		}
		if (result.ejectedMass_ > 0) {
			result.upperRadius_ = std::cbrt(static_cast<Real>(0.02) * result.ejectedMass_ / MassCoefficient(grid.grainDensity_));
			result.lowerRadius_ = static_cast<Real>(0.01) * result.upperRadius_;
			if (!std::isfinite(result.upperRadius_) || result.lowerRadius_ <= 0) {
				result.status_ = Status::nonFinite;
				return result;
			}
		}
		result.status_ = Status::success;
		return result;
	}
};

namespace detail
{
template <int N>
AMREX_GPU_HOST_DEVICE auto DepositFragments(FragmentDistribution const &products, Real beta, amrex::GpuArray<Real, 3> const &velocity, Real rate,
					    GrainGrid<N> const &grid, amrex::GpuArray<Real, N + 1> const &massEdges, CollisionSource<N> &source) -> Status
{
	if (products.status_ != Status::success) {
		return products.status_;
	}
	if (products.ejectedMass_ > 0) {
		// Integrate in x=a/a_max to keep the normalization independent of the physical radius scale.
		Real const lower = products.lowerRadius_ / products.upperRadius_;
		Reconstruction const spectrum{
		    .kind_ = SpectrumKind::powerLaw, .number_ = 1, .lower_ = lower, .upper_ = 1, .slope_ = (1 - beta) * std::log(1 / lower), .pointRadius_ = 0};
		auto const massMoment = IntegrateMoment(spectrum, 3, lower, 1);
		Real const upperMass = MassCoefficient(grid.grainDensity_) * products.upperRadius_ * products.upperRadius_ * products.upperRadius_;
		if (massMoment.status_ != Status::success || massMoment.value_ <= 0 || !std::isfinite(upperMass) || upperMass <= 0) {
			return Status::nonFinite;
		}
		Real const number = (products.ejectedMass_ / upperMass) / massMoment.value_;
		// Include fragments below and above the grid without moving them into edge bins.
		for (int k = -1; k <= N; ++k) {
			Real const lo = k == -1 ? lower : grid.edges_[k] / products.upperRadius_;
			Real const hi = k == N ? static_cast<Real>(1) : grid.edges_[k + 1] / products.upperRadius_;
			if (hi <= lo) {
				continue;
			}
			auto const n = IntegrateMoment(spectrum, 0, lo, hi);
			auto const m = IntegrateMoment(spectrum, 3, lo, hi);
			if (n.status_ != Status::success || m.status_ != Status::success) {
				return Status::nonFinite;
			}
			// NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): select the bin or either out-of-grid tail.
			BinState &target = k == -1 ? source.below_ : (k == N ? source.above_ : source.bins_[k]);
			Real const depositedMass = rate * products.ejectedMass_ * (m.value_ / massMoment.value_);
			AccumulateBinSource(target, rate * number * n.value_, depositedMass, velocity);
			if (k == -1 || k == N) {
				source.escapedKineticEnergy_ += KineticEnergyDensityRate(depositedMass, velocity);
			}
		}
	}
	// Deposit the remaining parent grain.
	return DepositPoint<N>(massEdges, products.remnantMass_, rate, velocity, source);
}

template <int N, typename VelocityModel, typename CrossSectionModel, typename ThresholdModel, typename FragmentModel>
AMREX_GPU_HOST_DEVICE auto AccumulatePairSource(amrex::GpuArray<BinState, N> const &state, GrainGrid<N> const &grid, int i, int j, BinMoments const &a,
						BinMoments const &b, VelocityModel const &velocityModel, CrossSectionModel const &crossSection,
						ThresholdModel const &thresholds, FragmentModel const &fragments, CollisionEnvironment const &environment,
						amrex::GpuArray<Real, N + 1> const &massEdges, CollisionSource<N> &result) -> Status
{
	if (state[i].number_ == 0 || state[j].number_ == 0) {
		return Status::success;
	}
	CollisionPair pair;
	pair.i_ = i;
	pair.j_ = j;
	pair.massI_ = state[i].density_ / state[i].number_;
	pair.massJ_ = state[j].density_ / state[j].number_;
	pair.radiusI_ = std::cbrt(pair.massI_ / MassCoefficient(grid.grainDensity_));
	pair.radiusJ_ = std::cbrt(pair.massJ_ / MassCoefficient(grid.grainDensity_));
	for (int d = 0; d < 3; ++d) {
		pair.velocityI_[d] = state[i].momentum_[d] / state[i].density_;
		pair.velocityJ_[d] = state[j].momentum_[d] / state[j].density_;
	}
	Real const speed = velocityModel.Evaluate(pair, environment);
	if (!std::isfinite(speed) || speed < 0) {
		return Status::invalidInput;
	}
	auto const outcome = thresholds.Evaluate(pair, speed, environment);
	if (outcome == CollisionOutcome::invalid) {
		return Status::invalidInput;
	}
	if (outcome == CollisionOutcome::none || speed == 0) {
		return Status::success;
	}
	Real const sigma = crossSection.Evaluate(pair, a, b, speed, environment);
	if (!std::isfinite(sigma) || sigma < 0) {
		return Status::invalidInput;
	}
	if (sigma == 0) {
		return Status::success;
	}
	Real rate = a.number_ * b.number_ * sigma * speed / ((i == j) ? 2 : 1);
	if (!std::isfinite(rate)) {
		// Use scaled multiplication to avoid intermediate overflow.
		int exponentA = 0;
		int exponentB = 0;
		int exponentArea = 0;
		int exponentSpeed = 0;
		Real const mantissa = std::frexp(a.number_, &exponentA) * std::frexp(b.number_, &exponentB) * std::frexp(sigma, &exponentArea) *
				      std::frexp(speed, &exponentSpeed);
		rate = std::ldexp(mantissa, exponentA + exponentB + exponentArea + exponentSpeed - ((i == j) ? 1 : 0));
	}
	if (!std::isfinite(rate)) {
		return Status::nonFinite;
	}
	if (rate == 0) {
		return Status::success;
	}
	result.coagulationRate_ += outcome == CollisionOutcome::coagulation ? rate : 0;
	result.shatteringRate_ += outcome == CollisionOutcome::shattering ? rate : 0;
	result.massLoss_[i] += rate * pair.massI_;
	result.massLoss_[j] += rate * pair.massJ_;
	AccumulateBinSource(result.bins_[i], -rate, -rate * pair.massI_, pair.velocityI_);
	AccumulateBinSource(result.bins_[j], -rate, -rate * pair.massJ_, pair.velocityJ_);
	if (outcome == CollisionOutcome::coagulation) {
		amrex::GpuArray<Real, 3> centerVelocity{};
		for (int d = 0; d < 3; ++d) {
			centerVelocity[d] = (pair.massI_ * pair.velocityI_[d] + pair.massJ_ * pair.velocityJ_[d]) / (pair.massI_ + pair.massJ_);
		}
		return DepositPoint<N>(massEdges, pair.massI_ + pair.massJ_, rate, centerVelocity, result);
	}
	for (int parent = 0; parent < 2; ++parent) {
		auto const products = fragments.Evaluate(pair, parent, speed, grid);
		auto const status =
		    DepositFragments<N>(products, fragments.beta, parent == 0 ? pair.velocityI_ : pair.velocityJ_, rate, grid, massEdges, result);
		if (status != Status::success) {
			return status;
		}
	}
	return Status::success;
}

AMREX_GPU_HOST_DEVICE inline void AddScaled(BinState &target, BinState const &value, Real weight)
{
	target.number_ += weight * value.number_;
	target.density_ += weight * value.density_;
	for (int d = 0; d < 3; ++d) {
		target.momentum_[d] += weight * value.momentum_[d];
	}
}

template <int N> AMREX_GPU_HOST_DEVICE void AccumulateWeightedSource(CollisionSource<N> &target, CollisionSource<N> const &value, Real weight)
{
	for (int k = 0; k < N; ++k) {
		AddScaled(target.bins_[k], value.bins_[k], weight);
		target.massLoss_[k] += weight * value.massLoss_[k];
	}
	AddScaled(target.below_, value.below_, weight);
	AddScaled(target.above_, value.above_, weight);
	target.escapedKineticEnergy_ += weight * value.escapedKineticEnergy_;
	target.coagulationRate_ += weight * value.coagulationRate_;
	target.shatteringRate_ += weight * value.shatteringRate_;
}
} // namespace detail

// Reconstruct each bin and cache its moments once; all pairs use the same input state.
template <int N, typename VelocityModel, typename CrossSectionModel, typename ThresholdModel, typename FragmentModel>
AMREX_GPU_HOST_DEVICE auto ComputeCollisionSource(amrex::GpuArray<BinState, N> const &state, GrainGrid<N> const &grid, ReconstructionOptions const &options,
						  VelocityModel const &velocity, CrossSectionModel const &geometry, ThresholdModel const &thresholds,
						  FragmentModel const &fragments, CollisionEnvironment const &environment = {}) -> CollisionSource<N>
{
	CollisionSource<N> result;
	if (!grid.IsValid()) {
		return result;
	}
	amrex::GpuArray<BinMoments, N> moments{};
	for (int k = 0; k < N; ++k) {
		auto const r = ReconstructBin(state[k], {grid.edges_[k], grid.edges_[k + 1], grid.grainDensity_}, options);
		result.status_ = r.status_;
		if (r.status_ != Status::success) {
			return result;
		}
		result.endpointApproximations_ += r.endpointApproximation_ ? 1 : 0;
		result.boundaryRoundoffs_ += r.boundaryRoundoff_ ? 1 : 0;
		result.status_ = ComputeMoments(r.spectrum_, moments[k]);
		if (result.status_ != Status::success) {
			return result;
		}
	}
	auto const massEdges = detail::MassEdges(grid);
	for (int i = 0; i < N; ++i) {
		for (int j = i; j < N; ++j) {
			result.status_ = detail::AccumulatePairSource<N>(state, grid, i, j, moments[i], moments[j], velocity, geometry, thresholds, fragments,
									 environment, massEdges, result);
			if (result.status_ != Status::success) {
				return result;
			}
		}
	}
	for (int k = -1; k <= N; ++k) {
		// NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): select the bin or either out-of-grid tail.
		auto const &value = k == -1 ? result.below_ : (k == N ? result.above_ : result.bins_[k]);
		if (!std::isfinite(value.number_) || !std::isfinite(value.density_) || (k >= 0 && k < N && !std::isfinite(result.massLoss_[k]))) {
			result.status_ = Status::nonFinite;
			return result;
		}
		for (int d = 0; d < 3; ++d) {
			if (!std::isfinite(value.momentum_[d])) {
				result.status_ = Status::nonFinite;
				return result;
			}
		}
	}
	if (!std::isfinite(result.coagulationRate_) || !std::isfinite(result.shatteringRate_) || !std::isfinite(result.escapedKineticEnergy_)) {
		result.status_ = Status::nonFinite;
		return result;
	}
	result.status_ = Status::success;
	return result;
}

enum class Integrator : std::uint8_t { euler, ssprk2 };
struct EvolutionOptions {
	Integrator integrator_ = Integrator::ssprk2;
	Real safetyFactor_ = 0.1;
	Real maxStep_ = std::numeric_limits<Real>::max();
	int maxSubsteps_ = 10000;
	int maxRetries_ = 20;
};

enum class EvolutionFailure : int { none, source, substepLimit, retryLimit, stalledTime };

struct EvolutionResult {
	Status status_ = Status::invalidInput;
	// Escape below/above the size grid integrated over dt (per unit volume).
	BinState below_{};
	BinState above_{};
	Real escapedKineticEnergy_ = 0; // Resolved kinetic energy leaving the size grid per volume, integrated over dt.
	Real coagulationEvents_ = 0;
	Real shatteringEvents_ = 0;
	EvolutionFailure failure_ = EvolutionFailure::none;
	Real failureTime_ = 0; // Local time reached before failure; the input state is unchanged.
	int substeps_ = 0;
	int retries_ = 0;
	Real minAcceptedStep_ = std::numeric_limits<Real>::max();
	Real maxAcceptedStep_ = 0;
	// Counts of special reconstruction treatments in accepted source evaluations.
	int endpointApproximations_ = 0;
	int boundaryRoundoffs_ = 0;
};

namespace detail
{
template <int N>
AMREX_GPU_HOST_DEVICE auto CollisionLossStepLimit(amrex::GpuArray<BinState, N> const &state, CollisionSource<N> const &source, Real safety, Real limit) -> Real
{
	for (int k = 0; k < N; ++k) {
		if (source.massLoss_[k] > 0) {
			Real const h = safety * state[k].density_ / source.massLoss_[k];
			limit = h < limit ? h : limit;
		}
	}
	return limit;
}

template <int N>
AMREX_GPU_HOST_DEVICE auto HasReconstructibleMoments(amrex::GpuArray<BinState, N> const &state, GrainGrid<N> const &grid, ReconstructionOptions const &options)
    -> bool
{
	for (int k = 0; k < N; ++k) {
		if (ReconstructBin(state[k], {grid.edges_[k], grid.edges_[k + 1], grid.grainDensity_}, options).status_ != Status::success) {
			return false;
		}
	}
	return true;
}
} // namespace detail

// Evolve local grain collisions over dt with fixed collision-model parameters.
// Leave the input state unchanged if the update fails.
template <int N, typename VelocityModel, typename CrossSectionModel, typename ThresholdModel, typename FragmentModel>
AMREX_GPU_HOST_DEVICE auto AdvanceCollisions(amrex::GpuArray<BinState, N> &state, GrainGrid<N> const &grid, Real dt,
					     ReconstructionOptions const &reconstruction, EvolutionOptions const &options, VelocityModel const &velocity,
					     CrossSectionModel const &geometry, ThresholdModel const &thresholds, FragmentModel const &fragments,
					     CollisionEnvironment const &environment = {}) -> EvolutionResult
{
	EvolutionResult result;
	if (!std::isfinite(dt) || dt < 0 || !std::isfinite(options.safetyFactor_) || options.safetyFactor_ <= 0 || options.safetyFactor_ > 1 ||
	    !std::isfinite(options.maxStep_) || options.maxStep_ <= 0 || options.maxSubsteps_ <= 0 || options.maxRetries_ < 0 ||
	    (options.integrator_ != Integrator::euler && options.integrator_ != Integrator::ssprk2)) {
		return result;
	}
	auto current = state;
	Real time = 0;
	auto fail = [&](Status status, EvolutionFailure reason) {
		EvolutionResult failure;
		failure.status_ = status;
		failure.failure_ = reason;
		failure.failureTime_ = time;
		failure.substeps_ = result.substeps_;
		failure.retries_ = result.retries_;
		return failure;
	};
	while (time < dt) {
		if (result.substeps_ == options.maxSubsteps_) {
			return fail(Status::noConvergence, EvolutionFailure::substepLimit);
		}
		auto const first = ComputeCollisionSource<N>(current, grid, reconstruction, velocity, geometry, thresholds, fragments, environment);
		if (first.status_ != Status::success) {
			return fail(first.status_, EvolutionFailure::source);
		}
		Real const remaining = dt - time;
		Real h = detail::CollisionLossStepLimit<N>(current, first, options.safetyFactor_, remaining < options.maxStep_ ? remaining : options.maxStep_);
		bool accepted = false;
		for (int retry = 0; retry <= options.maxRetries_; ++retry) {
			if (!(h > 0) || time + h == time) {
				break;
			}
			auto candidate = current;
			for (int k = 0; k < N; ++k) {
				detail::AddScaled(candidate[k], first.bins_[k], h);
			}
			CollisionSource<N> averagedSource = first;
			bool valid = detail::HasReconstructibleMoments<N>(candidate, grid, reconstruction);
			if (valid && options.integrator_ == Integrator::ssprk2) {
				auto const second =
				    ComputeCollisionSource<N>(candidate, grid, reconstruction, velocity, geometry, thresholds, fragments, environment);
				valid =
				    second.status_ == Status::success && detail::CollisionLossStepLimit<N>(candidate, second, options.safetyFactor_, h) >= h;
				if (valid) {
					for (int k = 0; k < N; ++k) {
						detail::AddScaled(candidate[k], second.bins_[k], h);
					}
					valid = detail::HasReconstructibleMoments<N>(candidate, grid, reconstruction);
					for (int k = 0; k < N; ++k) {
						BinState combined{};
						detail::AddScaled(combined, current[k], 0.5);
						detail::AddScaled(combined, candidate[k], 0.5);
						candidate[k] = combined;
					}
					averagedSource = {};
					detail::AccumulateWeightedSource(averagedSource, first, 0.5);
					detail::AccumulateWeightedSource(averagedSource, second, 0.5);
					averagedSource.endpointApproximations_ = first.endpointApproximations_ + second.endpointApproximations_;
					averagedSource.boundaryRoundoffs_ = first.boundaryRoundoffs_ + second.boundaryRoundoffs_;
					valid = valid && detail::HasReconstructibleMoments<N>(candidate, grid, reconstruction);
				}
			}
			if (valid) {
				current = candidate;
				detail::AddScaled(result.below_, averagedSource.below_, h);
				detail::AddScaled(result.above_, averagedSource.above_, h);
				result.escapedKineticEnergy_ += h * averagedSource.escapedKineticEnergy_;
				result.coagulationEvents_ += h * averagedSource.coagulationRate_;
				result.shatteringEvents_ += h * averagedSource.shatteringRate_;
				result.endpointApproximations_ += averagedSource.endpointApproximations_;
				result.boundaryRoundoffs_ += averagedSource.boundaryRoundoffs_;
				time = h == remaining ? dt : time + h;
				result.minAcceptedStep_ = std::min(result.minAcceptedStep_, h);
				result.maxAcceptedStep_ = std::max(result.maxAcceptedStep_, h);
				++result.substeps_;
				accepted = true;
				break;
			}
			h *= 0.5;
			++result.retries_;
		}
		if (!accepted) {
			return fail(Status::noConvergence, (!(h > 0) || time + h == time) ? EvolutionFailure::stalledTime : EvolutionFailure::retryLimit);
		}
	}
	state = current;
	result.status_ = Status::success;
	return result;
}

struct MaterialParameters {
	Real grainDensity_ = 0;
	RelativeVelocity velocity_{};
	CollisionThreshold thresholds_{};
	ShatteringFragments fragments_{};
};

template <typename problem_t> struct MaterialConfiguration {
	using Traits = DustGsdTraits<problem_t>;
	static constexpr int nMaterials = Traits::nMaterials;
	static_assert(nMaterials > 0 && Traits::binsPerMaterial.size() == nMaterials);
	static_assert([] {
		for (auto n : Traits::binsPerMaterial) {
			if (n <= 0) {
				return false;
			}
		}
		return true;
	}());
	template <int S> static constexpr auto Offset() -> int
	{
		int offset = 0;
		for (int s = 0; s < S; ++s) {
			offset += Traits::binsPerMaterial[s];
		}
		return offset;
	}
	static constexpr int nGroups = Offset<nMaterials>();
	static_assert(nGroups == Physics_Traits<problem_t>::nDustGroups);
	amrex::GpuArray<Real, nGroups + nMaterials> edges_{}; // Concatenated material grids, including each upper edge.
	amrex::GpuArray<MaterialParameters, nMaterials> materials_{};

	template <int S> AMREX_GPU_HOST_DEVICE auto Grid() const -> GrainGrid<Traits::binsPerMaterial[S]>
	{
		constexpr int bins = Traits::binsPerMaterial[S];
		GrainGrid<bins> grid;
		grid.grainDensity_ = materials_[S].grainDensity_;
		for (int b = 0; b <= bins; ++b) {
			grid.edges_[b] = edges_[Offset<S>() + S + b];
		}
		return grid;
	}
};

template <int M> struct MaterialEvolutionResult {
	Status status_ = Status::invalidInput;
	int failedMaterial_ = -1;
	EvolutionResult failure_{};
	amrex::GpuArray<EvolutionResult, M> materials_{};
};

namespace detail
{
template <int S, typename problem_t, typename CrossSectionModel>
AMREX_GPU_HOST_DEVICE auto
AdvanceMaterialCandidates(amrex::GpuArray<BinState, MaterialConfiguration<problem_t>::nGroups> &candidate, MaterialConfiguration<problem_t> const &config,
			  Real dt, ReconstructionOptions const &reconstruction, EvolutionOptions const &options, CrossSectionModel const &geometry,
			  CollisionEnvironment const &environment, MaterialEvolutionResult<MaterialConfiguration<problem_t>::nMaterials> &result) -> Status
{
	constexpr int bins = DustGsdTraits<problem_t>::binsPerMaterial[S];
	constexpr int offset = MaterialConfiguration<problem_t>::template Offset<S>();
	amrex::GpuArray<BinState, bins> local{};
	for (int b = 0; b < bins; ++b) {
		local[b] = candidate[offset + b];
	}
	auto const &material = config.materials_[S];
	auto const advanced = AdvanceCollisions<bins>(local, config.template Grid<S>(), dt, reconstruction, options, material.velocity_, geometry,
						      material.thresholds_, material.fragments_, environment);
	if (advanced.status_ != Status::success) {
		result.failedMaterial_ = S;
		result.failure_ = advanced;
		return advanced.status_;
	}
	result.materials_[S] = advanced;
	for (int b = 0; b < bins; ++b) {
		candidate[offset + b] = local[b];
	}
	if constexpr (S + 1 < MaterialConfiguration<problem_t>::nMaterials) {
		return AdvanceMaterialCandidates<S + 1>(candidate, config, dt, reconstruction, options, geometry, environment, result);
	}
	return Status::success;
}
} // namespace detail

// Update the input only after every material has advanced successfully.
template <typename problem_t, typename CrossSectionModel = MomentAveragedCrossSection>
AMREX_GPU_HOST_DEVICE auto AdvanceMaterialCollisions(amrex::GpuArray<BinState, MaterialConfiguration<problem_t>::nGroups> &state,
						     MaterialConfiguration<problem_t> const &config, Real dt, ReconstructionOptions const &reconstruction,
						     EvolutionOptions const &options, CrossSectionModel const &geometry = {},
						     CollisionEnvironment const &environment = {})
    -> MaterialEvolutionResult<MaterialConfiguration<problem_t>::nMaterials>
{
	MaterialEvolutionResult<MaterialConfiguration<problem_t>::nMaterials> result;
	auto candidate = state;
	result.status_ = detail::AdvanceMaterialCandidates<0>(candidate, config, dt, reconstruction, options, geometry, environment, result);
	if (result.status_ == Status::success) {
		state = candidate;
	} else {
		result.materials_ = {}; // Discard all materials' integrated losses when any material fails.
	}
	return result;
}
} // namespace quokka::dust::gsd
#endif
