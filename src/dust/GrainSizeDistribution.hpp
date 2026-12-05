// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file GrainSizeDistribution.hpp
/// \brief Defines grain-size moments and nonnegative power-law reconstruction.

#ifndef GRAIN_SIZE_DISTRIBUTION_HPP_
#define GRAIN_SIZE_DISTRIBUTION_HPP_

#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

#include "AMReX_Array.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

namespace quokka::dust::gsd
{
using Real = amrex::Real;
constexpr Real pi = std::numbers::pi_v<Real>;

enum class Status : std::uint8_t { success, invalidInput, invalidState, noConvergence, nonFinite };
enum class SpectrumKind : std::uint8_t { empty, powerLaw, point };

// All quantities use code units. N: L^-3, rho: M L^-3, momentum: M L^-2 T^-1.
struct BinState {
	Real number_ = 0;
	Real density_ = 0;
	amrex::GpuArray<Real, 3> momentum_{};
};

// Radius limits [L] and single-material internal density [M L^-3].
struct BinGeometry {
	Real lower_ = 0;
	Real upper_ = 0;
	Real grainDensity_ = 0;
};

struct ReconstructionOptions {
	// Require the reconstructed mean grain mass to match the input,
	// both relative to the bin mass range and to the input mean mass.
	Real momentTolerance_ = std::numeric_limits<Real>::epsilon() > 1.e-12 ? 32 * std::numeric_limits<Real>::epsilon() : static_cast<Real>(1.e-12);
	Real endpointTolerance_ = 64 * std::numeric_limits<Real>::epsilon();
	int maxIterations_ = 160;
};

struct Reconstruction {
	SpectrumKind kind_ = SpectrumKind::empty;
	Real number_ = 0;
	Real lower_ = 0;
	Real upper_ = 0;
	// With y=log(a/lower)/log(upper/lower), the number measure is proportional to exp(slope*y) dy.
	// The usual radius-space exponent beta is 1 - slope/log(upper/lower).
	Real slope_ = 0;
	Real pointRadius_ = 0;
};

struct ReconstructionResult {
	Reconstruction spectrum_{};
	Status status_ = Status::invalidInput;
	bool endpointApproximation_ = false;
	// The input mean mass was slightly outside the bin bounds
	// due to roundoff and was placed at the nearest boundary.
	// The input state is unchanged.
	bool boundaryRoundoff_ = false;
};

struct MomentResult {
	Real value_ = 0;
	Status status_ = Status::invalidInput;
};

// M_r = integral a^r n(a) da, with units L^(r-3).
struct BinMoments {
	Real number_ = 0;
	Real first_ = 0;
	Real second_ = 0;
	Real third_ = 0;
};

AMREX_GPU_HOST_DEVICE inline auto MassCoefficient(Real grainDensity) -> Real { return (4 * pi / 3) * grainDensity; }

namespace detail
{
// log(integral_0^1 exp(t*y) dy); avoids overflow and cancellation near t=0.
AMREX_GPU_HOST_DEVICE inline auto LogIntegral(Real t) -> Real
{
	if (std::abs(t) < 1.e-3) {
		Real const t2 = t * t;
		return t / 2 + t2 / 24 - t2 * t2 / 2880 + t2 * t2 * t2 / 181440;
	}
	if (t > 0) {
		return t + std::log(-std::expm1(-t)) - std::log(t);
	}
	return std::log(-std::expm1(t)) - std::log(-t);
}

// Computes log(I(t+k)/I(t)) for k >= 0, where I(t) = integral_0^1 exp(t*y) dy.
AMREX_GPU_HOST_DEVICE inline auto LogMoment(Real t, Real k) -> Real
{
	Real const u = t + k;
	if (std::abs(t) < static_cast<Real>(0.1) && std::abs(u) < static_cast<Real>(0.1)) {
		// Factor polynomial differences to avoid cancellation when k is small.
		Real const d2 = k * (2 * t + k);
		Real const t2 = t * t;
		Real const u2 = u * u;
		return k / 2 + d2 / 24 - d2 * (t2 + u2) / 2880 + d2 * (t2 * t2 + t2 * u2 + u2 * u2) / 181440;
	}
	// Overlap the series and stable formulas to avoid cancellation near branch boundaries.
	if (t > static_cast<Real>(0.05) && u > static_cast<Real>(0.05)) {
		return k - std::log1p(k / t) + std::log1p(std::exp(-t) * (-std::expm1(-k)) / (-std::expm1(-t)));
	}
	if (t < static_cast<Real>(-0.05) && u < static_cast<Real>(-0.05)) {
		return -std::log1p(k / t) + std::log1p(std::exp(u) * std::expm1(-k) / (-std::expm1(t)));
	}
	return LogIntegral(t + k) - LogIntegral(t);
}

AMREX_GPU_HOST_DEVICE inline auto MeanPosition(Real slope, Real logWidth) -> Real
{
	return std::expm1(LogMoment(slope, 3 * logWidth)) / std::expm1(3 * logWidth);
}
// Check mean grain mass against the bin bounds, allowing roundoff at either endpoint.
AMREX_GPU_HOST_DEVICE inline auto IsMeanMassInBounds(Real meanMass, Real minMass, Real maxMass) -> bool
{
	Real const tolerance = 8 * std::numeric_limits<Real>::epsilon();
	return std::isfinite(meanMass) && meanMass - minMass >= -tolerance * minMass && maxMass - meanMass >= -tolerance * maxMass;
}
} // namespace detail

// Reconstruct the size distribution from the bin number and mass densities.
// Slight violations of the bin mass bounds due to roundoff are allowed; larger ones are rejected.
AMREX_GPU_HOST_DEVICE inline auto ReconstructBin(BinState const &state, BinGeometry const &bin, ReconstructionOptions const &options = {})
    -> ReconstructionResult
{
	ReconstructionResult result;
	if (!std::isfinite(bin.lower_) || !std::isfinite(bin.upper_) || !std::isfinite(bin.grainDensity_) || bin.lower_ <= 0 || bin.upper_ <= bin.lower_ ||
	    bin.grainDensity_ <= 0 || !std::isfinite(options.momentTolerance_) || options.momentTolerance_ <= 0 || options.momentTolerance_ >= 1 ||
	    !std::isfinite(options.endpointTolerance_) || options.endpointTolerance_ < 0 || options.endpointTolerance_ >= 0.5 || options.maxIterations_ <= 0) {
		return result;
	}
	result.spectrum_.lower_ = bin.lower_;
	result.spectrum_.upper_ = bin.upper_;
	if (!std::isfinite(state.number_) || !std::isfinite(state.density_) || state.number_ < 0 || state.density_ < 0) {
		result.status_ = Status::invalidState;
		return result;
	}
	for (int d = 0; d < 3; ++d) {
		if (!std::isfinite(state.momentum_[d]) || (state.density_ == 0 && state.momentum_[d] != 0)) {
			result.status_ = Status::invalidState;
			return result;
		}
	}
	if (state.number_ == 0 || state.density_ == 0) {
		result.status_ = (state.number_ == 0 && state.density_ == 0) ? Status::success : Status::invalidState;
		return result;
	}
	Real const coefficient = MassCoefficient(bin.grainDensity_);
	Real const minMass = coefficient * bin.lower_ * bin.lower_ * bin.lower_;
	Real const maxMass = coefficient * bin.upper_ * bin.upper_ * bin.upper_;
	Real meanMass = state.density_ / state.number_;
	if (!std::isfinite(minMass) || !std::isfinite(maxMass) || !std::isfinite(meanMass) || minMass <= 0 || maxMass <= minMass) {
		result.status_ = Status::nonFinite;
		return result;
	}
	if (meanMass < minMass || meanMass > maxMass) {
		Real const boundary = meanMass < minMass ? minMass : maxMass;
		if (!detail::IsMeanMassInBounds(meanMass, minMass, maxMass)) {
			result.status_ = Status::invalidState;
			return result;
		}
		meanMass = boundary;
		result.boundaryRoundoff_ = true;
	}
	Real const position = (meanMass - minMass) / (maxMass - minMass);
	result.spectrum_.number_ = state.number_;
	if (position <= options.endpointTolerance_ || 1 - position <= options.endpointTolerance_) {
		result.spectrum_.kind_ = SpectrumKind::point;
		if (position == 0) {
			result.spectrum_.pointRadius_ = bin.lower_;
		} else if (position == 1) {
			result.spectrum_.pointRadius_ = bin.upper_;
		} else {
			result.spectrum_.pointRadius_ = std::cbrt(meanMass / coefficient);
		}
		result.endpointApproximation_ = (position != 0 && position != 1);
		result.status_ = Status::success;
		return result;
	}
	Real const width = std::log1p((bin.upper_ - bin.lower_) / bin.lower_);
	Real const massSpan = std::expm1(3 * width);
	Real left = -1;
	Real right = 1;
	for (int k = 0; k < 64 && detail::MeanPosition(left, width) > position; ++k) {
		left *= 2;
	}
	for (int k = 0; k < 64 && detail::MeanPosition(right, width) < position; ++k) {
		right *= 2;
	}
	result.status_ = Status::noConvergence;
	for (int k = 0; k < options.maxIterations_; ++k) {
		Real const slope = (left + right) / 2;
		Real const value = detail::MeanPosition(slope, width);
		if (!std::isfinite(value)) {
			result.status_ = Status::nonFinite;
			return result;
		}
		Real const massError = std::abs(value - position) * massSpan / (1 + position * massSpan);
		if (std::abs(value - position) <= options.momentTolerance_ && massError <= options.momentTolerance_) {
			result.spectrum_.kind_ = SpectrumKind::powerLaw;
			result.spectrum_.slope_ = slope;
			result.status_ = Status::success;
			return result;
		}
		if (value < position) {
			left = slope;
		} else {
			right = slope;
		}
	}
	return result;
}

// Integrate a nonnegative integer radius moment over [lower, upper).
// includeUpper includes a point spectrum at the upper boundary.
// The integration bounds may extend beyond the reconstructed bin.
// Requires a successful reconstruction.
AMREX_GPU_HOST_DEVICE inline auto IntegrateMoment(Reconstruction const &spectrum, int order, Real lower, Real upper, bool includeUpper = false) -> MomentResult
{
	MomentResult result;
	if (order < 0 || !std::isfinite(lower) || !std::isfinite(upper) || lower <= 0 || upper < lower) {
		return result;
	}
	result.status_ = Status::success;
	if (spectrum.kind_ == SpectrumKind::empty || upper == lower) {
		return result;
	}
	if (spectrum.kind_ == SpectrumKind::point) {
		Real const a = spectrum.pointRadius_;
		if (a >= lower && (a < upper || (includeUpper && a == upper))) {
			result.value_ = spectrum.number_ * std::pow(a, order);
		}
	} else {
		Real const lo = (lower > spectrum.lower_) ? lower : spectrum.lower_;
		Real const hi = (upper < spectrum.upper_) ? upper : spectrum.upper_;
		if (hi <= lo) {
			return result;
		}
		Real const width = std::log1p((spectrum.upper_ - spectrum.lower_) / spectrum.lower_);
		Real const k = order * width;
		Real logRatio = detail::LogMoment(spectrum.slope_, k);
		if (lo != spectrum.lower_ || hi != spectrum.upper_) {
			Real const dy = std::log1p((hi - lo) / lo) / width;
			Real const t = spectrum.slope_ + k;
			if (t > static_cast<Real>(0.1)) {
				// Use the upper boundary to avoid cancellation for large positive t.
				Real const distance =
				    hi > spectrum.upper_ / 2 ? std::log1p((hi - spectrum.upper_) / spectrum.upper_) : std::log(hi) - std::log(spectrum.upper_);
				logRatio += t * (distance / width) + std::log(-std::expm1(-t * dy)) - std::log(-std::expm1(-t));
			} else {
				Real const y = std::log1p((lo - spectrum.lower_) / spectrum.lower_) / width;
				if (t < static_cast<Real>(-0.1)) {
					logRatio += t * y + std::log(-std::expm1(t * dy)) - std::log(-std::expm1(t));
				} else {
					logRatio += t * y + std::log(dy) + detail::LogIntegral(t * dy) - detail::LogIntegral(t);
				}
			}
		}
		result.value_ = spectrum.number_ * std::exp(order * std::log(spectrum.lower_) + logRatio);
	}
	if (!std::isfinite(result.value_) || result.value_ < 0) {
		result.status_ = Status::nonFinite;
	}
	return result;
}

AMREX_GPU_HOST_DEVICE inline auto ComputeMoments(Reconstruction const &spectrum, BinMoments &moments) -> Status
{
	BinMoments candidate;
	candidate.number_ = spectrum.number_;
	amrex::GpuArray<Real *, 3> outputs = {&candidate.first_, &candidate.second_, &candidate.third_};
	for (int order = 1; order <= 3; ++order) {
		auto const value = IntegrateMoment(spectrum, order, spectrum.lower_, spectrum.upper_, true);
		if (value.status_ != Status::success) {
			return value.status_;
		}
		*outputs[order - 1] = value.value_;
	}
	moments = candidate;
	return Status::success;
}
// Effective grain radius M_3/M_2 for mass-weighted drag when the stopping rate is proportional to 1/a.
// Requires a successful reconstruction; returns zero for empty bins.
AMREX_GPU_HOST_DEVICE inline auto ComputeDragRadius(Reconstruction const &spectrum) -> Real
{
	if (spectrum.kind_ == SpectrumKind::empty) {
		return 0;
	}
	if (spectrum.kind_ == SpectrumKind::point) {
		return spectrum.pointRadius_;
	}
	Real const width = std::log1p((spectrum.upper_ - spectrum.lower_) / spectrum.lower_);
	return spectrum.lower_ * std::exp(detail::LogMoment(spectrum.slope_ + 2 * width, width));
}
} // namespace quokka::dust::gsd
#endif
