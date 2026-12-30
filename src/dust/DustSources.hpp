// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file DustSources.hpp
/// \brief Defines source-term integrators for dust-gas drag and dust Lorentz forces.
///

#include "AMReX_Math.H"
#include "AMReX_MultiFab.H"
#include "AMReX_SmallMatrix.H"
#include "dust/DustRuntimeParams.hpp"
#include "hydro/hydro_system.hpp"
#include "physics_info.hpp"
#include "util/ArrayView.hpp"
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

template <typename problem_t> class DustSources
{
      public:
	static constexpr int nscalars_ = Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int nMassScalars_ = Physics_Traits<problem_t>::numMassScalars;
	static constexpr int nHydroScalars_ = Physics_NumVars::numHydroVars + nscalars_;
	static constexpr int numDustVars_ = Physics_Indices<problem_t>::numDustVarsPerGroup; // number of dust variables for each dust group
	static constexpr int nDustGroups_ = Physics_Traits<problem_t>::nDustGroups;
	static constexpr int nMomentumComponents_ = 3;

	enum consVarIndex { // NOLINT
		density_index = Physics_Indices<problem_t>::hydroFirstIndex,
		x1Momentum_index,
		x2Momentum_index,
		x3Momentum_index,
		energy_index,
		internalEnergy_index, // auxiliary internal energy (rho * e)
		scalar0_index	      // first passive scalar (only present if nscalars > 0!)
	};

	enum primVarIndex { // NOLINT
		primDensity_index = 0,
		x1Velocity_index,
		x2Velocity_index,
		x3Velocity_index,
		pressure_index,
		primEint_index,	   // auxiliary internal energy (rho * e)
		primScalar0_index, // first passive scalar (only present if nscalars > 0!)
	};

	enum dustVarIndex { // NOLINT
		dustDensity_index = Physics_Indices<problem_t>::dustFirstIndex,
		x1DustMomentum_index,
		x2DustMomentum_index,
		x3DustMomentum_index
	};

	static constexpr int primDustFirstIndex = primScalar0_index + nscalars_;
	enum primDustVarIndex { primDustDensity_index = primDustFirstIndex, x1DustVelocity_index, x2DustVelocity_index, x3DustVelocity_index }; // NOLINT
	using Vec3 = amrex::SmallVector<amrex::Real, nMomentumComponents_>;

	struct ReducedOperator {
		amrex::Real coeffPerpendicular;
		amrex::Real coeffCross;
		amrex::Real coeffParallel;

		AMREX_GPU_HOST_DEVICE auto operator+(ReducedOperator const &rhs) const -> ReducedOperator
		{
			return {coeffPerpendicular + rhs.coeffPerpendicular, coeffCross + rhs.coeffCross, coeffParallel + rhs.coeffParallel};
		}

		AMREX_GPU_HOST_DEVICE auto operator-(ReducedOperator const &rhs) const -> ReducedOperator
		{
			return {coeffPerpendicular - rhs.coeffPerpendicular, coeffCross - rhs.coeffCross, coeffParallel - rhs.coeffParallel};
		}

		AMREX_GPU_HOST_DEVICE auto operator*(ReducedOperator const &rhs) const -> ReducedOperator
		{
			ReducedOperator result{};
			result.coeffPerpendicular = coeffPerpendicular * rhs.coeffPerpendicular - coeffCross * rhs.coeffCross;
			result.coeffCross = coeffPerpendicular * rhs.coeffCross + coeffCross * rhs.coeffPerpendicular;
			result.coeffParallel = coeffParallel * rhs.coeffParallel;
			return result;
		}

		AMREX_GPU_HOST_DEVICE auto operator*(amrex::Real scale) const -> ReducedOperator
		{
			return {scale * coeffPerpendicular, scale * coeffCross, scale * coeffParallel};
		}

		friend AMREX_GPU_HOST_DEVICE auto operator*(amrex::Real scale, ReducedOperator const &op) -> ReducedOperator { return op * scale; }

		[[nodiscard]] AMREX_GPU_HOST_DEVICE auto inverse() const -> ReducedOperator
		{
			amrex::Real const denom_perp = coeffPerpendicular * coeffPerpendicular + coeffCross * coeffCross;
			AMREX_ASSERT(denom_perp > 0.0);
			AMREX_ASSERT(std::abs(coeffParallel) > 0.0);
			return {coeffPerpendicular / denom_perp, -coeffCross / denom_perp, amrex::Real{1} / coeffParallel};
		}

		[[nodiscard]] AMREX_GPU_HOST_DEVICE auto apply(Vec3 const &x, Vec3 const &b_hat) const -> Vec3
		{
			amrex::Real const x_parallel = b_hat.dot(x);
			Vec3 result = Vec3::Zero();
			result[0] = coeffPerpendicular * (x[0] - x_parallel * b_hat[0]) + coeffCross * (x[1] * b_hat[2] - x[2] * b_hat[1]) +
				    coeffParallel * x_parallel * b_hat[0];
			result[1] = coeffPerpendicular * (x[1] - x_parallel * b_hat[1]) + coeffCross * (x[2] * b_hat[0] - x[0] * b_hat[2]) +
				    coeffParallel * x_parallel * b_hat[1];
			result[2] = coeffPerpendicular * (x[2] - x_parallel * b_hat[2]) + coeffCross * (x[0] * b_hat[1] - x[1] * b_hat[0]) +
				    coeffParallel * x_parallel * b_hat[2];
			return result;
		}
	};

	struct DustStageAffineOperators {
		ReducedOperator P1;
		ReducedOperator P2;
		ReducedOperator X1;
		ReducedOperator X2;
		ReducedOperator Y1;
		ReducedOperator Y2;
	};

	struct GasStageRates {
		Vec3 k1;
		Vec3 k2;
	};

	struct GirkCoefficients {
		// NOLINTNEXTLINE(misc-confusable-identifiers)
		amrex::Real gamma1 = 0.0;
		amrex::Real gamma2 = 0.0;
		amrex::Real beta1 = 0.0;
		amrex::Real beta2 = 0.0;
		amrex::Real b = 0.0;
	};

	struct DustCoefficientState {
		amrex::Real rhoGas = 0;
		amrex::GpuArray<amrex::Real, nDustGroups_> rhoDust{};
		amrex::GpuArray<amrex::Real, nDustGroups_> relativeVelocityMagnitude{};
		amrex::Real soundSpeed = 0;
		// Spectrum-averaged drag radius [L] and grain material density [M/L^3]; unused by fixed-grain models.
		amrex::GpuArray<amrex::Real, nDustGroups_> dragRadius{};
		amrex::GpuArray<amrex::Real, nDustGroups_> grainDensity{};
	};
	AMREX_GPU_HOST_DEVICE static auto BuildDustCoefficientState(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d, Vec3 const &p_g,
								    amrex::GpuArray<Vec3, nDustGroups_> const &p_d, amrex::Real sound_speed,
								    amrex::GpuArray<amrex::Real, nDustGroups_> const &drag_radius = {},
								    amrex::GpuArray<amrex::Real, nDustGroups_> const &grain_density = {})
	    -> DustCoefficientState;

	// compute reciprocal of dust stopping time
	AMREX_GPU_HOST_DEVICE static auto ComputeReciprocalStoppingTime(DustCoefficientState const &state) -> amrex::GpuArray<amrex::Real, nDustGroups_>;

	static AMREX_GPU_HOST_DEVICE auto ComputeReciprocalStoppingTimeKwok(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> rho_d,
									    amrex::GpuArray<amrex::Real, nDustGroups_> rel_vel_mag, double cs,
									    amrex::GpuArray<amrex::Real, nDustGroups_> dust_grain_radius,
									    amrex::GpuArray<amrex::Real, nDustGroups_> dust_grain_density,
									    bool enable_supersonic_correction) -> amrex::GpuArray<amrex::Real, nDustGroups_>;
	AMREX_GPU_HOST_DEVICE static auto ComputeReciprocalStoppingTimeKwokGsd(DustCoefficientState const &state, bool enable_supersonic_correction)
	    -> amrex::GpuArray<amrex::Real, nDustGroups_>
	{
		return ComputeReciprocalStoppingTimeKwok(state.rhoGas, state.rhoDust, state.relativeVelocityMagnitude, state.soundSpeed, state.dragRadius,
							 state.grainDensity, enable_supersonic_correction);
	}
	AMREX_GPU_HOST_DEVICE static auto ComputeSoundSpeedFromGasState(amrex::Real rho_g, amrex::Real thermal_energy,
									amrex::GpuArray<amrex::Real, nMassScalars_> const &massScalars) -> amrex::Real;
	AMREX_GPU_HOST_DEVICE static auto BuildCellCenteredMagneticField(int i, int j, int k,
									 std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &cons_fc) -> Vec3;
	// compute dimensionless charge-to-mass ratio xi_i = q_i L_0 sqrt(rho_0) / (m_i c), where q_i is the Heaviside--Lorentz charge
	AMREX_GPU_HOST_DEVICE static auto ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const &state)
	    -> amrex::GpuArray<amrex::Real, nDustGroups_>;
	AMREX_GPU_HOST_DEVICE static auto ComputeDustStageAffineOperators(amrex::Real alpha1, amrex::Real omega_L1, amrex::Real alpha2, amrex::Real omega_L2,
									  amrex::Real epsilon, amrex::Real dt,
									  // NOLINTNEXTLINE(misc-confusable-identifiers)
									  amrex::Real gamma1, amrex::Real gamma2, amrex::Real beta1, amrex::Real beta2)
	    -> DustStageAffineOperators;
	AMREX_GPU_HOST_DEVICE static auto SolveGasStageRates(amrex::GpuArray<DustStageAffineOperators, nDustGroups_> const &ops,
							     amrex::GpuArray<Vec3, nDustGroups_> const &q_n, Vec3 const &b_hat) -> GasStageRates;
	struct EnergyDecomposition {
		amrex::Real dragHeating;
		amrex::Real dragResidual;
		amrex::Real OmegaResidual;
	};
	// Drag heating rates and stage-rate inner products in the kinetic-energy metric.
	// Symmetric Gram matrices are stored in the order (11, 12, 22).
	// Used for RK stage and final energy reconstruction.
	struct EnergyProducts {
		amrex::GpuArray<amrex::Real, 2> dragHeatingRates{};
		amrex::GpuArray<amrex::Real, 3> fullGram{};
		amrex::GpuArray<amrex::Real, 3> dragGram{};
		AMREX_GPU_HOST_DEVICE auto evaluate(GirkCoefficients const &c, amrex::Real weight1, amrex::Real weight2, amrex::Real h) const
		    -> EnergyDecomposition
		{
			amrex::Real const m11 = 2.0 * weight1 * c.gamma1 - weight1 * weight1;
			amrex::Real const m12 = weight1 * c.beta1 + weight2 * c.beta2 - weight1 * weight2;
			amrex::Real const m22 = 2.0 * weight2 * c.gamma2 - weight2 * weight2;
			amrex::Real const residual = 0.5 * h * h * (m11 * fullGram[0] + 2.0 * m12 * fullGram[1] + m22 * fullGram[2]);
			amrex::Real const drag_residual = 0.5 * h * h * (m11 * dragGram[0] + 2.0 * m12 * dragGram[1] + m22 * dragGram[2]);
			return {h * (weight1 * dragHeatingRates[0] + weight2 * dragHeatingRates[1]), drag_residual, residual - drag_residual};
		}
	};
	AMREX_GPU_HOST_DEVICE static auto
	ComputeEnergyProducts(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d, Vec3 const &pg1, Vec3 const &pg2,
			      amrex::GpuArray<Vec3, nDustGroups_> const &pd1, amrex::GpuArray<Vec3, nDustGroups_> const &pd2,
			      amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha1, amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha2,
			      Vec3 const &kg1, Vec3 const &kg2, amrex::GpuArray<Vec3, nDustGroups_> const &kd1, amrex::GpuArray<Vec3, nDustGroups_> const &kd2)
	    -> EnergyProducts;
	struct SourceTimescales {
		amrex::Real fast;
		amrex::Real slow;
	};
	AMREX_GPU_HOST_DEVICE static auto SelectGirkCoefficients(quokka::dust::GirkScheme scheme, amrex::Real mixed_q = 0.5) -> GirkCoefficients;
	AMREX_GPU_HOST_DEVICE static auto SelectGirkScheme(amrex::Real dt_lev, SourceTimescales const &timescales) -> quokka::dust::GirkScheme;
	AMREX_GPU_HOST_DEVICE static auto ComputeSourceTimescales(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d,
								  amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha,
								  amrex::GpuArray<amrex::Real, nDustGroups_> const &omega) -> SourceTimescales;
	// Inverse stopping time and signed dimensionless charge-to-mass ratio for each dust group.
	struct DustCoefficients {
		amrex::GpuArray<amrex::Real, nDustGroups_> alpha{};
		amrex::GpuArray<amrex::Real, nDustGroups_> charge{};
	};
	using StageCoefficients = amrex::GpuArray<DustCoefficients, 2>;

	// Anderson history is local to one cell and C substep. Store the last evaluation and its transformed residual.
	struct AndersonHistory {
		StageCoefficients previous_evaluated{};
		StageCoefficients previous_residual{};
		bool valid = false;
	};
	AMREX_GPU_HOST_DEVICE static void accelerateCoefficients(StageCoefficients &guess, StageCoefficients const &evaluated, AndersonHistory &history,
								 amrex::Real dt, amrex::Real B_mag, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d);

	// Update conserved variables. GSD properties are prepared from the current spectrum.
	static void computeDustSource(amrex::MultiFab &consVar_cc_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &consVar_fc_mf, amrex::Real dt,
				      quokka::dust::GirkScheme requested_scheme, quokka::dust::CoefficientIterationConfig iteration_config,
				      bool print_dust_counter_, bool include_lorentz_force, quokka::dust::EnergyWeights energy_weights, bool use_dual_energy,
				      amrex::MultiFab const *gsd_properties);
};

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeReciprocalStoppingTime(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, nDustGroups_> alpha{};
	alpha.fill(0.0);
	return alpha;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::BuildDustCoefficientState(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d,
									     Vec3 const &p_g, amrex::GpuArray<Vec3, nDustGroups_> const &p_d,
									     amrex::Real sound_speed,
									     amrex::GpuArray<amrex::Real, nDustGroups_> const &drag_radius,
									     amrex::GpuArray<amrex::Real, nDustGroups_> const &grain_density)
    -> DustCoefficientState
{
	DustCoefficientState state{rho_g, rho_d, {}, sound_speed, drag_radius, grain_density};
	AMREX_ASSERT(rho_g > 0.0);
	Vec3 const v_g = (1.0 / rho_g) * p_g;
	for (int g = 0; g < nDustGroups_; ++g) {
		Vec3 v_d = Vec3::Zero();
		if (rho_d[g] > 0.0) {
			v_d = (1.0 / rho_d[g]) * p_d[g];
		}
		Vec3 const relative_velocity = v_d - v_g;
		state.relativeVelocityMagnitude[g] = std::sqrt(relative_velocity.dot(relative_velocity));
	}
	return state;
}

// compute reciprocal of physical dust stopping time following Kwok 1975 with optional supersonic correction
template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeReciprocalStoppingTimeKwok(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> rho_d,
										     amrex::GpuArray<amrex::Real, nDustGroups_> rel_vel_mag, double cs,
										     amrex::GpuArray<amrex::Real, nDustGroups_> dust_grain_radius,
										     amrex::GpuArray<amrex::Real, nDustGroups_> dust_grain_density,
										     bool enable_supersonic_correction)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, nDustGroups_> alpha{};

	AMREX_ASSERT(rho_g > 0.0);

	for (int g = 0; g < nDustGroups_; ++g) {
		if (rho_d[g] <= 0.0 || cs <= 0.0) {
			alpha[g] = 0.0;
			continue;
		}
		// compute stopping time t_s with/without supersonic correction
		amrex::Real const t_s_sub = std::sqrt(M_PI * ::quokka::EOS_Traits<problem_t>::gamma) * dust_grain_radius[g] * dust_grain_density[g] /
					    (2.0 * std::numbers::sqrt2 * rho_g * cs);
		amrex::Real const correction = 1.0 + static_cast<int>(enable_supersonic_correction) *
							 (9.0 * M_PI * ::quokka::EOS_Traits<problem_t>::gamma / 128.0) *
							 (rel_vel_mag[g] * rel_vel_mag[g] / (cs * cs));
		amrex::Real const t_s_fin = t_s_sub / std::sqrt(correction);

		alpha[g] = (t_s_fin > 0.0) ? 1.0 / t_s_fin : 0.0;
	}

	return alpha;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeSoundSpeedFromGasState(amrex::Real rho_g, amrex::Real thermal_energy,
										 amrex::GpuArray<amrex::Real, nMassScalars_> const &massScalars) -> amrex::Real
{
	if constexpr (HydroSystem<problem_t>::is_eos_isothermal()) {
		amrex::ignore_unused(rho_g);
		amrex::ignore_unused(thermal_energy);
		amrex::ignore_unused(massScalars);
		return HydroSystem<problem_t>::cs_iso_;
	} else {
		AMREX_ASSERT(rho_g > 0.0);
		amrex::Real const pressure = ::quokka::EOS<problem_t>::ComputePressure(rho_g, thermal_energy, massScalars);
		return ::quokka::EOS<problem_t>::ComputeSoundSpeed(rho_g, pressure, massScalars);
	}
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::BuildCellCenteredMagneticField(int i, int j, int k,
										  std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &cons_fc)
    -> Vec3
{
	Vec3 B = Vec3::Zero();
	if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
		B[0] =
		    0.5 * (cons_fc[0](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) + cons_fc[0](i + 1, j, k, Physics_Indices<problem_t>::mhdFirstIndex));
		B[1] =
		    0.5 * (cons_fc[1](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) + cons_fc[1](i, j + 1, k, Physics_Indices<problem_t>::mhdFirstIndex));
		B[2] =
		    0.5 * (cons_fc[2](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) + cons_fc[2](i, j, k + 1, Physics_Indices<problem_t>::mhdFirstIndex));
	}
	return B;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, nDustGroups_> dimensionless_charge_to_mass_ratio{};
	dimensionless_charge_to_mass_ratio.fill(0.0);
	return dimensionless_charge_to_mass_ratio;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeDustStageAffineOperators(amrex::Real alpha1, amrex::Real omega_L1, amrex::Real alpha2,
										   amrex::Real omega_L2, amrex::Real epsilon, amrex::Real dt,
										   // NOLINTNEXTLINE(misc-confusable-identifiers)
										   amrex::Real gamma1, amrex::Real gamma2, amrex::Real beta1, amrex::Real beta2)
    -> DustStageAffineOperators
{
	DustStageAffineOperators ops{};
	ReducedOperator const identity{1.0, 0.0, 1.0};
	ReducedOperator const T1 = {-alpha1, omega_L1, -alpha1};
	ReducedOperator const T2 = {-alpha2, omega_L2, -alpha2};
	ReducedOperator const L1 = dt * T1;
	ReducedOperator const L2 = dt * T2;

	ReducedOperator const block11 = identity - gamma1 * L1;
	ReducedOperator const block22 = identity - gamma2 * L2;
	ReducedOperator const D = block11 * block22 - (beta1 * beta2) * (L1 * L2);
	ReducedOperator const D_inv = D.inverse();

	ReducedOperator const H11 = block22 * D_inv;
	ReducedOperator const H12 = (beta1 * L1) * D_inv;
	ReducedOperator const H21 = (beta2 * L2) * D_inv;
	ReducedOperator const H22 = block11 * D_inv;

	ops.P1 = H11 * T1 + H12 * T2;
	ops.P2 = H21 * T1 + H22 * T2;
	ops.X1 = -epsilon * (gamma1 * (H11 * L1) + beta2 * (H12 * L2));
	ops.Y1 = -epsilon * (beta1 * (H11 * L1) + gamma2 * (H12 * L2));
	ops.X2 = -epsilon * (gamma1 * (H21 * L1) + beta2 * (H22 * L2));
	ops.Y2 = -epsilon * (beta1 * (H21 * L1) + gamma2 * (H22 * L2));

	return ops;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::SolveGasStageRates(amrex::GpuArray<DustStageAffineOperators, nDustGroups_> const &ops,
								      amrex::GpuArray<Vec3, nDustGroups_> const &q_n, Vec3 const &b_hat) -> GasStageRates
{
	GasStageRates rates{Vec3::Zero(), Vec3::Zero()};
	ReducedOperator lambda11{1.0, 0.0, 1.0};
	ReducedOperator lambda12{0.0, 0.0, 0.0};
	ReducedOperator lambda21{0.0, 0.0, 0.0};
	ReducedOperator lambda22{1.0, 0.0, 1.0};
	Vec3 r1 = Vec3::Zero();
	Vec3 r2 = Vec3::Zero();

	for (int g = 0; g < nDustGroups_; ++g) {
		lambda11 = lambda11 + ops[g].X1;
		lambda12 = lambda12 + ops[g].Y1;
		lambda21 = lambda21 + ops[g].X2;
		lambda22 = lambda22 + ops[g].Y2;
		r1 += ops[g].P1.apply(q_n[g], b_hat);
		r2 += ops[g].P2.apply(q_n[g], b_hat);
	}

	ReducedOperator const delta_g = lambda11 * lambda22 - lambda12 * lambda21;
	ReducedOperator const delta_g_inv = delta_g.inverse();
	Vec3 const rhs1 = lambda22.apply(r1, b_hat) - lambda12.apply(r2, b_hat);
	Vec3 const rhs2 = lambda11.apply(r2, b_hat) - lambda21.apply(r1, b_hat);

	rates.k1 = -1.0 * delta_g_inv.apply(rhs1, b_hat);
	rates.k2 = -1.0 * delta_g_inv.apply(rhs2, b_hat);
	return rates;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto
DustSources<problem_t>::ComputeEnergyProducts(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d, Vec3 const &pg1, Vec3 const &pg2,
					      amrex::GpuArray<Vec3, nDustGroups_> const &pd1, amrex::GpuArray<Vec3, nDustGroups_> const &pd2,
					      amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha1,
					      amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha2, Vec3 const &kg1, Vec3 const &kg2,
					      amrex::GpuArray<Vec3, nDustGroups_> const &kd1, amrex::GpuArray<Vec3, nDustGroups_> const &kd2) -> EnergyProducts
{
	AMREX_ASSERT(rho_g > 0.0);
	EnergyProducts result;
	Vec3 kg1_drag = Vec3::Zero();
	Vec3 kg2_drag = Vec3::Zero();
	for (int g = 0; g < nDustGroups_; ++g) {
		if (rho_d[g] > 0.0) {
			Vec3 const q1 = pd1[g] - (rho_d[g] / rho_g) * pg1;
			Vec3 const q2 = pd2[g] - (rho_d[g] / rho_g) * pg2;
			Vec3 const kd1_drag = -alpha1[g] * q1;
			Vec3 const kd2_drag = -alpha2[g] * q2;
			kg1_drag -= kd1_drag;
			kg2_drag -= kd2_drag;
			result.dragHeatingRates[0] += alpha1[g] * q1.dot(q1) / rho_d[g];
			result.dragHeatingRates[1] += alpha2[g] * q2.dot(q2) / rho_d[g];
			result.fullGram[0] += kd1[g].dot(kd1[g]) / rho_d[g];
			result.fullGram[1] += kd1[g].dot(kd2[g]) / rho_d[g];
			result.fullGram[2] += kd2[g].dot(kd2[g]) / rho_d[g];
			result.dragGram[0] += kd1_drag.dot(kd1_drag) / rho_d[g];
			result.dragGram[1] += kd1_drag.dot(kd2_drag) / rho_d[g];
			result.dragGram[2] += kd2_drag.dot(kd2_drag) / rho_d[g];
		}
	}
	result.fullGram[0] += kg1.dot(kg1) / rho_g;
	result.fullGram[1] += kg1.dot(kg2) / rho_g;
	result.fullGram[2] += kg2.dot(kg2) / rho_g;
	result.dragGram[0] += kg1_drag.dot(kg1_drag) / rho_g;
	result.dragGram[1] += kg1_drag.dot(kg2_drag) / rho_g;
	result.dragGram[2] += kg2_drag.dot(kg2_drag) / rho_g;
	return result;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::SelectGirkCoefficients(quokka::dust::GirkScheme scheme, amrex::Real mixed_q) -> GirkCoefficients
{
	using quokka::dust::GirkScheme;
	switch (scheme) {
		case GirkScheme::TP25Resolved:
			return {.gamma1 = 1.0, .gamma2 = 0.0, .beta1 = -0.5, .beta2 = 2.0 / 3.0, .b = 1.0};
		case GirkScheme::Midpoint:
			return {.gamma1 = 0.25, .gamma2 = 0.25, .beta1 = 0.25, .beta2 = 0.25, .b = 0.5};
		case GirkScheme::GL4:
			return {.gamma1 = 0.25, .gamma2 = 0.25, .beta1 = 0.25 - std::numbers::sqrt3 / 6.0, .beta2 = 0.25 + std::numbers::sqrt3 / 6.0, .b = 0.5};
		case GirkScheme::T2A1: {
			constexpr amrex::Real half = 0.5;
			return {.gamma1 = mixed_q + half, .gamma2 = 1 - mixed_q, .beta1 = half - mixed_q - half / mixed_q, .beta2 = mixed_q, .b = mixed_q};
		}
		case GirkScheme::T1A2:
			return {.gamma1 = 0.0, .gamma2 = 2.0, .beta1 = 2.0, .beta2 = -1.0, .b = -1.0};
		case GirkScheme::Automatic:
			break;
	}
	amrex::Abort("Select a GIRK branch before evaluating its coefficients.");
	return {};
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::SelectGirkScheme(amrex::Real dt_lev, SourceTimescales const &timescales) -> quokka::dust::GirkScheme
{
	using quokka::dust::GirkScheme;
	if (dt_lev < timescales.fast) {
		return GirkScheme::GL4;
	}
	if (dt_lev < timescales.slow) {
		return GirkScheme::T2A1;
	}
	return GirkScheme::T1A2;
}

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto DustSources<problem_t>::ComputeSourceTimescales(amrex::Real rho_g, amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d,
									   amrex::GpuArray<amrex::Real, nDustGroups_> const &alpha,
									   amrex::GpuArray<amrex::Real, nDustGroups_> const &omega) -> SourceTimescales
{
	AMREX_ASSERT(rho_g > 0.0);
	amrex::Real maximum_rate = 0.0;
	amrex::Real weighted_rate = 0.0;
	constexpr auto infinity = std::numeric_limits<amrex::Real>::infinity();
	amrex::Real minimum_rate = infinity;
	for (int g = 0; g < nDustGroups_; ++g) {
		if (rho_d[g] <= 0.0) {
			continue;
		}
		auto const rate = std::hypot(alpha[g], omega[g]);
		if (rate > 0.0) {
			maximum_rate = amrex::max(maximum_rate, rate);
			weighted_rate += (rho_d[g] / rho_g) * rate;
			minimum_rate = amrex::min(minimum_rate, rate);
		}
	}
	if (maximum_rate == 0.0) {
		return {.fast = infinity, .slow = infinity};
	}
	return {.fast = amrex::Real{1} / (maximum_rate + weighted_rate), .slow = amrex::Real{1} / minimum_rate};
}

// Depth-one Anderson acceleration (AA(1)). Use x = (log(alpha), charge) for positive
// stopping rates, keeping signed charge-to-mass ratios linear.
// Let g(x) be the transformed coefficients evaluated at the solved stages.
// For r = g(x) - x and dr = r - r_prev, minimize ||r - beta * dr|| over both stages
// and all nonempty dust groups using a single beta:
//   beta = dot(r, dr) / dot(dr, dr)
//   x_next = g(x) - beta * (g(x) - g(x_prev))
template <typename problem_t>
AMREX_GPU_HOST_DEVICE void DustSources<problem_t>::accelerateCoefficients(StageCoefficients &guess, StageCoefficients const &evaluated,
									  AndersonHistory &history, amrex::Real dt, amrex::Real B_mag,
									  amrex::GpuArray<amrex::Real, nDustGroups_> const &rho_d)
{
	auto const restart = [&]() {
		guess = evaluated;
		history = {};
	};
	amrex::Real numerator = 0.0;
	amrex::Real denominator = 0.0;
	for (int a = 0; a < 2; ++a) {
		for (int g = 0; g < nDustGroups_; ++g) {
			if (rho_d[g] <= 0.0) {
				continue;
			}
			auto const alpha = guess[a].alpha[g];
			auto const alpha_eval = evaluated[a].alpha[g];
			// Restart when a stopping rate changes between zero and positive.
			if ((alpha > 0.0) != (alpha_eval > 0.0)) {
				restart();
				return;
			}
			auto const r_alpha = alpha > 0.0 ? std::log(alpha_eval) - std::log(alpha) : 0.0;
			auto const r_charge = evaluated[a].charge[g] - guess[a].charge[g];
			auto &previous = history.previous_residual[a];
			auto const dr_alpha = r_alpha - previous.alpha[g];
			auto const dr_charge = r_charge - previous.charge[g];
			numerator += r_alpha * dr_alpha + r_charge * dr_charge;
			denominator += dr_alpha * dr_alpha + dr_charge * dr_charge;
			previous.alpha[g] = r_alpha;
			previous.charge[g] = r_charge;
		}
	}
	// Default to a Picard update unless a valid Anderson step is available.
	guess = evaluated;
	if (history.valid && denominator > 0.0) {
		auto const beta = numerator / denominator;
		using Limits = std::numeric_limits<amrex::Real>;
		auto const log_min = std::log(Limits::denorm_min());
		auto const log_max = std::log(Limits::max());
		// The stage solve can involve fourth powers of dt * rate.
		// Leave a factor of four for the RK coefficients and combined drag and Lorentz terms.
		auto const coupling_limit = amrex::Real{0.25} * std::sqrt(std::sqrt(Limits::max()));
		auto const min_dt_for_rate_limit = coupling_limit / Limits::max();
		auto const rate_limit = coupling_limit / amrex::max(dt, min_dt_for_rate_limit);
		// Check |B * charge| without overflowing the product or dividing by a small field.
		auto const charge_scale = amrex::min(B_mag, amrex::Real{1});
		auto const charge_limit = rate_limit / amrex::max(B_mag, amrex::Real{1});
		for (int a = 0; a < 2; ++a) {
			auto const &previous = history.previous_evaluated[a];
			for (int g = 0; g < nDustGroups_; ++g) {
				if (rho_d[g] <= 0.0) {
					continue;
				}
				auto &alpha = guess[a].alpha[g];
				auto &charge = guess[a].charge[g];
				if (alpha > 0.0 && alpha != previous.alpha[g]) {
					// Check the log rate before exponentiation to avoid overflow and underflow.
					auto const log_alpha = std::log(alpha);
					auto const predicted = log_alpha - beta * (log_alpha - std::log(previous.alpha[g]));
					if (!amrex::Math::isfinite(predicted) || predicted < log_min || predicted > log_max) {
						restart();
						return;
					}
					alpha = std::exp(predicted);
				}
				charge -= beta * (charge - previous.charge[g]);
				// Restart with a Picard update if any extrapolated coefficient is unsafe.
				if (!amrex::Math::isfinite(charge) || !amrex::Math::isfinite(alpha) || (evaluated[a].alpha[g] > 0.0 && alpha == 0.0) ||
				    alpha > rate_limit || std::abs(charge) * charge_scale > charge_limit) {
					restart();
					return;
				}
			}
		}
	}
	history.previous_evaluated = evaluated;
	history.valid = true;
}

template <typename problem_t>
void DustSources<problem_t>::computeDustSource(amrex::MultiFab &consVar_cc_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &consVar_fc_mf, amrex::Real dt,
					       quokka::dust::GirkScheme requested_scheme, quokka::dust::CoefficientIterationConfig iteration_config,
					       bool print_dust_counter_, bool include_lorentz_force, quokka::dust::EnergyWeights energy_weights,
					       bool use_dual_energy, amrex::MultiFab const *gsd_properties)
{
	amrex::Gpu::Buffer<amrex::Long> iteration_counter({0, 0, 0, 0, 0, 0}); // sum, cells, maximum, unconverged, at limit, invalid
	auto *p_iteration_counter = iteration_counter.data();
	auto const &consVar_cc = consVar_cc_mf.arrays();
	amrex::MultiArray4<amrex::Real const> properties;
	if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gsd_properties != nullptr, "GSD dust sources require prepared drag properties.");
		properties = gsd_properties->const_arrays();
	}
	auto const &cons_fc_x0 = consVar_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = consVar_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = consVar_fc_mf[2].const_arrays();
#endif

	int const numDustVars = Physics_Indices<problem_t>::numDustVarsPerGroup;
	bool const iteration_enabled = iteration_config.enabled;
	amrex::Real const alpha_relative_tolerance = iteration_config.alphaRelativeTolerance;
	amrex::Real const charge_absolute_tolerance = iteration_config.chargeAbsoluteTolerance;
	amrex::Real const charge_relative_tolerance = iteration_config.chargeRelativeTolerance;
	int const configured_max_iterations = iteration_config.maxIterations;

	amrex::ParallelFor(consVar_cc_mf, [=, properties = properties, use_dual_energy = use_dual_energy] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
		amrex::GpuArray<amrex::Real, nDustGroups_> drag_radius{};
		amrex::GpuArray<amrex::Real, nDustGroups_> grain_density{};
		if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			for (int g = 0; g < nDustGroups_; ++g) {
				drag_radius[g] = properties[bx](i, j, k, 2 * g);
				grain_density[g] = properties[bx](i, j, k, 2 * g + 1);
			}
		}
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			cons_fc[0] = cons_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
			cons_fc[1] = cons_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
			cons_fc[2] = cons_fc_x2[bx];
#endif
		}

		amrex::Real const rho_g = consVar_cc[bx](i, j, k, density_index);
		// Device assertions can be disabled in optimized builds. Report invalid cells to the host before writeback.
		auto const invalidState = [&]() { amrex::Gpu::Atomic::Add(&p_iteration_counter[5], amrex::Long{1}); };
		if (!amrex::Math::isfinite(rho_g) || rho_g <= 0.0) {
			return invalidState();
		}
		amrex::Real const E_tot = consVar_cc[bx](i, j, k, energy_index);
		amrex::Real const E_int = consVar_cc[bx](i, j, k, internalEnergy_index);

		amrex::GpuArray<amrex::Real, nDustGroups_> rho_d{};
		amrex::GpuArray<amrex::Real, nDustGroups_> epsilon{};
		for (int g = 0; g < nDustGroups_; ++g) {
			rho_d[g] = consVar_cc[bx](i, j, k, dustDensity_index + g * numDustVars);
			if (!amrex::Math::isfinite(rho_d[g])) {
				return invalidState();
			}
			epsilon[g] = rho_d[g] / rho_g;
		}

		Vec3 p_g_old = Vec3::Zero();
		amrex::GpuArray<Vec3, nDustGroups_> p_d_old{};
		for (int g = 0; g < nDustGroups_; ++g) {
			p_d_old[g] = Vec3::Zero();
		}
		for (int dir = 0; dir < nMomentumComponents_; ++dir) {
			p_g_old[dir] = consVar_cc[bx](i, j, k, x1Momentum_index + dir);
			for (int g = 0; g < nDustGroups_; ++g) {
				p_d_old[g][dir] = consVar_cc[bx](i, j, k, x1DustMomentum_index + dir + g * numDustVars);
			}
		}

		const int max_iterations = iteration_enabled ? configured_max_iterations : 1;
		amrex::Long cell_iteration_count = 0;
		bool iteration_converged = !iteration_enabled;
		amrex::GpuArray<amrex::Real, nMassScalars_> const massScalars = RadSystem<problem_t>::ComputeMassScalars(consVar_cc[bx], i, j, k);

		Vec3 p_g_final = p_g_old;
		amrex::GpuArray<Vec3, nDustGroups_> p_d_final = p_d_old;
		amrex::GpuArray<Vec3, nDustGroups_> q_n{};
		amrex::Real E_tot_final = E_tot;
		amrex::Real E_int_final = E_int;
		Vec3 const B_cc = BuildCellCenteredMagneticField(i, j, k, cons_fc);
		amrex::Real const magnetic_energy = 0.5 * B_cc.dot(B_cc);
		amrex::Real const B_mag = include_lorentz_force ? std::sqrt(B_cc.dot(B_cc)) : 0.0;
		Vec3 b_hat = Vec3::Zero();
		if (B_mag > 0.0) {
			b_hat = (1.0 / B_mag) * B_cc;
		}
		// Initial relative momenta remain fixed throughout the nonlinear solve.
		for (int g = 0; g < nDustGroups_; ++g) {
			if (!amrex::Math::isfinite(p_d_old[g].dot(p_d_old[g]))) {
				return invalidState();
			}
			q_n[g] = p_d_old[g] - epsilon[g] * p_g_old;
		}

		auto const kineticChange = [&](Vec3 const &pg) -> amrex::Real { return (pg - p_g_old).dot(pg + p_g_old) / (2.0 * rho_g); };
		auto const thermalEnergy = [&](Vec3 const &pg, amrex::Real energy_change, amrex::Real auxiliary_base) -> amrex::Real {
			amrex::Real const energy = E_tot + energy_change;
			amrex::Real const thermal = energy - 0.5 * pg.dot(pg) / rho_g - magnetic_energy;
			if constexpr (!HydroSystem<problem_t>::is_eos_isothermal()) {
				if (use_dual_energy && energy > 0.0 && amrex::Math::isfinite(thermal) &&
				    !HydroSystem<problem_t>::isInternalEnergyReliable(thermal, energy)) {
					return auxiliary_base + (energy_change - kineticChange(pg));
				}
			}
			return thermal;
		};
		auto const validThermalEnergy = [](amrex::Real thermal, bool require_positive) {
			return amrex::Math::isfinite(thermal) && (!require_positive || HydroSystem<problem_t>::is_eos_isothermal() || thermal > 0.0);
		};
		auto const soundSpeed = [&](amrex::Real thermal) { return ComputeSoundSpeedFromGasState(rho_g, thermal, massScalars); };
		auto const evaluateCoefficients = [&](Vec3 const &pg, amrex::GpuArray<Vec3, nDustGroups_> const &pd, amrex::Real cs, DustCoefficients &result) {
			if (!amrex::Math::isfinite(cs)) {
				return false;
			}
			auto const state = BuildDustCoefficientState(rho_g, rho_d, pg, pd, cs, drag_radius, grain_density);
			result.alpha = ComputeReciprocalStoppingTime(state);
			if (B_mag > 0.0) {
				result.charge = ComputeDustDimensionlessChargeToMassRatio(state);
			}
			for (int g = 0; g < nDustGroups_; ++g) {
				if (rho_d[g] <= 0.0) {
					result.alpha[g] = 0.0;
					result.charge[g] = 0.0;
				} else if (!amrex::Math::isfinite(result.alpha[g]) || result.alpha[g] < 0.0 || !amrex::Math::isfinite(result.charge[g])) {
					return false;
				}
			}
			return true;
		};

		// Use the selected entrance thermal energy to avoid propagating a stale auxiliary value.
		auto const initial_thermal = thermalEnergy(p_g_old, 0.0, E_int);
		if (!amrex::Math::isfinite(E_int) || !validThermalEnergy(initial_thermal, true)) {
			return invalidState();
		}
		auto const initial_cs = soundSpeed(initial_thermal);
		DustCoefficients initial{};
		if (!evaluateCoefficients(p_g_old, p_d_old, initial_cs, initial)) {
			return invalidState();
		}
		// Select with the full timestep (2 * dt) and fix the tableau during the nonlinear solve.
		auto scheme = requested_scheme;
		if (scheme == quokka::dust::GirkScheme::Automatic) {
			amrex::GpuArray<amrex::Real, nDustGroups_> omega{};
			for (int g = 0; g < nDustGroups_; ++g) {
				omega[g] = initial.charge[g] * B_mag;
			}
			scheme = SelectGirkScheme(2.0 * dt, ComputeSourceTimescales(rho_g, rho_d, initial.alpha, omega));
		}
		GirkCoefficients const coefficients = SelectGirkCoefficients(scheme);
		StageCoefficients guess{initial, initial};
		AndersonHistory history{};
		bool const stiffly_accurate = coefficients.beta2 == coefficients.b && coefficients.gamma2 == 1.0 - coefficients.b;
		auto const c1 = coefficients.gamma1 + coefficients.beta1;
		bool const reuse_initial_thermal = scheme == quokka::dust::GirkScheme::T2A1 && c1 == 0.0;
		bool const weighted_energy = energy_weights.drag != 1.0 || energy_weights.Omega != 1.0;
		for (int iteration = 0; iteration < max_iterations; ++iteration) {
			cell_iteration_count = iteration + 1;
			auto const &alpha1 = guess[0].alpha;
			auto const &alpha2 = guess[1].alpha;
			amrex::GpuArray<DustStageAffineOperators, nDustGroups_> ops{};
			for (int g = 0; g < nDustGroups_; ++g) {
				ops[g] =
				    ComputeDustStageAffineOperators(alpha1[g], guess[0].charge[g] * B_mag, alpha2[g], guess[1].charge[g] * B_mag, epsilon[g],
								    dt, coefficients.gamma1, coefficients.gamma2, coefficients.beta1, coefficients.beta2);
			}

			GasStageRates const gas_stage = SolveGasStageRates(ops, q_n, b_hat);
			Vec3 const k1_g = gas_stage.k1;
			Vec3 const k2_g = gas_stage.k2;

			amrex::GpuArray<Vec3, nDustGroups_> k1_d{};
			amrex::GpuArray<Vec3, nDustGroups_> k2_d{};
			for (int g = 0; g < nDustGroups_; ++g) {
				k1_d[g] = ops[g].P1.apply(q_n[g], b_hat) + ops[g].X1.apply(k1_g, b_hat) + ops[g].Y1.apply(k2_g, b_hat);
				k2_d[g] = ops[g].P2.apply(q_n[g], b_hat) + ops[g].X2.apply(k1_g, b_hat) + ops[g].Y2.apply(k2_g, b_hat);
			}

			Vec3 const p_g_stage1 = p_g_old + dt * (coefficients.gamma1 * k1_g + coefficients.beta1 * k2_g);
			Vec3 const p_g_stage2 = p_g_old + dt * (coefficients.beta2 * k1_g + coefficients.gamma2 * k2_g);
			p_g_final = p_g_old + dt * (coefficients.b * k1_g + (1.0 - coefficients.b) * k2_g);
			amrex::GpuArray<Vec3, nDustGroups_> p_d_stage1{};
			amrex::GpuArray<Vec3, nDustGroups_> p_d_stage2{};
			for (int g = 0; g < nDustGroups_; ++g) {
				p_d_stage1[g] = p_d_old[g] + dt * (coefficients.gamma1 * k1_d[g] + coefficients.beta1 * k2_d[g]);
				p_d_stage2[g] = p_d_old[g] + dt * (coefficients.beta2 * k1_d[g] + coefficients.gamma2 * k2_d[g]);
				p_d_final[g] = p_d_old[g] + dt * (coefficients.b * k1_d[g] + (1.0 - coefficients.b) * k2_d[g]);
				if (!amrex::Math::isfinite(p_d_stage1[g].dot(p_d_stage1[g])) || !amrex::Math::isfinite(p_d_stage2[g].dot(p_d_stage2[g])) ||
				    (!stiffly_accurate && !amrex::Math::isfinite(p_d_final[g].dot(p_d_final[g])))) {
					return invalidState();
				}
			}

			// During C, densities and magnetic energy are fixed.
			// Reconstruct stage and final energies, except for the T2A1 stage-1 internal energy interpolation.
			EnergyProducts energy_products;
			if constexpr (!HydroSystem<problem_t>::is_eos_isothermal()) {
				if (weighted_energy) {
					energy_products = ComputeEnergyProducts(rho_g, rho_d, p_g_stage1, p_g_stage2, p_d_stage1, p_d_stage2, alpha1, alpha2,
										k1_g, k2_g, k1_d, k2_d);
				}
			}
			auto const gasEnergyChange = [&](amrex::GpuArray<Vec3, nDustGroups_> const &dust_momenta, Vec3 const &gas_momentum, amrex::Real weight1,
							 amrex::Real weight2) -> amrex::Real {
				if constexpr (HydroSystem<problem_t>::is_eos_isothermal()) {
					return kineticChange(gas_momentum);
				} else {
					amrex::Real energy_change = 0.0;
					for (int g = 0; g < nDustGroups_; ++g) {
						if (rho_d[g] > 0.0) {
							energy_change += (p_d_old[g] - dust_momenta[g]).dot(p_d_old[g] + dust_momenta[g]) / (2.0 * rho_d[g]);
						}
					}
					if (weighted_energy) {
						auto const e = energy_products.evaluate(coefficients, weight1, weight2, dt);
						energy_change -= (1.0 - energy_weights.drag) * (e.dragHeating + e.dragResidual) +
								 (1.0 - energy_weights.Omega) * e.OmegaResidual;
					}
					return energy_change;
				}
			};
			amrex::Real const stage2_energy_change = gasEnergyChange(p_d_stage2, p_g_stage2, coefficients.beta2, coefficients.gamma2);
			amrex::Real stage1_energy_change = NAN;
			if (scheme == quokka::dust::GirkScheme::T2A1) {
				// Interpolate internal energy at c1; at q = 1/2, stage 1 retains its initial value.
				amrex::Real const kinetic_change1 = kineticChange(p_g_stage1);
				amrex::Real const kinetic_change2 = kineticChange(p_g_stage2);
				stage1_energy_change = kinetic_change1 + c1 * (stage2_energy_change - kinetic_change2);
			} else {
				stage1_energy_change = gasEnergyChange(p_d_stage1, p_g_stage1, coefficients.gamma1, coefficients.beta1);
			}

			amrex::Real const gas_energy_change =
			    stiffly_accurate ? stage2_energy_change : gasEnergyChange(p_d_final, p_g_final, coefficients.b, 1.0 - coefficients.b);
			E_tot_final = E_tot + gas_energy_change;

			// At c1 = 0, reuse the entrance thermal state but keep the actual stage momenta.
			auto const thermal1 = reuse_initial_thermal ? initial_thermal : thermalEnergy(p_g_stage1, stage1_energy_change, initial_thermal);
			auto const thermal2 = thermalEnergy(p_g_stage2, stage2_energy_change, initial_thermal);
			auto const thermal_final = stiffly_accurate ? thermal2 : thermalEnergy(p_g_final, gas_energy_change, initial_thermal);
			if constexpr (!HydroSystem<problem_t>::is_eos_isothermal()) {
				E_int_final = use_dual_energy ? thermal_final : E_int + (gas_energy_change - kineticChange(p_g_final));
			}
			if (reuse_initial_thermal &&
			    (!amrex::Math::isfinite(E_tot + stage1_energy_change) || !amrex::Math::isfinite(p_g_stage1.dot(p_g_stage1)))) {
				return invalidState();
			}
			// Frozen intermediate stages need only be finite. Always validate the final state, including stiffly accurate stage 2.
			if (!validThermalEnergy(thermal1, iteration_enabled) || (!stiffly_accurate && !validThermalEnergy(thermal2, iteration_enabled)) ||
			    !validThermalEnergy(thermal_final, true) || !amrex::Math::isfinite(E_int_final)) {
				return invalidState();
			}
			if (!iteration_enabled) {
				break;
			}

			StageCoefficients evaluated{};
			auto const cs1 = reuse_initial_thermal ? initial_cs : soundSpeed(thermal1);
			if (!evaluateCoefficients(p_g_stage1, p_d_stage1, cs1, evaluated[0]) ||
			    !evaluateCoefficients(p_g_stage2, p_d_stage2, soundSpeed(thermal2), evaluated[1])) {
				return invalidState();
			}
			// Compare the physical evaluation with the coefficients used in this solve.
			// A small Anderson update alone does not establish convergence.
			iteration_converged = true;
			for (int a = 0; a < 2; ++a) {
				for (int g = 0; g < nDustGroups_; ++g) {
					if (rho_d[g] <= 0.0) {
						continue;
					}
					auto const alpha = guess[a].alpha[g];
					auto const charge = guess[a].charge[g];
					iteration_converged = iteration_converged &&
							      std::abs(evaluated[a].alpha[g] - alpha) <= alpha_relative_tolerance * alpha &&
							      std::abs(evaluated[a].charge[g] - charge) <=
								  charge_absolute_tolerance + charge_relative_tolerance * std::abs(charge);
				}
			}
			if (iteration_converged || cell_iteration_count == max_iterations) {
				break;
			}
			accelerateCoefficients(guess, evaluated, history, dt, B_mag, rho_d);
		}

		// Leave failed cells unchanged and report the global failure count below.
		if (!iteration_converged) {
			amrex::Gpu::Atomic::Add(&p_iteration_counter[3], amrex::Long{1});
			return;
		}
		for (int dir = 0; dir < nMomentumComponents_; ++dir) {
			consVar_cc[bx](i, j, k, x1Momentum_index + dir) = p_g_final[dir];
			for (int g = 0; g < nDustGroups_; ++g) {
				consVar_cc[bx](i, j, k, x1DustMomentum_index + dir + g * numDustVars) = p_d_final[g][dir];
			}
		}
		consVar_cc[bx](i, j, k, energy_index) = E_tot_final;
		consVar_cc[bx](i, j, k, internalEnergy_index) = E_int_final;

		if (print_dust_counter_) {
			amrex::Gpu::Atomic::Add(&p_iteration_counter[0], cell_iteration_count); // sum of iterations
			amrex::Gpu::Atomic::Add(&p_iteration_counter[1], amrex::Long{1});	// number of cells
			amrex::Gpu::Atomic::Max(&p_iteration_counter[2], cell_iteration_count); // max iterations in any cell
			if (iteration_enabled && cell_iteration_count == max_iterations) {
				amrex::Gpu::Atomic::Add(&p_iteration_counter[4], amrex::Long{1});
			}
		}
	});
	auto *h_iteration_counter = iteration_counter.copyToHost();
	if (h_iteration_counter[5] != 0) {
		amrex::Abort("Invalid dust source state or coupling coefficients.");
	}
	if (iteration_enabled) {
		auto unconverged_cells = h_iteration_counter[3];
		amrex::ParallelDescriptor::ReduceLongSum(unconverged_cells);
		if (unconverged_cells > 0) {
			amrex::Abort("Dust coefficient iteration failed in " + std::to_string(unconverged_cells) + " cells after " +
				     std::to_string(configured_max_iterations) + " iterations.");
		}
	}
	if (print_dust_counter_) {
		auto global_iteration_sum = h_iteration_counter[0];
		auto global_cell_count = h_iteration_counter[1];
		auto global_max_iterations = h_iteration_counter[2];
		auto at_limit = h_iteration_counter[4];

		amrex::ParallelDescriptor::ReduceLongSum(global_iteration_sum);
		amrex::ParallelDescriptor::ReduceLongSum(global_cell_count);
		amrex::ParallelDescriptor::ReduceLongMax(global_max_iterations);
		amrex::ParallelDescriptor::ReduceLongSum(at_limit);

		if (amrex::ParallelDescriptor::IOProcessor() && global_cell_count > 0) {
			const double avg_iterations = static_cast<double>(global_iteration_sum) / static_cast<double>(global_cell_count);
			amrex::Print() << "Dust " << (include_lorentz_force ? "drag and Lorentz" : "drag") << " coefficient iteration statistics:\n";
			amrex::Print() << "  total cells updated: " << global_cell_count << "\n";
			amrex::Print() << "  average iterations per cell: " << avg_iterations << "\n";
			amrex::Print() << "  maximum iterations in any cell: " << global_max_iterations << "\n";
			amrex::Print() << "  cells converged on the last allowed iteration: " << at_limit << "\n";
		}
	}
}
