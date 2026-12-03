#ifndef SUPER_TIME_STEPPING_HPP_ // NOLINT
#define SUPER_TIME_STEPPING_HPP_

//==============================================================================
// TwoMomentRad - a radiation transport library for patch-based AMR codes
// Copyright 2020 Benjamin Wibking.
// Released under the MIT license. See LICENSE file included in the GitHub repo.
//==============================================================================
/// \file SuperTimeStepping.hpp
/// \brief RKL2 super time stepping for thermal conduction (Meyer, Balsara & Aslam 2012, MNRAS 422, 2102).
///
/// An s-stage RKL2 step advances the internal energy over dt with
///   Y_1 = Y_0 + mu~_1 dt L(Y_0),
///   Y_j = mu_j Y_{j-1} + nu_j Y_{j-2} + (1 - mu_j - nu_j) Y_0 + mu~_j dt L(Y_{j-1}) + gamma~_j dt L(Y_0),  j = 2..s,
/// where L(Y) = -div q(Y). It is stable for dt <= dt_expl (s^2 + s - 2) / 4, with dt_expl the forward-Euler limit.
/// Since div is linear and the recursion coefficients sum to one, Y_j = Y_0 - dt div F_j exactly, where
///   F_1 = mu~_1 q(Y_0),
///   F_j = mu_j F_{j-1} + nu_j F_{j-2} + mu~_j q(Y_{j-1}) + gamma~_j q(Y_0),
/// so AdvanceRKL2 evolves the face fluxes F_j instead of the stage states. Each stage is then applied with
/// ApplyConductionUpdate, and F_s is the time-averaged flux to hand to the flux registers for refluxing.

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <utility>

#include "AMReX.H"
#include "AMReX_Geometry.H"
#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"
#include "AMReX_SPACE.H"
#include "AMReX_Vector.H"
#include "conduction/ConductionHelpers.hpp"

namespace quokka::conduction
{

/// \brief Runtime parameters for RKL2 super time stepping. The forward-Euler limit dt_expl itself uses conduction.safety.
struct STSParams {
	// the level timestep is capped at rmax * dt_expl (PLUTO's rmax_par), so that conduction sets the timestep instead
	// of hydro once one step would need more than rmax explicit conduction steps (about sqrt(2 rmax) RKL2 stages per
	// Strang half-step)
	amrex::Real rmax = 100.0;
	// most RKL2 stages in one RKL2 step; a conduction half-step that would need more is split into sub-steps
	int max_stages = 51;
	// most RKL2 sub-steps in one conduction half-step; aborts beyond this (a sign of a broken state)
	int max_substeps = 64;
};

/// \brief Summary of one AdvanceRKL2 call, for diagnostics.
struct RKL2Result {
	int stages = 0;			 // total stages over all sub-steps (1 per forward-Euler sub-step)
	int substeps = 0;		 // number of sub-steps taken
	amrex::Real dt_over_dt_expl = 0; // dt / dt_expl at the start of the call, from the initial state
};

/// \brief RKL2 recursion coefficients for stages j = 1..s (index 0 is unused). Only mu_tilde[1] is used for j = 1.
struct RKL2Coefficients {
	amrex::Vector<amrex::Real> mu;
	amrex::Vector<amrex::Real> nu;
	amrex::Vector<amrex::Real> mu_tilde;
	amrex::Vector<amrex::Real> gamma_tilde;
};

/// \brief Returns the smallest odd number of RKL2 stages s >= 3 with dt <= dt_expl (s^2 + s - 2) / 4
///        (Meyer et al. 2012, Eq. 26).
inline auto ComputeRKL2Stages(amrex::Real dt, amrex::Real dt_expl) -> int
{
	const amrex::Real ratio = dt / dt_expl;
	int s = static_cast<int>(std::ceil(0.5 * (-1.0 + std::sqrt(9.0 + 16.0 * ratio))));
	s = std::max(s, 3);
	if (s % 2 == 0) {
		++s;
	}
	return s;
}

/// \brief Returns the largest dt / dt_expl for which ComputeRKL2Stages returns at most \p max_stages stages,
///        i.e. (s^2 + s - 2) / 4 for the largest odd s <= max_stages.
inline auto RKL2MaxTimestepRatio(int max_stages) -> amrex::Real
{
	const int s = (max_stages % 2 == 0) ? (max_stages - 1) : max_stages;
	const auto sr = static_cast<amrex::Real>(s);
	return 0.25 * (sr * sr + sr - 2.0);
}

/// \brief Returns the RKL2 coefficients for an \p s-stage step (Meyer et al. 2012, Sec. 3). With
///        b_0 = b_1 = b_2 = 1/3, b_j = (j^2 + j - 2) / (2 j (j + 1)), a_j = 1 - b_j and w_1 = 4 / (s^2 + s - 2):
///        mu~_1 = b_1 w_1, and for j >= 2, mu_j = (2j - 1)/j b_j/b_{j-1}, nu_j = -(j - 1)/j b_j/b_{j-2},
///        mu~_j = mu_j w_1, gamma~_j = -a_{j-1} mu~_j.
inline auto ComputeRKL2Coefficients(int s) -> RKL2Coefficients
{
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(s >= 2, "RKL2 requires at least 2 stages.");

	auto const b = [](int j) -> amrex::Real {
		if (j <= 2) {
			return 1.0 / 3.0;
		}
		const auto jr = static_cast<amrex::Real>(j);
		return (jr * jr + jr - 2.0) / (2.0 * jr * (jr + 1.0));
	};

	const auto sr = static_cast<amrex::Real>(s);
	const amrex::Real w1 = 4.0 / (sr * sr + sr - 2.0);

	RKL2Coefficients coeffs;
	coeffs.mu.resize(s + 1, 0.0);
	coeffs.nu.resize(s + 1, 0.0);
	coeffs.mu_tilde.resize(s + 1, 0.0);
	coeffs.gamma_tilde.resize(s + 1, 0.0);

	coeffs.mu_tilde[1] = b(1) * w1;
	for (int j = 2; j <= s; ++j) {
		const auto jr = static_cast<amrex::Real>(j);
		coeffs.mu[j] = (2.0 * jr - 1.0) / jr * b(j) / b(j - 1);
		coeffs.nu[j] = -(jr - 1.0) / jr * b(j) / b(j - 2);
		coeffs.mu_tilde[j] = coeffs.mu[j] * w1;
		coeffs.gamma_tilde[j] = -(1.0 - b(j - 1)) * coeffs.mu_tilde[j];
	}
	return coeffs;
}

/// \brief Takes one \p s-stage RKL2 step of size \p dt, given \p q0 = q(Y_0) of the current \p state. On return,
///        \p F_s holds the flux such that the update was Eint -= dt * div(F_s).
template <typename problem_t, typename ComputeFluxFn, typename FillGhostFn>
void RKL2Step(amrex::MultiFab &state, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &dx,
	      amrex::Real dt, int s, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &q0, ComputeFluxFn const &computeFlux, FillGhostFn const &fillGhost,
	      std::array<amrex::MultiFab, AMREX_SPACEDIM> &F_s)
{
	const RKL2Coefficients coeffs = ComputeRKL2Coefficients(s);

	// Y_0, restored before applying each stage's flux
	amrex::MultiFab Eint0(state.boxArray(), state.DistributionMap(), 1, 0);
	ExtractInternalEnergy<problem_t>(state, state_fc, Eint0);

	std::array<amrex::MultiFab, AMREX_SPACEDIM> q;
	std::array<amrex::MultiFab, AMREX_SPACEDIM> F_jm2;
	std::array<amrex::MultiFab, AMREX_SPACEDIM> F_jm1;
	std::array<amrex::MultiFab, AMREX_SPACEDIM> F_j;

	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		F_jm2[idim].define(q0[idim].boxArray(), q0[idim].DistributionMap(), 1, 0);
		F_jm1[idim].define(q0[idim].boxArray(), q0[idim].DistributionMap(), 1, 0);
		F_j[idim].define(q0[idim].boxArray(), q0[idim].DistributionMap(), 1, 0);
		F_jm2[idim].setVal(0.0); // F_0 = 0
		amrex::MultiFab::Copy(F_jm1[idim], q0[idim], 0, 0, 1, 0);
		F_jm1[idim].mult(coeffs.mu_tilde[1]); // F_1 = mu~_1 q(Y_0)
	}

	// Y_j = Y_0 - dt div F_j
	auto const applyStage = [&](std::array<amrex::MultiFab, AMREX_SPACEDIM> const &F) {
		SetInternalEnergy<problem_t>(state, state_fc, Eint0);
		ApplyConductionUpdate<problem_t>(state, state_fc, F, dx, dt);
	};
	applyStage(F_jm1);

	for (int j = 2; j <= s; ++j) {
		fillGhost(state);
		computeFlux(state, q); // q(Y_{j-1})
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			amrex::MultiFab::LinComb(F_j[idim], coeffs.mu[j], F_jm1[idim], 0, coeffs.nu[j], F_jm2[idim], 0, 0, 1, 0);
			amrex::MultiFab::Saxpy(F_j[idim], coeffs.mu_tilde[j], q[idim], 0, 0, 1, 0);
			amrex::MultiFab::Saxpy(F_j[idim], coeffs.gamma_tilde[j], q0[idim], 0, 0, 1, 0);
		}
		applyStage(F_j);
		// rotate so that F_jm1 = F_j and F_jm2 = old F_jm1; F_j becomes scratch
		std::swap(F_jm2, F_jm1);
		std::swap(F_jm1, F_j);
	}

	std::swap(F_s, F_jm1); // F_s
}

/// \brief Advances the internal energy of \p state over \p dt with RKL2 super time stepping. Only the internal
///        (and hence total) energy changes.
///
/// dt_expl (the forward-Euler limit) is recomputed from the current state at the start of every sub-step, from the
/// same flux evaluation that the sub-step starts with. Each sub-step takes at most sts.max_stages stages: when the
/// remaining time would need more, it is split into equal sub-steps that each fit, and the split is re-estimated
/// after each sub-step. A sub-step with dt_sub <= dt_expl is a single forward-Euler step.
///
/// \param state       conserved state; its ghost cells must be filled on entry. On return, only valid cells are updated.
/// \param state_fc    face-centered state (MHD); not modified, so its ghost cells need only be filled once by the caller.
/// \param dt          time step to advance over (> 0).
/// \param sts         RKL2 parameters (max_stages, max_substeps).
/// \param computeFlux callable `computeFlux(amrex::MultiFab const &state, std::array<amrex::MultiFab, AMREX_SPACEDIM> &q)` that
///                    (re)defines q and fills it with the conductive heat flux of \p state on every valid face.
/// \param computeFluxAndTimestep callable with the same arguments that also returns dt_expl of \p state (amrex::Real),
///                    evaluated from the same flux-limited conductivity as q.
/// \param fillGhost   callable `fillGhost(amrex::MultiFab &state)` that fills the ghost cells of \p state.
/// \param heat_flux   on return, the time-averaged flux F such that the total update was Eint -= dt * div(F), for refluxing.
template <typename problem_t, typename ComputeFluxFn, typename ComputeFluxAndTimestepFn, typename FillGhostFn>
auto AdvanceRKL2(amrex::MultiFab &state, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc, amrex::Geometry const &geom, amrex::Real dt,
		 STSParams const &sts, ComputeFluxFn const &computeFlux, ComputeFluxAndTimestepFn const &computeFluxAndTimestep, FillGhostFn const &fillGhost,
		 std::array<amrex::MultiFab, AMREX_SPACEDIM> &heat_flux) -> RKL2Result
{
	const auto dx = geom.CellSizeArray();
	// largest dt_sub / dt_expl one RKL2 step may take, with a small margin so that rounding in the split below
	// never asks ComputeRKL2Stages for more than max_stages
	const amrex::Real ratio_max = RKL2MaxTimestepRatio(sts.max_stages) * (1.0 - 1.0e-10);

	RKL2Result result{};
	std::array<amrex::MultiFab, AMREX_SPACEDIM> q0;
	std::array<amrex::MultiFab, AMREX_SPACEDIM> F_sub;
	amrex::Real remaining = dt;

	while (remaining > 0.0) {
		if (result.substeps > 0) {
			fillGhost(state); // the previous sub-step changed the valid cells
		}
		const amrex::Real dt_expl = computeFluxAndTimestep(state, q0); // q0 = q(Y_0) of this sub-step
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dt_expl > 0.0, "RKL2 conduction: dt_expl must be positive (NaN or non-positive state?).");
		if (result.substeps == 0) {
			result.dt_over_dt_expl = dt / dt_expl;
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				heat_flux[idim].define(q0[idim].boxArray(), q0[idim].DistributionMap(), 1, 0);
				heat_flux[idim].setVal(0.0);
			}
		}

		// equal sub-steps that each fit in max_stages, for the remaining time at the current dt_expl
		const amrex::Real n_left_real = std::ceil((remaining / dt_expl) / ratio_max);
		if (static_cast<amrex::Real>(result.substeps) + n_left_real > static_cast<amrex::Real>(sts.max_substeps)) {
			amrex::Abort(std::format("RKL2 conduction step needs more than conduction.sts_max_substeps = {} sub-steps of at most "
						 "conduction.sts_max_stages = {} stages (dt / dt_expl = {:e} at sub-step {}).",
						 sts.max_substeps, sts.max_stages, remaining / dt_expl, result.substeps + 1));
		}
		const int n_left = std::max(1, static_cast<int>(n_left_real));
		const amrex::Real dt_sub = (n_left == 1) ? remaining : remaining / static_cast<amrex::Real>(n_left);

		std::array<amrex::MultiFab, AMREX_SPACEDIM> const *F = &q0;
		if (dt_sub <= dt_expl) {
			ApplyConductionUpdate<problem_t>(state, state_fc, q0, dx, dt_sub);
			result.stages += 1;
		} else {
			const int s = ComputeRKL2Stages(dt_sub, dt_expl);
			AMREX_ASSERT(s <= std::max(sts.max_stages, 3));
			RKL2Step<problem_t>(state, state_fc, dx, dt_sub, s, q0, computeFlux, fillGhost, F_sub);
			F = &F_sub;
			result.stages += s;
		}
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			amrex::MultiFab::Saxpy(heat_flux[idim], dt_sub / dt, (*F)[idim], 0, 0, 1, 0);
		}
		++result.substeps;
		remaining = (n_left == 1) ? 0.0 : remaining - dt_sub;
	}

	return result;
}

} // namespace quokka::conduction

#endif // SUPER_TIME_STEPPING_HPP_
