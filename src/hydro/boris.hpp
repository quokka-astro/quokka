// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef BORIS_HPP_ // NOLINT
#define BORIS_HPP_

/// \file boris.hpp
/// \brief Helper functions for the (adaptive) Boris correction of MHD.
///
/// The Boris correction adds an extra inertia rho_A = B^2 / c_B^2 to the gas. Here rho_A is a
/// coefficient that is frozen during a time step: within a step the conserved variables are
/// rho, (rho + rho_A) u, E + rho_A u^2 / 2 and B, and the fluxes are those of ideal MHD. This system is
/// symmetric hyperbolic for every state and every rho_A >= 0. With gamma_A = 1 + rho_A / rho, its
/// characteristic speeds along a direction are u_n and the roots of
///   (gamma_A lambda - u_n) (lambda - u_n) = c_k^2,
/// where c_k are the fast, Alfven and slow speeds of ideal MHD along that direction.

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

namespace quokka::boris
{
/// How the extra inertia rho_A is chosen.
enum class Mode {
	none,	  // ideal MHD
	global,	  // rho_A = B^2 / c_B0^2 in every cell
	adaptive, // smallest rho_A that is stable at the current time step, never more than B^2 / c_B0^2
	rempel	  // gamma_A = sqrt(1 + (v_A / c_B0)^4) in every cell (Rempel 2017, f_A = 1 / gamma_A, with an isotropic inertia)
};

/// Runtime parameters of the Boris correction.
struct Params {
	Mode mode = Mode::none;
	amrex::Real speed = std::numeric_limits<amrex::Real>::infinity(); // c_B0: reduced speed of light at the floor
	amrex::Real flow_factor = 0.0;					  // the floor is max(c_B0, flow_factor * |u|)
	amrex::Real safety = 1.0;					  // beta: fraction of the CFL budget an adaptive cell may use
};

/// Left- and right-going characteristic speeds: the roots of (g lambda - un)(lambda - un) = ck^2.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto CharacteristicSpeeds(const double un, const double ck, const double g) -> std::pair<double, double>
{
	const double disc = std::sqrt((g - 1.0) * (g - 1.0) * un * un + 4.0 * g * ck * ck);
	return {((1.0 + g) * un - disc) / (2.0 * g), ((1.0 + g) * un + disc) / (2.0 * g)};
}

/// Largest signal speed for flow speed uabs and (ideal) fast speed cf.
/// Decreases monotonically with g, from uabs + cf (g = 1) to uabs (g -> infinity).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto MaxSignalSpeed(const double uabs, const double cf, const double g) -> double
{
	return CharacteristicSpeeds(uabs, cf, g).second;
}

/// gamma_A = 1 + v_A^2 / c_floor^2 at the floor c_floor = max(c_B0, flow_factor * |u|).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto FloorGamma(const double rho, const double b_sq, const double uabs, const double speed, const double flow_factor)
    -> double
{
	const double c_floor = std::max(speed, flow_factor * uabs);
	return 1.0 + b_sq / (rho * c_floor * c_floor);
}

/// gamma_A = sqrt(1 + (v_A / c_floor)^4), c_floor = max(c_B0, flow_factor * |u|): the sharpened form of Rempel (2017, f_A = 1 / gamma_A).
/// It is never larger than FloorGamma, so its signal speed is never smaller.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto RempelGamma(const double rho, const double b_sq, const double uabs, const double speed, const double flow_factor)
    -> double
{
	const double c_floor = std::max(speed, flow_factor * uabs);
	const double x_sq = b_sq / (rho * c_floor * c_floor); // (v_A / c_floor)^2
	return std::sqrt(1.0 + x_sq * x_sq);
}

/// gamma_A that a mode gives a cell before the adaptive choice: RempelGamma for the rempel mode, FloorGamma otherwise.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto BaseGamma(const Mode mode, const double rho, const double b_sq, const double uabs, const double speed,
							const double flow_factor) -> double
{
	return (mode == Mode::rempel) ? RempelGamma(rho, b_sq, uabs, speed, flow_factor) : FloorGamma(rho, b_sq, uabs, speed, flow_factor);
}

/// Smallest gamma_A >= 1 for which MaxSignalSpeed(uabs, cf, gamma_A) <= s_target (infinity if none exists).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto NeededGamma(const double uabs, const double cf, const double s_target) -> double
{
	if (s_target <= uabs) {
		return std::numeric_limits<double>::infinity();
	}
	return std::max(1.0, (cf * cf / (s_target - uabs) + uabs) / s_target);
}

/// One velocity component after a momentum source (gravity, driving, a user source) with the Boris correction.
/// The source acts on the momentum the fluxes update, m_B = (rho + rhoA) u, so its impulse dm accelerates the gas
/// by dm / (rho + rhoA): a force per mass g gives g / gamma_A, the factor of the pressure gradient and the Lorentz
/// force, and a corrected cell keeps its hydrostatic balance. u0 and rho0 are the velocity and density before the
/// source, rho the density after it. Written as a correction to u0, so that m_B is not formed where rhoA >> rho.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto SourceVelocity(const double u0, const double rho0, const double rho, const double dm, const double rhoA)
    -> double
{
	return u0 + (dm + (rho0 - rho) * u0) / (rho + rhoA);
}
/// HLL flux for two cells with different extra inertia (rhoA_L for x < 0, rhoA_R for x > 0), from the integral
/// conservation law over the fan [S_L, S_R] (S_L <= 0 <= S_R, S_L < S_R). One star state (rho*, u*, E*) fills the
/// fan; its momentum is (rho* + rhoA_L) u* on the left of the face and (rho* + rhoA_R) u* on the right.
/// U_L and U_R are the Boris-conserved states {rho, (rho + rhoA) u (3 components), E + rhoA u^2 / 2, ...}, each
/// with the inertia of its own side; F_L and F_R are the ideal fluxes. For a uniform primitive state the result
/// is the physical flux for any rhoA_L and rhoA_R.
template <typename array_t>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto HLLFlux(array_t const &U_L, array_t const &U_R, array_t const &F_L, array_t const &F_R, const double S_L,
						      const double S_R, const double rhoA_L, const double rhoA_R) -> array_t
{
	const double width = S_R - S_L;
	// integral of the conserved variables over the fan, per unit time
	const array_t R = S_R * U_R - S_L * U_L - (F_R - F_L);
	array_t U_star = R / width;
	const double rho_star = U_star[0];
	const double inertia = S_R * rhoA_R - S_L * rhoA_L;
	const double denom = width * rho_star + inertia;
	const double u_star = R[1] / denom;
	const double v_star = R[2] / denom;
	const double w_star = R[3] / denom;
	const double v_sq_star = u_star * u_star + (v_star * v_star + w_star * w_star);
	const double E_star = (R[4] - 0.5 * v_sq_star * inertia) / width; // without the rhoA u^2 / 2 part
	// star state on the left of the face, in the variables of the left cell
	U_star[1] = (rho_star + rhoA_L) * u_star;
	U_star[2] = (rho_star + rhoA_L) * v_star;
	U_star[3] = (rho_star + rhoA_L) * w_star;
	U_star[4] = E_star + 0.5 * rhoA_L * v_sq_star;
	return F_L + S_L * (U_star - U_L);
}
} // namespace quokka::boris

#endif // BORIS_HPP_
