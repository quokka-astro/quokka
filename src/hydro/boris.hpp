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
	none,	 // ideal MHD
	global,	 // rho_A = B^2 / c_B0^2 in every cell
	adaptive // smallest rho_A that is stable at the current time step, never more than B^2 / c_B0^2
};

/// Runtime parameters of the Boris correction.
struct Params {
	Mode mode = Mode::none;
	amrex::Real speed = std::numeric_limits<amrex::Real>::infinity(); // c_B0: reduced speed of light at the floor
	amrex::Real flow_factor = 0.0;					   // the floor is max(c_B0, flow_factor * |u|)
	amrex::Real safety = 0.9;					   // beta: fraction of the CFL budget an adaptive cell may use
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
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto FloorGamma(const double rho, const double b_sq, const double uabs, const double speed,
							 const double flow_factor) -> double
{
	const double c_floor = std::max(speed, flow_factor * uabs);
	return 1.0 + b_sq / (rho * c_floor * c_floor);
}

/// Smallest gamma_A >= 1 for which MaxSignalSpeed(uabs, cf, gamma_A) <= s_target (infinity if none exists).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto NeededGamma(const double uabs, const double cf, const double s_target) -> double
{
	if (s_target <= uabs) {
		return std::numeric_limits<double>::infinity();
	}
	return std::max(1.0, (cf * cf / (s_target - uabs) + uabs) / s_target);
}
} // namespace quokka::boris

#endif // BORIS_HPP_
