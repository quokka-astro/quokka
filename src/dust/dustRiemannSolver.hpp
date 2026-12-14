// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef DUSTRIEMANNSOLVER_HPP_ // NOLINT
#define DUSTRIEMANNSOLVER_HPP_

#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"

#include "dust/DustState.hpp"
#include "physics_info.hpp"
#include "util/valarray.hpp"

namespace quokka::Riemann
{
// dust Riemann solver following Huang & Bai (2022).
template <typename problem_t, int fluxdim>
AMREX_FORCE_INLINE AMREX_GPU_DEVICE auto dustRiemannSolver(quokka::DustState const &sL, quokka::DustState const &sR) -> quokka::valarray<double, fluxdim>
{
	quokka::valarray<double, fluxdim> F{};

	double const massFluxL = sL.u > 0 ? sL.rho * sL.u : 0;
	double const massFluxR = sR.u < 0 ? sR.rho * sR.u : 0;
	F[0] = massFluxL + massFluxR;
	F[1] = massFluxL * sL.u + massFluxR * sR.u;
	F[2] = massFluxL * sL.v + massFluxR * sR.v;
	F[3] = massFluxL * sL.w + massFluxR * sR.w;

	if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
		F[4] = (sL.u > 0 ? sL.numberDensity * sL.u : 0) + (sR.u < 0 ? sR.numberDensity * sR.u : 0);
	}

	return F;
}
} // namespace quokka::Riemann

#endif // DUSTRIEMANNSOLVER_HPP_