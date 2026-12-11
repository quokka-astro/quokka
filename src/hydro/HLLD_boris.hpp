// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef HLLD_BORIS_HPP_ // NOLINT
#define HLLD_BORIS_HPP_

#include <array>
#include <cmath>

#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include <AMReX.H>
#include <AMReX_REAL.H>

#include "hydro/HLLD.hpp"
#include "hydro/HydroState.hpp"
#include "hydro/boris.hpp"
#include "util/valarray.hpp"

namespace quokka::Riemann
{
// HLLD solver for the Boris-corrected MHD system. The extra inertia is frozen and piecewise constant: rhoA_L in
// the left cell and rhoA_R in the right cell.
//
// The conserved variables are rho, (rho + rhoA) u, E + rhoA u^2 / 2 and B; the fluxes are those of ideal MHD.
// The derivation follows Miyoshi & Kusano (2005), hereafter MK5, with these changes (rhoA of the wave's own side):
//  - the outer speeds are the exact fast speeds of the modified system (see hydro/boris.hpp);
//  - in the jump conditions rho (S - u) becomes C = rho (S - u) + rhoA S;
//  - the Alfven speeds S* are the roots of (rho* + rhoA) S^2 - (2 rho* + rhoA) S_M S + rho* S_M^2 - Bx^2 = 0;
//  - the double-star states use K = rho* (S* - S_M) + rhoA S* in place of -/+ sqrt(rho*) |Bx|.
// For rhoA_L = rhoA_R = 0 it reduces to the HLLD solver in HLLD.hpp (including its MM21 corrections).
// For a uniform primitive state it returns the physical flux for any rhoA_L, rhoA_R.
// The Alfven speeds are limited to [S_L, S_R]. If S_M is not between them, the HLL flux is returned.
template <typename problem_t, int N_scalars, int N_mscalars, int fluxdim>
AMREX_FORCE_INLINE AMREX_GPU_DEVICE auto HLLD_Boris(quokka::HydroState<N_scalars, N_mscalars> const &sL, quokka::HydroState<N_scalars, N_mscalars> const &sR,
						    const double gamma, const double bx, const double perp_v_jump, const double rhoA_L, const double rhoA_R)
    -> std::tuple<quokka::valarray<double, fluxdim>, double, double>
{
	using state_t = quokka::HydroState<N_scalars, N_mscalars>;
	using array_t = quokka::valarray<double, fluxdim>;
	const bool is_isothermal = (gamma == 1.0);
	const double bx_sq = SQUARE(bx);

	// Boris-conserved state: {rho, (rho+rhoA) u, (rho+rhoA) v, (rho+rhoA) w, E + rhoA |u|^2 / 2, Eint, scalars}
	auto cons = [=](const double rho, const double u, const double v, const double w, const double E_boris, const double Eint,
			amrex::GpuArray<double, N_scalars> const &scalar, const double rhoA) -> array_t {
		array_t U = {rho, (rho + rhoA) * u, (rho + rhoA) * v, (rho + rhoA) * w, E_boris, Eint};
		for (int n = 0; n < N_scalars; ++n) {
			U[fluxdim - N_scalars + n] = scalar[n];
		}
		return U;
	};
	// ideal MHD flux of a left or right state
	auto flux = [=](state_t const &s, const double E, const double ptot) -> array_t {
		array_t F = {s.rho * s.u,
			     s.rho * s.u * s.u + ptot - bx_sq,
			     s.rho * s.u * s.v - bx * s.by,
			     s.rho * s.u * s.w - bx * s.bz,
			     s.u * (E + ptot - bx_sq) - bx * (s.v * s.by + s.w * s.bz),
			     s.Eint * s.u};
		for (int n = 0; n < N_scalars; ++n) {
			F[fluxdim - N_scalars + n] = s.scalar[n] * s.u;
		}
		return F;
	};

	const double v_sq_L = SQUARE(sL.u) + (SQUARE(sL.v) + SQUARE(sL.w));
	const double v_sq_R = SQUARE(sR.u) + (SQUARE(sR.v) + SQUARE(sR.w));
	const double b_sq_L = bx_sq + (SQUARE(sL.by) + SQUARE(sL.bz));
	const double b_sq_R = bx_sq + (SQUARE(sR.by) + SQUARE(sR.bz));
	const double ptot_L = sL.P + 0.5 * b_sq_L;
	const double ptot_R = sR.P + 0.5 * b_sq_R;
	const double E_L = is_isothermal ? 0.0 : (0.5 * sL.rho * v_sq_L + 0.5 * b_sq_L + sL.P / (gamma - 1.0));
	const double E_R = is_isothermal ? 0.0 : (0.5 * sR.rho * v_sq_R + 0.5 * b_sq_R + sR.P / (gamma - 1.0));
	const double EB_L = is_isothermal ? 0.0 : (E_L + 0.5 * rhoA_L * v_sq_L);
	const double EB_R = is_isothermal ? 0.0 : (E_R + 0.5 * rhoA_R * v_sq_R);

	const array_t U_L = cons(sL.rho, sL.u, sL.v, sL.w, EB_L, sL.Eint, sL.scalar, rhoA_L);
	const array_t U_R = cons(sR.rho, sR.u, sR.v, sR.w, EB_R, sR.Eint, sR.scalar, rhoA_R);
	const array_t F_L = flux(sL, E_L, ptot_L);
	const array_t F_R = flux(sR, E_R, ptot_R);

	//--- outer wave speeds: exact fast speeds of the Boris system

	const double cf_L = FastMagnetoSonicSpeed(gamma, sL, bx);
	const double cf_R = FastMagnetoSonicSpeed(gamma, sR, bx);
	const double cf_max = std::max(cf_L, cf_R);
	const auto [lm_L, lp_L] = quokka::boris::CharacteristicSpeeds(sL.u, cf_L, 1.0 + rhoA_L / sL.rho);
	const auto [lm_R, lp_R] = quokka::boris::CharacteristicSpeeds(sR.u, cf_R, 1.0 + rhoA_R / sR.rho);
	const double S_L = std::min(0.0, std::min(lm_L, lm_R));
	const double S_R = std::max(0.0, std::max(lp_L, lp_R));
	const double fspd_m = -S_L;
	const double fspd_p = S_R;

	// one-sided fan: the flux is F_L or F_R
	if (S_L >= 0.0) {
		return std::make_tuple(F_L, fspd_m, fspd_p);
	}
	if (S_R <= 0.0) {
		return std::make_tuple(F_R, fspd_m, fspd_p);
	}
	// two-wave HLL flux (fallback, and shock blending as in HLLD.hpp)
	const array_t F_HLL = quokka::boris::HLLFlux(U_L, U_R, F_L, F_R, S_L, S_R, rhoA_L, rhoA_R);

	//--- middle speed and total pressure

	const double C_L = sL.rho * (S_L - sL.u) + rhoA_L * S_L; // < 0
	const double C_R = sR.rho * (S_R - sR.u) + rhoA_R * S_R; // > 0
	const double S_M = (C_R * sR.u - C_L * sL.u + (ptot_L - ptot_R)) / (C_R - C_L);

	// MM21 low-Mach correction of the total pressure (eqns 14-16), as in HLLD.hpp
	const double ca_sq_L = b_sq_L / sL.rho;
	const double ca_sq_R = b_sq_R / sR.rho;
	const double cu_sq_L = 0.5 * ((ca_sq_L + v_sq_L) + std::sqrt(std::max(0.0, SQUARE(ca_sq_L + v_sq_L) - 4.0 * v_sq_L * bx_sq / sL.rho)));
	const double cu_sq_R = 0.5 * ((ca_sq_R + v_sq_R) + std::sqrt(std::max(0.0, SQUARE(ca_sq_R + v_sq_R) - 4.0 * v_sq_R * bx_sq / sR.rho)));
	const double cu_max = std::sqrt(std::max({0.0, cu_sq_L, cu_sq_R}));
	const double chi = std::min(1.0, cu_max / std::max(1e-14, cf_max));
	const double phi = chi * (2.0 - chi);
	const double ptot_star = (C_R * ptot_L - C_L * ptot_R + phi * C_L * C_R * (sR.u - sL.u)) / (C_R - C_L);

	//--- star states of one side

	struct Star {
		double rho, v, w, by, bz, EB, Eint, S_alf, K;
	};
	auto star = [=](state_t const &s, const double S, const double C, const double ptot, const double E, const double EB, const double rhoA,
			const double sign) -> Star {
		Star r{};
		const double ratio = (S - s.u) / (S - S_M);
		r.rho = s.rho * ratio;
		r.Eint = s.Eint * ratio;
		const double den = C * (S - S_M) - bx_sq;
		if (std::abs(den) < DELTA * ptot_star) {
			// degenerate case
			r.v = s.v;
			r.w = s.w;
			r.by = s.by;
			r.bz = s.bz;
		} else {
			const double fv = bx * (S_M - s.u) / den;
			const double fb = (C * (S - s.u) - bx_sq) / den;
			r.v = s.v - s.by * fv;
			r.w = s.w - s.bz * fv;
			r.by = s.by * fb;
			r.bz = s.bz * fb;
		}
		const double vb = s.u * bx + (s.v * s.by + s.w * s.bz);
		const double vb_star = S_M * bx + (r.v * r.by + r.w * r.bz);
		const double v_sq_star = SQUARE(S_M) + (SQUARE(r.v) + SQUARE(r.w));
		r.EB = is_isothermal ? 0.0 : (S * EB - s.u * (E + ptot) + ptot_star * S_M + bx * (vb - vb_star) - 0.5 * rhoA * S_M * v_sq_star) / (S - S_M);
		if (!(r.rho > 0.0)) {
			// not a physical star state: skip the Alfven speed (the ordering check below returns the HLL flux)
			r.S_alf = S;
			r.K = 0.0;
			return r;
		}
		// Alfven speed of the Boris system
		r.S_alf = ((2.0 * r.rho + rhoA) * S_M + sign * std::sqrt(SQUARE(rhoA * S_M) + 4.0 * (r.rho + rhoA) * bx_sq)) / (2.0 * (r.rho + rhoA));
		// keep it inside the fan: it coincides with the fast speed when B is along the normal and v_A > c_s
		r.S_alf = (sign < 0.0) ? std::max(r.S_alf, S) : std::min(r.S_alf, S);
		r.K = r.rho * (r.S_alf - S_M) + rhoA * r.S_alf;
		return r;
	};
	const Star sl = star(sL, S_L, C_L, ptot_L, E_L, EB_L, rhoA_L, -1.0);
	const Star sr = star(sR, S_R, C_R, ptot_R, E_R, EB_R, rhoA_R, 1.0);

	// S_M must lie between the Alfven speeds; fall back to HLL if it does not
	const bool ordered = (sl.S_alf <= S_M) && (S_M <= sr.S_alf) && (sl.rho > 0.0) && (sr.rho > 0.0);
	if (!ordered) {
		return std::make_tuple(F_HLL, fspd_m, fspd_p);
	}

	// scalars of the star states
	amrex::GpuArray<double, N_scalars> scalar_sl{};
	amrex::GpuArray<double, N_scalars> scalar_sr{};
	for (int n = 0; n < N_scalars; ++n) {
		scalar_sl[n] = sL.scalar[n] * (sl.rho / sL.rho);
		scalar_sr[n] = sR.scalar[n] * (sr.rho / sR.rho);
	}
	const array_t U_sl = cons(sl.rho, S_M, sl.v, sl.w, sl.EB, sl.Eint, scalar_sl, rhoA_L);
	const array_t U_sr = cons(sr.rho, S_M, sr.v, sr.w, sr.EB, sr.Eint, scalar_sr, rhoA_R);

	// double-star states: v, w, by, bz are the same on both sides
	array_t U_dl = U_sl;
	array_t U_dr = U_sr;
	const double dK = sr.K - sl.K;
	if (bx_sq > 0.0 && dK > 0.0) {
		const double v_d = (sr.K * sr.v - sl.K * sl.v + bx * (sr.by - sl.by)) / dK;
		const double w_d = (sr.K * sr.w - sl.K * sl.w + bx * (sr.bz - sl.bz)) / dK;
		// by_d from the left and from the right jump conditions agree; average them for symmetry
		const double by_d = 0.5 * ((sl.by - sl.K * (v_d - sl.v) / bx) + (sr.by - sr.K * (v_d - sr.v) / bx));
		const double bz_d = 0.5 * ((sl.bz - sl.K * (w_d - sl.w) / bx) + (sr.bz - sr.K * (w_d - sr.w) / bx));
		const double v_sq_d = SQUARE(S_M) + (SQUARE(v_d) + SQUARE(w_d));
		const double vb_d = v_d * by_d + w_d * bz_d;
		auto energy_d = [=](Star const &r, const double rhoA) -> double {
			const double dS = r.S_alf - S_M;
			if (is_isothermal || dS == 0.0) {
				return r.EB;
			}
			const double v_sq_star = SQUARE(S_M) + (SQUARE(r.v) + SQUARE(r.w));
			return r.EB + (-0.5 * rhoA * S_M * (v_sq_d - v_sq_star) - bx * (vb_d - (r.v * r.by + r.w * r.bz))) / dS;
		};
		U_dl = cons(sl.rho, S_M, v_d, w_d, energy_d(sl, rhoA_L), sl.Eint, scalar_sl, rhoA_L);
		U_dr = cons(sr.rho, S_M, v_d, w_d, energy_d(sr, rhoA_R), sr.Eint, scalar_sr, rhoA_R);
	}

	//--- flux

	array_t F_x{};
	if (sl.S_alf >= 0.0) {
		F_x = F_L + S_L * (U_sl - U_L);
	} else if (S_M >= 0.0) {
		F_x = F_L + S_L * (U_sl - U_L) + sl.S_alf * (U_dl - U_sl);
	} else if (sr.S_alf > 0.0) {
		F_x = F_R + S_R * (U_sr - U_R) + sr.S_alf * (U_dr - U_sr);
	} else {
		F_x = F_R + S_R * (U_sr - U_R);
	}

	// shock sensor of MM21 eqn 10: blend toward HLL, as in HLLD.hpp
	const double para_v_jump = sR.u - sL.u; // negative -> compression
	double tp = (cf_max - std::min(para_v_jump, 0.0)) / std::max(1e-14, cf_max - std::min(perp_v_jump, 0.0));
	tp = amrex::Clamp(tp, 0.0, 1.0);
	const double theta = SQUARE(SQUARE(tp));
	if (theta < 1.0) {
		F_x = theta * F_x + (1.0 - theta) * F_HLL;
	}

	return std::make_tuple(std::move(F_x), fspd_m, fspd_p);
}
} // namespace quokka::Riemann

#endif // HLLD_BORIS_HPP_
