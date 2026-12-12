// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef NETWORKS_PRIMORDIAL_CHEM_TABLES_HPP_
#define NETWORKS_PRIMORDIAL_CHEM_TABLES_HPP_
/// \file tables.hpp
/// \brief The table lookup of the primordial_chem network, which the generated network.hpp calls: the escape probability
/// of H2 line cooling. Written by hand; jaff and regenerate.sh keep this file.
///
/// The table is log10 of the escape probability on a uniform grid of log10 of the column density N [cm^-2], 20 to 29, and
/// of the gas temperature T [K], log10 200 to log10 5000 (the file rounds these temperatures to 11 decimals). The lookup
/// is that of KROME's fit_anytab2D: bilinear in (log10 N, log10 T), and linear past the table's edges along its end
/// intervals. The *_partial_N functions are the derivatives with respect to argument N, the slopes of that same bilinear
/// patch, which the analytic Jacobian calls.

#include "AMReX_Algorithm.H"
#include "AMReX_Array.H"
#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

#include "h2_escape_omukai_data.hpp"

namespace quokka::networks
{

namespace h2_escape_omukai
{
constexpr amrex::Real log_ncol_min = 20.0;		 ///< log10 N [cm^-2] of the first column density
constexpr amrex::Real dlog_ncol = 1.0;			 ///< spacing of log10 N
constexpr amrex::Real log_temp_min = 2.3010299956639813; ///< log10 T [K] of the first temperature, log10 200
constexpr amrex::Real dlog_temp = 0.07357578993010723;	 ///< spacing of log10 T, (log10 5000 - log10 200) / 19

// Host code uses log_escape_host (h2_escape_omukai_data.hpp); device code reads this copy in GPU constant memory, since
// host code must not read constant memory and device code must not ODR-use host constexpr arrays.
static AMREX_GPU_CONSTANT const amrex::GpuArray<amrex::Real, n_ncol * n_temp> log_escape_device = log_escape_host;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto LogEscape(const int i, const int j) -> amrex::Real
{
	AMREX_IF_ON_DEVICE((return log_escape_device[i * n_temp + j];))
	AMREX_IF_ON_HOST((return log_escape_host[i * n_temp + j];))
}

/// The first index of the interval holding the position u on an axis of n points, u in units of the spacing from the
/// first point: the end intervals past either edge, as in KROME's fit_anytab1D.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto Interval(const amrex::Real u, const int n) -> int
{
	// clamp before the conversion, so that it cannot overflow
	const amrex::Real t = amrex::Clamp(u, 0.0, static_cast<amrex::Real>(n - 2));
	return static_cast<int>(t);
}

/// The interval holding (log10 N, log10 T), the position in it in units of the spacings, and the values at the interval's
/// two temperatures, interpolated along log10 N.
struct Patch {
	int i;		///< first index along log10 N
	int j;		///< first index along log10 T
	amrex::Real p;	///< position along log10 N within the interval, in units of the spacing
	amrex::Real q;	///< position along log10 T within the interval, in units of the spacing
	amrex::Real zl; ///< value along log10 N at temperature index j
	amrex::Real zr; ///< value along log10 N at temperature index j + 1
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto MakePatch(const amrex::Real log10_ncol, const amrex::Real log10_tgas) -> Patch
{
	Patch patch{};
	const amrex::Real u = (log10_ncol - log_ncol_min) / dlog_ncol;
	const amrex::Real v = (log10_tgas - log_temp_min) / dlog_temp;
	patch.i = Interval(u, n_ncol);
	patch.j = Interval(v, n_temp);
	patch.p = u - patch.i;
	patch.q = v - patch.j;
	patch.zl = patch.p * (LogEscape(patch.i + 1, patch.j) - LogEscape(patch.i, patch.j)) + LogEscape(patch.i, patch.j);
	patch.zr = patch.p * (LogEscape(patch.i + 1, patch.j + 1) - LogEscape(patch.i, patch.j + 1)) + LogEscape(patch.i, patch.j + 1);
	return patch;
}
} // namespace h2_escape_omukai

/// log10 of the escape probability of H2 line cooling at log10 of the column density N [cm^-2] and of the gas temperature
/// T [K], as KROME's H2opacity_omukai before its 10**
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto h2_escape_omukai_interp2d(const amrex::Real log10_ncol, const amrex::Real log10_tgas) -> amrex::Real
{
	const auto patch = h2_escape_omukai::MakePatch(log10_ncol, log10_tgas);
	return patch.q * (patch.zr - patch.zl) + patch.zl;
}

/// derivative of h2_escape_omukai_interp2d with respect to log10 N
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto h2_escape_omukai_interp2d_partial_0(const amrex::Real log10_ncol, const amrex::Real log10_tgas) -> amrex::Real
{
	using h2_escape_omukai::LogEscape;
	const auto patch = h2_escape_omukai::MakePatch(log10_ncol, log10_tgas);
	const amrex::Real dzl = LogEscape(patch.i + 1, patch.j) - LogEscape(patch.i, patch.j);
	const amrex::Real dzr = LogEscape(patch.i + 1, patch.j + 1) - LogEscape(patch.i, patch.j + 1);
	return (patch.q * (dzr - dzl) + dzl) / h2_escape_omukai::dlog_ncol;
}

/// derivative of h2_escape_omukai_interp2d with respect to log10 T
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto h2_escape_omukai_interp2d_partial_1(const amrex::Real log10_ncol, const amrex::Real log10_tgas) -> amrex::Real
{
	const auto patch = h2_escape_omukai::MakePatch(log10_ncol, log10_tgas);
	return (patch.zr - patch.zl) / h2_escape_omukai::dlog_temp;
}

} // namespace quokka::networks

#endif // NETWORKS_PRIMORDIAL_CHEM_TABLES_HPP_
