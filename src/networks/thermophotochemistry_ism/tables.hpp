// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_
#define NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_

/// \file tables.hpp
/// \brief The table lookups of the jaff-generated ISM networks (network.hpp of thermophotochemistry_ism and of
/// thermophotochemistry_ism_molecular, which includes this file): the functions named *interp* that their .jfunc files
/// call. jaff does not write this file. The lookups enter only the heating and cooling, whose Jacobian is numerical, so
/// their derivatives (*_partial_N) are not needed.

#include <cmath>

#include "AMReX.H"
#include "AMReX_Algorithm.H"
#include "AMReX_Array.H"
#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"

#include "cooling/GrackleNTTable.hpp"

namespace quokka::networks
{

/// The CIE electron fraction x_e = n_e / n_H of the Grackle (n_H, T) table (ism_cooling.grackle_nT_table), bilinear in
/// the logarithms and held at the table edge outside it.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto xe_cie_interp2d(amrex::Real nH, amrex::Real T) -> amrex::Real
{
	const auto *table = quokka::ISMCooling::GetGrackleNTTable();
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(table != nullptr,
					 "thermophotochemistry_ism: the Grackle (nH, T) table is not registered (ism_cooling.grackle_nT_table)");
	return quokka::ISMCooling::LookupGrackleNT(nH, T, *table).xe;
}

namespace detail
{
/// The cell of a table axis that holds x: i in [0, n - 2], with xs[i] <= x < xs[i + 1] inside the axis. Outside it, the
/// first or last cell, so that the lookup extrapolates linearly (as Athena++ Interpolation::LinearInterpIndex, but
/// without its index -1 at x = xs[0]).
template <int n> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto co_table_cell(amrex::GpuArray<amrex::Real, n> const &xs, amrex::Real x) -> int
{
	int i = 0;
	while (i < n - 2 && x >= xs[i + 1]) {
		++i;
	}
	return i;
}
} // namespace detail

/// The CO rotational cooling per CO molecule [erg s^-1] of Omukai et al. (2010), as Athena++ Thermo::CoolingCOR (M. Gong,
/// BSD-3) and TIGRESS-NCR: inv_L = 1/L0 + n_eff/L_LTE + (1/L0) (n_eff/n_half)^alpha (1 - n_half L0/L_LTE) and the
/// rate n_eff (1 - e^-T)^1000 / inv_L. L0(T) is linear in T, and L_LTE, n_half and alpha are bilinear in (T,
/// log10 N_CO,eff), all extrapolated linearly outside the tables. T [K] must be capped at 2000 K by the caller (the
/// .jfunc does), NCOeff = n_CO / |dv/dr| [cm^-3 s], neff [cm^-3] the effective collider density.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto co_cooling_interp(amrex::Real T, amrex::Real NCOeff, amrex::Real neff) -> amrex::Real
{
	constexpr int nT = 11;
	constexpr int nN = 11;
	// T [K]
	constexpr amrex::GpuArray<amrex::Real, nT> Tco{10, 20, 30, 50, 80, 100, 300, 600, 1000, 1500, 2000};
	// log10 N_CO,eff [cm^-2 (km/s)^-1]
	constexpr amrex::GpuArray<amrex::Real, nN> Nco{14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0};
	// -log10 L0 [erg cm^3 s^-1]; the values at T >= 300 K are DESPOTIC's, as in Athena++
	constexpr amrex::GpuArray<amrex::Real, nT> L0co{24.77,	     24.38,	  24.21,       24.03,	    23.89,	23.82,
							23.34238089, 22.99832519, 22.75384686, 22.56640625, 22.43740866};
	// -log10 L_LTE [erg s^-1], log10 n_half [cm^-3] and alpha; row iN (N_CO,eff), column iT (T): [iN * nT + iT]
	constexpr amrex::GpuArray<amrex::Real, nN * nT> LLTEco{21.08, 20.35, 19.94, 19.45, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55, //
							       21.09, 20.35, 19.95, 19.45, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55, //
							       21.11, 20.37, 19.96, 19.46, 19.01, 18.80, 17.81, 17.23, 16.86, 16.66, 16.55, //
							       21.18, 20.40, 19.98, 19.47, 19.02, 18.81, 17.82, 17.23, 16.87, 16.66, 16.55, //
							       21.37, 20.51, 20.05, 19.52, 19.05, 18.83, 17.82, 17.23, 16.87, 16.66, 16.55, //
							       21.67, 20.73, 20.23, 19.64, 19.13, 18.90, 17.85, 17.25, 16.88, 16.67, 16.56, //
							       22.04, 21.05, 20.52, 19.87, 19.32, 19.06, 17.92, 17.28, 16.90, 16.69, 16.58, //
							       22.44, 21.42, 20.86, 20.19, 19.60, 19.33, 18.08, 17.38, 16.97, 16.75, 16.63, //
							       22.87, 21.82, 21.24, 20.55, 19.95, 19.66, 18.34, 17.59, 17.15, 16.91, 16.78, //
							       23.30, 22.23, 21.65, 20.94, 20.32, 20.03, 18.67, 17.89, 17.48, 17.26, 17.12, //
							       23.76, 22.66, 22.06, 21.35, 20.71, 20.42, 19.03, 18.26, 17.93, 17.74, 17.61};
	constexpr amrex::GpuArray<amrex::Real, nN * nT> nhalfco{3.29,	3.49,  3.67,  3.97, 4.30, 4.46, 5.17, 5.47, 5.53, 5.30, 4.70, //
								3.27,	3.48,  3.66,  3.96, 4.30, 4.45, 5.16, 5.47, 5.53, 5.30, 4.70, //
								3.22,	3.45,  3.64,  3.94, 4.29, 4.45, 5.16, 5.47, 5.53, 5.30, 4.70, //
								3.07,	3.34,  3.56,  3.89, 4.26, 4.42, 5.15, 5.46, 5.52, 5.30, 4.70, //
								2.72,	3.09,  3.35,  3.74, 4.16, 4.34, 5.13, 5.45, 5.51, 5.29, 4.68, //
								2.24,	2.65,  2.95,  3.42, 3.92, 4.14, 5.06, 5.41, 5.48, 5.26, 4.64, //
								1.74,	2.15,  2.47,  2.95, 3.49, 3.74, 4.86, 5.30, 5.39, 5.17, 4.53, //
								1.24,	1.65,  1.97,  2.45, 3.00, 3.25, 4.47, 5.02, 5.16, 4.94, 4.27, //
								0.742,	1.15,  1.47,  1.95, 2.50, 2.75, 3.98, 4.57, 4.73, 4.52, 3.84, //
								0.242,	0.652, 0.966, 1.45, 2.00, 2.25, 3.48, 4.07, 4.24, 4.03, 3.35, //
								-0.258, 0.152, 0.466, 0.95, 1.50, 1.75, 2.98, 3.57, 3.74, 3.53, 2.85};
	constexpr amrex::GpuArray<amrex::Real, nN * nT> alphaco{0.439, 0.409, 0.392, 0.370, 0.361, 0.357, 0.385, 0.437, 0.428, 0.354, 0.322, //
								0.436, 0.407, 0.391, 0.368, 0.359, 0.356, 0.385, 0.437, 0.427, 0.354, 0.322, //
								0.428, 0.401, 0.385, 0.364, 0.356, 0.352, 0.383, 0.436, 0.427, 0.352, 0.320, //
								0.416, 0.388, 0.373, 0.353, 0.347, 0.345, 0.380, 0.434, 0.425, 0.349, 0.316, //
								0.416, 0.378, 0.360, 0.338, 0.332, 0.330, 0.371, 0.429, 0.421, 0.341, 0.307, //
								0.450, 0.396, 0.367, 0.334, 0.322, 0.317, 0.355, 0.419, 0.414, 0.329, 0.292, //
								0.492, 0.435, 0.403, 0.362, 0.339, 0.329, 0.343, 0.406, 0.401, 0.317, 0.276, //
								0.529, 0.473, 0.441, 0.404, 0.381, 0.370, 0.362, 0.410, 0.392, 0.316, 0.272, //
								0.555, 0.503, 0.473, 0.440, 0.423, 0.414, 0.418, 0.446, 0.404, 0.335, 0.289, //
								0.582, 0.528, 0.499, 0.469, 0.457, 0.451, 0.470, 0.487, 0.432, 0.364, 0.310, //
								0.596, 0.546, 0.519, 0.492, 0.483, 0.479, 0.510, 0.516, 0.448, 0.372, 0.313};

	const amrex::Real facT = std::pow(1.0 - std::exp(-T), 1.0e3);
	const amrex::Real logN = std::log10(NCOeff * 1.0e5 + 1.0e13); // cm^-2 (km/s)^-1, floored for a small N_CO,eff
	const int iT = detail::co_table_cell<nT>(Tco, T);
	const int iN = detail::co_table_cell<nN>(Nco, logN);
	const amrex::Real wT = (T - Tco[iT]) / (Tco[iT + 1] - Tco[iT]);
	const amrex::Real wN = (logN - Nco[iN]) / (Nco[iN + 1] - Nco[iN]);
	auto bilinear = [&](amrex::GpuArray<amrex::Real, nN * nT> const &f) {
		const amrex::Real lo = f[iN * nT + iT] + (f[iN * nT + iT + 1] - f[iN * nT + iT]) * wT;
		const amrex::Real hi = f[(iN + 1) * nT + iT] + (f[(iN + 1) * nT + iT + 1] - f[(iN + 1) * nT + iT]) * wT;
		return lo + (hi - lo) * wN;
	};
	const amrex::Real L0 = std::pow(10.0, -(L0co[iT] + (L0co[iT + 1] - L0co[iT]) * wT));
	const amrex::Real LLTE = std::pow(10.0, -bilinear(LLTEco));
	const amrex::Real nhalf = std::pow(10.0, bilinear(nhalfco));
	const amrex::Real alpha = bilinear(alphaco);
	const amrex::Real inv_L = 1.0 / L0 + neff / LLTE + 1.0 / L0 * std::pow(neff / nhalf, alpha) * (1.0 - nhalf * L0 / LLTE);
	return neff * facT / inv_L;
}

} // namespace quokka::networks

#endif // NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_
