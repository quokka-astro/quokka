// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_
#define NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_

/// \file tables.hpp
/// \brief The table lookups of the jaff-generated ISM network (network.hpp): the functions named *interp* that its
/// .jfunc calls. jaff does not write this file. The network has no analytic Jacobian, so the derivatives of the
/// lookups (*_partial_N) are not needed.

#include "AMReX.H"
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

} // namespace quokka::networks

#endif // NETWORKS_THERMOPHOTOCHEMISTRY_ISM_TABLES_HPP_
