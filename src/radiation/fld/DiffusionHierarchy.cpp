#include "DiffusionHierarchy.H"

#include <AMReX.H>
#include <AMReX_MultiFabUtil.H>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

void validate_hierarchy(DiffusionHierarchy const &hierarchy)
{
	int const nlevels = static_cast<int>(hierarchy.geom.size());
	AMREX_ALWAYS_ASSERT(nlevels > 0);
	AMREX_ALWAYS_ASSERT(static_cast<int>(hierarchy.grids.size()) == nlevels);
	AMREX_ALWAYS_ASSERT(static_cast<int>(hierarchy.dmap.size()) == nlevels);
	AMREX_ALWAYS_ASSERT(static_cast<int>(hierarchy.ref_ratio.size()) == nlevels - 1);

	for (int level = 0; level < nlevels; ++level) {
		AMREX_ALWAYS_ASSERT(hierarchy.grids[level].ixType().cellCentered());
		AMREX_ALWAYS_ASSERT(hierarchy.geom[level].Domain().contains(hierarchy.grids[level].minimalBox()));
		if (level + 1 < nlevels) {
			auto const &ratio = hierarchy.ref_ratio[level];
			AMREX_ALWAYS_ASSERT(ratio.allGT(1));
			AMREX_ALWAYS_ASSERT(hierarchy.geom[level + 1].Domain() == amrex::refine(hierarchy.geom[level].Domain(), ratio));
			BoxArray coarse_fine = hierarchy.grids[level + 1];
			coarse_fine.coarsen(ratio);
			for (int ibox = 0; ibox < coarse_fine.size(); ++ibox) {
				AMREX_ALWAYS_ASSERT(hierarchy.grids[level].contains(coarse_fine[ibox]));
			}
		}
	}
}

auto make_composite_masks(DiffusionHierarchy const &hierarchy, int nghost, MFInfo const &info) -> Vector<iMultiFab>
{
	validate_hierarchy(hierarchy);
	AMREX_ALWAYS_ASSERT(nghost >= 0);
	int const nlevels = static_cast<int>(hierarchy.geom.size());
	Vector<iMultiFab> masks(nlevels);
	for (int level = 0; level < nlevels; ++level) {
		if (level + 1 < nlevels) {
			masks[level] = amrex::makeFineMask(hierarchy.grids[level], hierarchy.dmap[level], IntVect(nghost), hierarchy.grids[level + 1],
							   hierarchy.ref_ratio[level], hierarchy.geom[level].periodicity(), 1, 0, info);
		} else {
			masks[level].define(hierarchy.grids[level], hierarchy.dmap[level], 1, nghost, info);
			masks[level].setVal(1);
		}
	}
	return masks;
}

} // namespace quokka::fld
