#ifndef DIFFUSION_HIERARCHY_H_
#define DIFFUSION_HIERARCHY_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

namespace quokka::fld
{

struct DiffusionHierarchy {
	amrex::Vector<amrex::Geometry> geom;
	amrex::Vector<amrex::BoxArray> grids;
	amrex::Vector<amrex::DistributionMapping> dmap;
	amrex::Vector<amrex::IntVect> ref_ratio;
};

void validate_hierarchy(DiffusionHierarchy const &hierarchy);

[[nodiscard]] amrex::Vector<amrex::iMultiFab> make_composite_masks(DiffusionHierarchy const &hierarchy, int nghost = 0,
								   amrex::MFInfo const &info = amrex::MFInfo());

} // namespace quokka::fld

#endif
