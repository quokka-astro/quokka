#ifndef FLD_FIELD_OPS_H_
#define FLD_FIELD_OPS_H_

#include "DiffusionHierarchy.H"

#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MultiFab.H>

#include <memory>

namespace quokka::fld
{

using LevelData = amrex::Vector<std::unique_ptr<amrex::MultiFab>>;
using FaceData = amrex::Vector<amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>>;

[[nodiscard]] LevelData make_cell_data(DiffusionHierarchy const &hierarchy, int ncomp, int nghost);

[[nodiscard]] FaceData make_face_data(DiffusionHierarchy const &hierarchy, int ncomp = 1, int nghost = 0);

[[nodiscard]] LevelData clone_level_data(LevelData const &source);

void copy_level_data(LevelData &destination, LevelData const &source, int nghost = 0);

// Copy valid cells and every source ghost cell into compatible storage.
void copy_level_data_with_ghosts(LevelData &destination, LevelData const &source);

void set_level_data(LevelData &data, amrex::Real value);

void lincomb_level_data(LevelData &destination, amrex::Real a, LevelData const &lhs, amrex::Real b, LevelData const &rhs);

void saxpy_level_data(LevelData &destination, amrex::Real a, LevelData const &source);

void fill_level_ghosts(LevelData &data, DiffusionHierarchy const &hierarchy);

void average_down_hierarchy(LevelData &data, DiffusionHierarchy const &hierarchy);

[[nodiscard]] amrex::Vector<amrex::MultiFab *> get_level_ptrs(LevelData &data);

[[nodiscard]] amrex::Vector<amrex::MultiFab const *> get_level_const_ptrs(LevelData const &data);

[[nodiscard]] amrex::Vector<amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM>> get_face_const_ptrs(FaceData const &data);

[[nodiscard]] amrex::Real composite_weighted_dot(LevelData const &lhs, LevelData const &rhs, DiffusionHierarchy const &hierarchy,
						 amrex::Vector<amrex::iMultiFab> const &masks, bool local_only = false);

// Local (this rank's) composite_weighted_dot of `lhs` with each of `rhs`,
// with one synchronization for all of them.
void composite_weighted_dots(LevelData const &lhs, amrex::Vector<LevelData const *> const &rhs, DiffusionHierarchy const &hierarchy,
			     amrex::Vector<amrex::iMultiFab> const &masks, amrex::Vector<amrex::Real> &result);

[[nodiscard]] amrex::Real composite_maximum(LevelData const &data, amrex::Vector<amrex::iMultiFab> const &masks);

// With local_only, this rank's maximum, for a caller that reduces several
// maxima at once.
[[nodiscard]] amrex::Real composite_maximum_difference(LevelData const &lhs, LevelData const &rhs, amrex::Vector<amrex::iMultiFab> const &masks,
						       bool local_only = false);

[[nodiscard]] bool composite_all_finite(LevelData const &data, amrex::Vector<amrex::iMultiFab> const &masks);

} // namespace quokka::fld

#endif
