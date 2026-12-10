#ifndef HOST_STAGING_H_
#define HOST_STAGING_H_

#include <AMReX_FabArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include <memory>

// Robin boundary data staged for amrex::MLABecLaplacian (the MLMG
// preconditioner): ParallelCopy into MultiFabs with one ghost layer, whose
// exterior ghost cells MLABecLaplacian reads.  Despite the file name,
// nothing goes through the host: the copies stay in the MultiFabs' own
// (device, on GPU builds) memory.  Used only within src/radiation/fld.

namespace quokka::fld
{

/** Debug builds: abort unless the staged exterior ghost cells equal the
 *  source's. */
void check_staged_robin(amrex::MultiFab const &staged, amrex::MultiFab const &source, amrex::Geometry const &geom);

/** Robin data with one ghost layer for amrex::MLABecLaplacian. */
[[nodiscard]] std::unique_ptr<amrex::MultiFab> stage_robin_coefficient(amrex::MultiFab const &source, amrex::Geometry const &geom);

[[nodiscard]] bool is_robin(amrex::LinOpBCType type) noexcept;

} // namespace quokka::fld

#endif
