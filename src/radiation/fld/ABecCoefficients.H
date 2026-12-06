#ifndef ABEC_COEFFICIENTS_H_
#define ABEC_COEFFICIENTS_H_

#include <AMReX_Array.H>
#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

namespace quokka::fld
{

/** Data for `a phi + b dphi/dn = f` Robin boundaries: cell fields with at
 *  least one ghost layer.  Each Robin face reads a, b, and f from the
 *  exterior ghost cell across it (the convention of
 *  amrex::MLABecLaplacian::setLevelBC), so the faces of an edge or corner
 *  cell carry independent values. */
struct RobinBCData {
	amrex::Vector<amrex::MultiFab const *> a;
	amrex::Vector<amrex::MultiFab const *> b;
	amrex::Vector<amrex::MultiFab const *> f;
};

/**
 * Coefficients and physical boundary conditions of the composite operator
 * `ascalar * acoef * phi - bscalar * div(bcoef * grad(phi))`.
 *
 * `acoef` is cell centered and `bcoef` is face centered, one entry per
 * level.  Dirichlet values are read from the exterior ghost cells of
 * `level_bc` (at least one ghost layer); homogeneous Neumann needs no data;
 * Robin and Marshak boundaries use `robin`.  `level_bc` and `robin` may be
 * empty when no face uses them.  The fields are borrowed: they need only
 * stay valid for the call that takes the coefficients.
 */
struct ABecCoefficients {
	amrex::Real ascalar = amrex::Real(1);
	amrex::Real bscalar = amrex::Real(1);
	amrex::Vector<amrex::MultiFab const *> acoef;
	amrex::Vector<amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM>> bcoef;
	amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> lobc{};
	amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> hibc{};
	amrex::Vector<amrex::MultiFab const *> level_bc;
	RobinBCData robin;
	/** Identifies the values of `bcoef`: a caller that passes the same
	 *  fields with the same nonnegative generation promises they have not
	 *  changed, so that their coarse/fine exchange can be reused; -1 never
	 *  matches. */
	long bcoef_generation = -1;
};

} // namespace quokka::fld

#endif
