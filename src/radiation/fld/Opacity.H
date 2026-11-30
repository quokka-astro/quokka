#ifndef FLD_OPACITY_H_
#define FLD_OPACITY_H_

namespace quokka::fld
{

/**
 * An opacity model of BasicRadiationMaterialSolver is a copyable object,
 * callable in device code, with
 *
 *   static constexpr int ncomp;
 *       the number of per-cell parameters (set_opacities), which the
 *       solver keeps with one ghost layer;
 *   Real planck (Array4<Real const> const& params, IntVect const& cell,
 *                Real T, Real& dsigma_dT) const;
 *       the Planck-mean absorption coefficient sigma_P (inverse length, in
 *       the solver's units) of `cell` at temperature T, and its derivative
 *       in T, which the cell-local material solve and the preconditioner
 *       use;
 *   Real flux (Array4<Real const> const& params, IntVect const& cell,
 *              Real T) const;
 *       the flux-mean (Rosseland) coefficient sigma_F, which sets the
 *       diffusion coefficient.
 *
 * T is at least the solver's temperature floor.  The solver evaluates the
 * model at every temperature it tries, so a tabulated opacity is
 * interpolated exactly where it is needed.  Quokka's model is
 * quokka::FLDOpacity (src/radiation/fld_coupling.hpp).
 */

} // namespace quokka::fld

#endif
