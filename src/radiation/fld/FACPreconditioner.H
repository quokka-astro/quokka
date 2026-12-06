#ifndef FAC_PRECONDITIONER_H_
#define FAC_PRECONDITIONER_H_

#include "ABecCoefficients.H"
#include "CompositePreconditioner.H"

#include <memory>

namespace quokka::fld
{

class CompositeABecOperator;

/**
 * One FAC (fast adaptive composite) V-cycle of geometric multigrid on the
 * composite AMR hierarchy, as the preconditioner of the composite operator
 * `ascalar acoef phi - bscalar div(bcoef grad phi)`:
 *
 *  - down, from the finest level to level 1: red-black Gauss-Seidel on each
 *    level with a zero coarse correction at the coarse/fine ghost cells; one
 *    kernel restricts the level residual onto the covered coarse cells and
 *    subtracts the fine correction's coarse/fine fluxes from the uncovered
 *    ones, and one ParallelAdd sends it to the coarse level;
 *  - level 0: one geometric V-cycle (coefficient averaging, piecewise-constant
 *    prolongation), gathered onto one box once its boxes cannot be coarsened
 *    further, with a few smoothing sweeps at the bottom;
 *  - up: add the linearly interpolated coarse correction and smooth again,
 *    with the coarse/fine ghost cells interpolated from the coarse level.
 *
 * Unlike MLMG's composite solve, which runs a V-cycle on every AMR level, the
 * AMR levels are only smoothed; the multigrid coarsening happens on level 0.
 * Like the MLMG preconditioner it is built from the coefficient fields and
 * updated in place.  The levels must have refinement ratio 2.
 */
[[nodiscard]] auto make_fac_preconditioner(CompositeABecOperator const &op, ABecCoefficients const &coefficients, MLABecAMGOptions const &options, int verbose)
    -> std::unique_ptr<CompositePreconditioner>;

} // namespace quokka::fld

#endif
