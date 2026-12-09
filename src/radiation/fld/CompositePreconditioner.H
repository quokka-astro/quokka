#ifndef COMPOSITE_PRECONDITIONER_H_
#define COMPOSITE_PRECONDITIONER_H_

#include "ABecCoefficients.H"
#include "CompositeGridTopology.H"

#include <AMReX_AlgVector.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <memory>
#include <string>

namespace quokka::fld
{

class CompositeABecOperator;

enum class MLABecPreconditioner { AMG, MLMG };

// Native AMG hierarchy controls and MLMG smoothing sweeps.
struct MLABecAMGOptions {
	amrex::Real strong_threshold = amrex::Real(0.25);
	int max_interp_elements = 4;
	int max_levels = 25;
	int max_coarse_size = 9;
	int pre_sweeps = 1;
	int post_sweeps = 1;
	int chebyshev_order = 4;
	// MLMG's smoothing sweeps (its defaults): before and after the
	// restriction on each level, at the bottom of the cycle, and after a
	// bottom solve.
	int mlmg_pre_smooth = 2;
	int mlmg_post_smooth = 2;
	int mlmg_final_smooth = 8;
	int mlmg_bottom_smooth = 0;
};

struct MLABecAMGDiagnostics {
	int levels = 0;
	double operator_complexity = 0.0;
};

/** `amg` or `mlmg`; aborts on any other name. */
[[nodiscard]] MLABecPreconditioner parse_preconditioner(std::string name);
[[nodiscard]] char const *preconditioner_name(MLABecPreconditioner preconditioner) noexcept;

/**
 * One multigrid cycle approximating the inverse of an assembled
 * CompositeABecOperator, as a fixed linear map on its row vectors (which
 * are volume weighted, like the matrix).  It is built for one assembly of
 * the operator and must not outlive it.
 */
class CompositePreconditioner
{
      public:
	CompositePreconditioner() = default;
	virtual ~CompositePreconditioner() = default;

	CompositePreconditioner(CompositePreconditioner const &) = delete;
	CompositePreconditioner &operator=(CompositePreconditioner const &) = delete;

	virtual void apply(amrex::AlgVector<amrex::Real> &output, amrex::AlgVector<amrex::Real> const &input) = 0;

	virtual void setVerbose(int verbose) = 0;

	/** Take new coefficients in place, keeping the operator's structure
	 *  (cheaper than building anew); false when this preconditioner
	 *  cannot, and must be made again. */
	virtual bool update(ABecCoefficients const & /*coefficients*/) { return false; }

	/** Hierarchy statistics; null unless this is AMReX's native AMG. */
	[[nodiscard]] virtual MLABecAMGDiagnostics const *hierarchyDiagnostics() const noexcept { return nullptr; }
};

struct CompositePreconditionerSpec {
	MLABecPreconditioner kind = MLABecPreconditioner::AMG;
	MLABecAMGOptions options;
	int verbose = 0;
};

/**
 * Build the preconditioner of `op`.
 *
 * Native AMG is built from the operator's assembled matrix.  MLMG is built
 * from the fields: `coefficients` must be the ones the operator is (or
 * would be) assembled from, without a stencil.
 */
[[nodiscard]] std::unique_ptr<CompositePreconditioner> make_composite_preconditioner(CompositePreconditionerSpec const &spec, CompositeABecOperator &op,
										     ABecCoefficients const &coefficients);

} // namespace quokka::fld

#endif
