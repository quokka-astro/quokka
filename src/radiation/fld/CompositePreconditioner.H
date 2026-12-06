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

enum class MLABecPreconditioner { AMG, MLMG, FAC };

/** MLMG and FAC are built from the coefficient fields, not the assembled matrix. */
[[nodiscard]] constexpr auto is_field_based(MLABecPreconditioner p) noexcept -> bool
{
	return p == MLABecPreconditioner::MLMG || p == MLABecPreconditioner::FAC;
}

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
	// FAC (pre/post smoothing: mlmg_pre_smooth, mlmg_post_smooth): red-black sweeps at the bottom of
	// the level-0 V-cycle, and whether to gather the level-0 coarse grids onto one box once their
	// boxes cannot be coarsened further.
	int fac_bottom_sweeps = 4;
	int fac_agglomerate = 1;
	int fac_debug = 0; // print norms of the FAC coefficients and of the first corrections
	// FAC on one node, HIP builds only: device-initiated exchanges through IPC instead of MPI, and
	// red-black sweeps that write their boundary cells into the neighbours' halos (needs fac_ipc).
	int fac_ipc = 0;
	int fac_fuse = 0;
};

struct MLABecAMGDiagnostics {
	int levels = 0;
	double operator_complexity = 0.0;
};

/** `amg`, `mlmg` or `fac`; aborts on any other name. */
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

	/** Whether applyFields is available: the same cycle on the operator's level fields. */
	[[nodiscard]] virtual auto appliesToFields() const noexcept -> bool { return false; }

	/** The cycle of `apply` on cell values (not volume weighted) on the operator's levels, with
	 *  no conversion to row vectors.  Reads the uncovered valid cells of `input`; writes the
	 *  valid cells of `output`, of which only the uncovered ones are defined. */
	virtual void applyFields(amrex::Vector<amrex::MultiFab *> const & /*output*/, amrex::Vector<amrex::MultiFab const *> const & /*input*/)
	{
		amrex::Abort("CompositePreconditioner::applyFields: not available for this preconditioner");
	}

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
