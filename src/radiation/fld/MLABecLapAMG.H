#ifndef MLABEC_LAP_AMG_H_
#define MLABEC_LAP_AMG_H_

#include "ABecCoefficients.H"
#include "CompositeABecOperator.H"
#include "CompositePreconditioner.H"

#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include <memory>
#include <string>

namespace quokka::fld
{

struct SolveInfo {
	int iterations = 0;
	int preconditioner_applications = 0;
	amrex::Real relative_residual = amrex::Real(0);
	amrex::Real absolute_residual = amrex::Real(0);
	double solve_seconds = 0.0;
	double preconditioner_seconds = 0.0;
	// False only when setAbortOnFailure(false) let an unconverged solve
	// return.
	bool converged = true;
};

/**
 * Linear solver for a CompositeABecOperator: GMRES on the assembled matrix
 * (AMReX's native `SpMatrix` and `GMRES_MV` algebra), right preconditioned
 * by a CompositePreconditioner.  GMRES is always the outer solver, so
 * `SolveInfo::iterations` always reports outer GMRES iterations.  The
 * preconditioner is selectable between AMReX's native algebraic multigrid
 * and one fixed MLMG cycle.  Each preconditioner application performs one
 * multigrid cycle.
 *
 * `setup` assembles the operator and builds the preconditioner; any number
 * of `solve` and `precondition` calls then reuse them.  The operator must
 * outlive the solver, and assembling it by any other route invalidates the
 * setup.  Solution fields may have ghosts; right-hand sides must have none.
 *
 * Runtime selection uses `<parmparse_prefix>.preconditioner = amg|mlmg|fac`.  The optional
 * `<parmparse_prefix>.true_residual_factor` sets the allowed multiple of the
 * requested linear tolerance for the checked true residual (default 5).
 */
class MLABecLapAMG
{
      public:
	explicit MLABecLapAMG(CompositeABecOperator &op, MLABecAMGOptions options = {}, std::string parmparse_prefix = "mlabeclap_amg");

	/** With the preconditioner fixed instead of read from ParmParse. */
	MLABecLapAMG(CompositeABecOperator &op, MLABecAMGOptions options, MLABecPreconditioner preconditioner, std::string parmparse_prefix = "mlabeclap_amg");

	~MLABecLapAMG();

	MLABecLapAMG(MLABecLapAMG const &) = delete;
	MLABecLapAMG &operator=(MLABecLapAMG const &) = delete;
	MLABecLapAMG(MLABecLapAMG &&) = delete;
	MLABecLapAMG &operator=(MLABecLapAMG &&) = delete;

	void setVerbose(int value);
	void setMaxIter(int value);
	/** When false, `solve` returns an unconverged solution with
	 *  `SolveInfo::converged = false` instead of aborting (default true). */
	void setAbortOnFailure(bool value);

	/** Assemble the operator from `coefficients` and build its
	 *  preconditioner. */
	void setup(ABecCoefficients const &coefficients);

	/** `setup` for `precondition` alone: with a field-based (MLMG, FAC) preconditioner the
	 *  operator is not assembled, and `solve` needs `setup` first. */
	void setupPreconditioner(ABecCoefficients const &coefficients);

	[[nodiscard]] SolveInfo solve(amrex::Vector<amrex::MultiFab *> const &solution, amrex::Vector<amrex::MultiFab const *> const &rhs,
				      amrex::Real relative_tolerance, amrex::Real absolute_tolerance);

	/**
	 * Apply exactly one cycle of the configured multigrid preconditioner.
	 *
	 * Unlike `solve`, this is a fixed linear map suitable for use inside an
	 * enclosing Krylov method.  Both fields are pointwise; the implementation
	 * handles the volume weighting used by the assembled algebraic matrix.
	 * Only the uncovered valid cells of `rhs` are read, and only those of
	 * `output` are defined on return.
	 */
	void precondition(amrex::Vector<amrex::MultiFab *> const &output, amrex::Vector<amrex::MultiFab const *> const &rhs);

	/** Native AMG hierarchy statistics of the last setup. */
	[[nodiscard]] MLABecAMGDiagnostics const &diagnostics() const noexcept;

	[[nodiscard]] MLABecPreconditioner preconditioner() const noexcept;
	[[nodiscard]] char const *preconditioner_name() const noexcept;
	[[nodiscard]] double setup_seconds() const noexcept;

      private:
	struct Impl;
	std::unique_ptr<Impl> m_impl;
};

} // namespace quokka::fld

#endif
