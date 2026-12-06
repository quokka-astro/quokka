#include "CompositePreconditioner.H"
#include "CompositeABecOperator.H"
#include "CompositeGridTopology.H"
#include "FACPreconditioner.H"
#include "HostStaging.H"

#include <AMReX.H>
#include <AMReX_AlgMG.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cctype>
#include <limits>
#include <type_traits>
#include <utility>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

// AMReX features of the fork the solver was developed with (see README.md)
// that upstream AMReX may not have yet.  Each is used when it exists.

// One V-cycle of MLMG as a linear map.  MLMG::applyCycles skips the residual
// norms (host syncs and an MPI reduction) of solve().  Without it, solve()
// with setFixedIter(1) (set when the MLMG is built) and zero tolerances runs
// the same single V-cycle on the same initial residual, so the solution is
// the same.  It also computes the norms: it aborts if they are not finite,
// and skips the V-cycle for a zero right-hand side (which it maps to zero).
template <class MLMGType, class MFs, class ConstMFs> void apply_one_vcycle(MLMGType &mlmg, MFs const &solution, ConstMFs const &rhs)
{
	if constexpr (requires(MLMGType & m, MFs const &s, ConstMFs const &r) { m.applyCycles(s, r, 1); }) {
		mlmg.applyCycles(solution, rhs, 1);
	} else {
		mlmg.solve(solution, rhs, static_cast<Real>(0), static_cast<Real>(0));
	}
}

} // namespace

auto parse_preconditioner(std::string name) -> MLABecPreconditioner
{
	std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
	if (name == "amg") {
		return MLABecPreconditioner::AMG;
	}
	if (name == "mlmg") {
		return MLABecPreconditioner::MLMG;
	}
	if (name == "fac") {
		return MLABecPreconditioner::FAC;
	}
	amrex::Abort("Unknown MLABecLapAMG preconditioner '" + name + "'; expected amg, mlmg or fac");
	return MLABecPreconditioner::AMG;
}

auto preconditioner_name(MLABecPreconditioner preconditioner) noexcept -> char const *
{
	switch (preconditioner) {
		case MLABecPreconditioner::AMG:
			return "amg";
		case MLABecPreconditioner::MLMG:
			return "mlmg";
		case MLABecPreconditioner::FAC:
			return "fac";
	}
	return "unknown";
}

namespace
{

// AMReX's native algebraic multigrid on the assembled matrix.
class NativeAMGPreconditioner final : public CompositePreconditioner
{
      public:
	NativeAMGPreconditioner(SpMatrix<Real> &matrix, MLABecAMGOptions const &options, int verbose) : amg(matrix)
	{
		amg.setStrongThreshold(options.strong_threshold);
		amg.setPMaxElmts(options.max_interp_elements);
		amg.setMaxLevels(options.max_levels);
		amg.setMaxCoarseSize(options.max_coarse_size);
		amg.setPreSmooth(options.pre_sweeps);
		amg.setPostSmooth(options.post_sweeps);
		amg.setChebyshevDegree(options.chebyshev_order);
		amg.setVerbose(verbose);
		amg.setup();
		diagnostics.levels = amg.numLevels();
		Long fine_nnz = 0;
		Long hierarchy_nnz = 0;
		for (int level = 0; level < amg.numLevels(); ++level) {
			Long level_nnz = amg.getMatrix(level).numLocalNonZeros();
			ParallelDescriptor::ReduceLongSum(level_nnz);
			if (level == 0) {
				fine_nnz = level_nnz;
			}
			hierarchy_nnz += level_nnz;
		}
		diagnostics.operator_complexity = fine_nnz > 0 ? static_cast<double>(hierarchy_nnz) / static_cast<double>(fine_nnz) : 0.0;
	}

	void apply(AlgVector<Real> &output, AlgVector<Real> const &input) override { amg.precond(output, input); }

	void setVerbose(int verbose) override { amg.setVerbose(verbose); }

	[[nodiscard]] auto hierarchyDiagnostics() const noexcept -> MLABecAMGDiagnostics const * override { return &diagnostics; }

      private:
	AlgMG<Real> amg;
	MLABecAMGDiagnostics diagnostics;
};

// One fixed cycle of AMReX's geometric multigrid on the same coefficients.
// It discretizes coarse/fine interfaces its own way, so it approximates the
// assembled matrix there.
class MLMGPreconditioner final : public CompositePreconditioner
{
      public:
	MLMGPreconditioner(CompositeABecOperator const &a_op, ABecCoefficients const &coefficients, MLABecAMGOptions const &options, int verbose)
	    : op(a_op), topology(a_op.topology())
	{
		define_fields();
		mlmg_operator = std::make_unique<MLABecLaplacian>(topology.geometry(), topology.grids(), topology.dmap());
		mlmg_operator->setDomainBC(coefficients.lobc, coefficients.hibc);
		mlmg_operator->setScalars(coefficients.ascalar, coefficients.bscalar);
		set_coefficients(coefficients);
		Gpu::streamSynchronize();
		mlmg = std::make_unique<MLMG>(*mlmg_operator);
		mlmg->setVerbose(verbose);
		mlmg->setFixedIter(1);
		mlmg->setBottomSolver(BottomSolver::smoother);
		mlmg->setPreSmooth(options.mlmg_pre_smooth);
		mlmg->setPostSmooth(options.mlmg_post_smooth);
		mlmg->setFinalSmooth(options.mlmg_final_smooth);
		mlmg->setBottomSmooth(options.mlmg_bottom_smooth);
	}

	// The coefficients and the homogeneous Robin data of the operator.
	void set_coefficients(ABecCoefficients const &coefficients)
	{
		auto const &acoef = coefficients.acoef;
		auto const &bcoef = coefficients.bcoef;
		Vector<std::unique_ptr<MultiFab>> staged_robin_a;
		Vector<std::unique_ptr<MultiFab>> staged_robin_b;
		Vector<std::unique_ptr<MultiFab>> homogeneous_robin_f;
		if (!coefficients.robin.a.empty()) {
			staged_robin_a.resize(topology.numLevels());
			staged_robin_b.resize(topology.numLevels());
			homogeneous_robin_f.resize(topology.numLevels());
			for (int level = 0; level < topology.numLevels(); ++level) {
				staged_robin_a[level] = stage_robin_coefficient(*coefficients.robin.a[level], topology.geometry()[level]);
				staged_robin_b[level] = stage_robin_coefficient(*coefficients.robin.b[level], topology.geometry()[level]);
				homogeneous_robin_f[level] = std::make_unique<MultiFab>(topology.grids()[level], topology.dmap()[level], 1, 1);
				homogeneous_robin_f[level]->setVal(static_cast<Real>(0));
			}
		}
		for (int level = 0; level < topology.numLevels(); ++level) {
			mlmg_operator->setACoeffs(level, *acoef[level]);
			mlmg_operator->setBCoeffs(level, bcoef[level]);
			MultiFab const *robin_a = coefficients.robin.a.empty() ? nullptr : staged_robin_a[level].get();
			MultiFab const *robin_b = coefficients.robin.b.empty() ? nullptr : staged_robin_b[level].get();
			MultiFab const *robin_f = homogeneous_robin_f.empty() ? nullptr : homogeneous_robin_f[level].get();
			mlmg_operator->setLevelBC(level, nullptr, robin_a, robin_b, robin_f);
		}
		// The staged Robin data are copied by setLevelBC, but read on the
		// device: wait before they go out of scope.
		Gpu::streamSynchronize();
	}

	// Reuse the operator, its boundary data and MLMG with new coefficients.
	auto update(ABecCoefficients const &coefficients) -> bool override
	{
		BL_PROFILE("FLD::MLMGPreconditioner::update"); // NOLINT(misc-const-correctness)
		mlmg_operator->setScalars(coefficients.ascalar, coefficients.bscalar);
		set_coefficients(coefficients);
		return true;
	}

	// On the device: the rows scatter to the composite cells (pointwise,
	// divided by the cell volume) and the solution gathers back.
	void apply(AlgVector<Real> &lhs, AlgVector<Real> const &rhs) override
	{
		int const nlevels = topology.numLevels();
		Vector<MultiFab *> solution(nlevels);
		Vector<MultiFab *> field_rhs(nlevels);
		for (int level = 0; level < nlevels; ++level) {
			mlmg_solution[level]->setVal(static_cast<Real>(0));
			solution[level] = mlmg_solution[level].get();
			field_rhs[level] = mlmg_rhs[level].get();
		}
		op.toFields(field_rhs, rhs, CompositeABecOperator::RowScale::InverseVolume);
		apply_one_vcycle(*mlmg, solution, GetVecOfConstPtrs(field_rhs));
		op.toAlgebra(lhs, GetVecOfConstPtrs(solution), CompositeABecOperator::RowScale::None);
	}

	void setVerbose(int verbose) override { mlmg->setVerbose(verbose); }

      private:
	void define_fields()
	{
		int const nlevels = topology.numLevels();
		auto const &grids = topology.grids();
		auto const &dmap = topology.dmap();
		mlmg_solution.resize(nlevels);
		mlmg_rhs.resize(nlevels);
		for (int level = 0; level < nlevels; ++level) {
			mlmg_solution[level] = std::make_unique<MultiFab>(grids[level], dmap[level], 1, 1);
			mlmg_rhs[level] = std::make_unique<MultiFab>(grids[level], dmap[level], 1, 0);
		}
	}

	CompositeABecOperator const &op;
	CompositeGridTopology const &topology;
	std::unique_ptr<MLABecLaplacian> mlmg_operator;
	std::unique_ptr<MLMG> mlmg;
	Vector<std::unique_ptr<MultiFab>> mlmg_solution;
	Vector<std::unique_ptr<MultiFab>> mlmg_rhs;
};

} // namespace

auto make_composite_preconditioner(CompositePreconditionerSpec const &spec, CompositeABecOperator &op, ABecCoefficients const &coefficients)
    -> std::unique_ptr<CompositePreconditioner>
{
	if (spec.kind == MLABecPreconditioner::FAC) {
		return make_fac_preconditioner(op, coefficients, spec.options, spec.verbose);
	}
	if (spec.kind == MLABecPreconditioner::MLMG) {
		return std::make_unique<MLMGPreconditioner>(op, coefficients, spec.options, spec.verbose);
	}
	return std::make_unique<NativeAMGPreconditioner>(op.matrix(), spec.options, spec.verbose);
}

} // namespace quokka::fld
