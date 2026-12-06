#include "MLABecLapAMG.H"

#include <AMReX.H>
#include <AMReX_AlgVecUtil.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_GMRES_MV.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_SpMV.H>

#include <array>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <utility>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

auto const_pointers(Vector<MultiFab *> const &fields) -> Vector<MultiFab const *> { return {fields.begin(), fields.end()}; }

} // namespace

struct MLABecLapAMG::Impl {
	Impl(CompositeABecOperator &a_op, MLABecAMGOptions a_options, MLABecPreconditioner a_preconditioner, bool query_configuration, std::string prefix)
	    : op(&a_op), parmparse_prefix(std::move(prefix))
	{
		spec.options = a_options;
		spec.kind = a_preconditioner;
		auto &options = spec.options;
		ParmParse const pp(parmparse_prefix);
		pp.query("verbose", spec.verbose);
		pp.query("max_iter", max_iter);
		pp.query("restart_length", restart_length);
		pp.query("true_residual_factor", true_residual_factor);
		pp.query("strong_threshold", options.strong_threshold);
		pp.query("max_interp_elements", options.max_interp_elements);
		pp.query("max_levels", options.max_levels);
		pp.query("max_coarse_size", options.max_coarse_size);
		pp.query("pre_sweeps", options.pre_sweeps);
		pp.query("post_sweeps", options.post_sweeps);
		pp.query("chebyshev_order", options.chebyshev_order);
		pp.query("mlmg_pre_smooth", options.mlmg_pre_smooth);
		pp.query("mlmg_post_smooth", options.mlmg_post_smooth);
		pp.query("mlmg_final_smooth", options.mlmg_final_smooth);
		pp.query("mlmg_bottom_smooth", options.mlmg_bottom_smooth);
		pp.query("fac_bottom_sweeps", options.fac_bottom_sweeps);
		pp.query("fac_agglomerate", options.fac_agglomerate);
		pp.query("fac_debug", options.fac_debug);
		pp.query("fac_ipc", options.fac_ipc);
		pp.query("fac_fuse", options.fac_fuse);
		pp.query("diagnose_preconditioner", diagnose_iterations);
		if (query_configuration) {
			std::string name = quokka::fld::preconditioner_name(spec.kind);
			pp.query("preconditioner", name);
			spec.kind = parse_preconditioner(std::move(name));
		}
		AMREX_ALWAYS_ASSERT(max_iter > 0 && restart_length > 0);
		AMREX_ALWAYS_ASSERT(std::isfinite(true_residual_factor) && true_residual_factor >= Real(1));
	}

	void setup(ABecCoefficients const &coefficients)
	{
		BL_PROFILE("FLD::MLABecLapAMG::assemble"); // NOLINT(misc-const-correctness)
		double const setup_start = amrex::second();
		// Both refer to the matrix that the assembly replaces.
		gmres.reset();
		preconditioner.reset();
		op->assemble(coefficients);
		preconditioner = make_composite_preconditioner(spec, *op, coefficients);
		gmres = std::make_unique<GMRES_MV<Real>>(&op->matrix());
		gmres->setPrecond([this](AlgVector<Real> &lhs, AlgVector<Real> const &rhs) { apply_preconditioner(lhs, rhs); });
		gmres->getGMRES().setRestartLength(restart_length);
		gmres->getGMRES().setMaxIters(max_iter);
		gmres->setVerbose(spec.verbose);
		generation = op->assemblyDiagnostics().generation;
		last_setup_seconds = amrex::second() - setup_start;
	}

	// `setup` for `precondition` only.  MLMG is built from the fields, so
	// the operator is not assembled (`solve` then needs `setup`); the
	// algebraic preconditioners need the full setup.
	void setup_preconditioner(ABecCoefficients const &coefficients)
	{
		if (!is_field_based(spec.kind)) {
			setup(coefficients);
			return;
		}
		BL_PROFILE("FLD::MLABecLapAMG::setup_preconditioner"); // NOLINT(misc-const-correctness)
		if (diagnose_iterations > 0 && !diagnosed) {
			diagnosed = true;
			diagnose_preconditioners(coefficients);
		}
		double const setup_start = amrex::second();
		gmres.reset();
		if (preconditioner && preconditioner->update(coefficients)) {
			generation = op->assemblyDiagnostics().generation;
			last_setup_seconds = amrex::second() - setup_start;
			return;
		}
		preconditioner.reset();
		preconditioner = make_composite_preconditioner(spec, *op, coefficients);
		generation = op->assemblyDiagnostics().generation;
		last_setup_seconds = amrex::second() - setup_start;
	}

	// The preconditioner and GMRES hold the matrix of the setup() assembly.
	// MLMG preconditions from the fields, so with `for_preconditioner` it
	// stays valid when the operator is reassembled (e.g. with an exact
	// Jacobian for matrix-vector products); GMRES does not.
	void require_current_setup(char const *message, bool for_preconditioner = false) const
	{
		bool const current = generation == op->assemblyDiagnostics().generation || (for_preconditioner && is_field_based(spec.kind));
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE((for_preconditioner || gmres != nullptr) && preconditioner != nullptr && current, message);
	}

	void apply_preconditioner(AlgVector<Real> &lhs, AlgVector<Real> const &rhs)
	{
		BL_PROFILE("FLD::MLABecLapAMG::preconditioner_cycle"); // NOLINT(misc-const-correctness)
		double const start = amrex::second();
		++current_preconditioner_applications;
		preconditioner->apply(lhs, rhs);
		current_preconditioner_seconds += amrex::second() - start;
	}

	auto solve(Vector<MultiFab *> const &solution, Vector<MultiFab const *> const &rhs, Real relative_tolerance, Real absolute_tolerance) -> SolveInfo
	{
		BL_PROFILE("FLD::MLABecLapAMG::solve"); // NOLINT(misc-const-correctness)
		require_current_setup("MLABecLapAMG::setup must be called before solve, and again "
				      "after the operator is reassembled");
		op->validateFields(solution, rhs);
		AMREX_ALWAYS_ASSERT(relative_tolerance >= Real(0) && absolute_tolerance >= Real(0));
		for (auto const *field : rhs) {
			AMREX_ALWAYS_ASSERT(field->nGrow() == 0);
		}

		auto const &partition = op->topology().partition();
		AlgVector<Real> algebra_solution(partition);
		AlgVector<Real> algebra_rhs(partition);
		using RowScale = CompositeABecOperator::RowScale;
		op->toAlgebra(algebra_solution, const_pointers(solution), RowScale::None);
		op->toAlgebra(algebra_rhs, rhs, RowScale::Volume, true);
		current_preconditioner_applications = 0;
		current_preconditioner_seconds = 0.0;
		++solve_count;
		auto const abort_once = [](char const *message) {
			if (ParallelDescriptor::IOProcessor()) {
				if (message != nullptr) {
					amrex::Print() << message << '\n';
				}
				ParallelDescriptor::Abort(1, false);
			} else {
				// The I/O rank terminates the communicator after writing the
				// diagnostic; no other rank should return a failed solution.
				ParallelDescriptor::Barrier();
			}
		};
		double const solve_start = amrex::second();
		gmres->solve(algebra_solution, algebra_rhs, relative_tolerance, absolute_tolerance);
		double solve_seconds = amrex::second() - solve_start;
		auto const &solver = gmres->getGMRES();
		if (solver.getStatus() != 0 && abort_on_failure) {
			abort_once("GMRES+multigrid did not converge in "
				   "MLABecLapAMG::solve");
		}

		AlgVector<Real> residual(partition);
		Real const rhs_norm = algebra_rhs.norm2();
		Real const target = amrex::max(absolute_tolerance, relative_tolerance * rhs_norm);
		Real const check_target = true_residual_factor * amrex::max(target, static_cast<Real>(1.e-30));
		auto const true_residual = [&]() {
			SpMV(residual, op->matrix(), algebra_solution);
			LinComb(residual, static_cast<Real>(1), algebra_rhs, static_cast<Real>(-1), residual);
			return residual.norm2();
		};
		Real absolute_residual = true_residual();
		Real const initial_true_residual = absolute_residual;
		int iterations = solver.getNumIters();
		int restarts = 0;
		int constexpr max_true_residual_restarts = 3;
		std::array<Real, max_true_residual_restarts + 1> true_residual_history{};
		true_residual_history[0] = absolute_residual;
		while (absolute_residual > check_target && iterations < max_iter && restarts < max_true_residual_restarts) {
			// A GMRES recurrence can underestimate the residual. Continue
			// from the current solution, with a fresh true residual, instead
			// of accepting the estimated-convergence status.
			gmres->getGMRES().setInitialGuessNonzero(true);
			gmres->getGMRES().setMaxIters(max_iter - iterations);
			double const retry_start = amrex::second();
			gmres->solve(algebra_solution, algebra_rhs, static_cast<Real>(0), amrex::max(target, static_cast<Real>(1.e-30)));
			solve_seconds += amrex::second() - retry_start;
			iterations += solver.getNumIters();
			++restarts;
			absolute_residual = true_residual();
			true_residual_history[restarts] = absolute_residual;
			if (solver.getStatus() != 0 || solver.getNumIters() == 0) {
				break;
			}
		}
		gmres->getGMRES().setInitialGuessNonzero(false);
		gmres->getGMRES().setMaxIters(max_iter);
		if (solver.getStatus() != 0 && abort_on_failure) {
			abort_once("GMRES+multigrid did not converge in "
				   "MLABecLapAMG::solve");
		}
		SolveInfo info;
		info.converged = solver.getStatus() == 0 && absolute_residual <= check_target;
		info.iterations = iterations;
		info.preconditioner_applications = current_preconditioner_applications;
		info.solve_seconds = solve_seconds;
		info.preconditioner_seconds = current_preconditioner_seconds;
		info.absolute_residual = absolute_residual;
		info.relative_residual = absolute_residual / amrex::max(rhs_norm, static_cast<Real>(1.e-30));
		if (restarts > 0 && absolute_residual <= check_target) {
			amrex::Print() << "MLABecLapAMG true-residual restart: solve=" << solve_count << ", restarts=" << restarts
				       << ", iterations=" << iterations << ", initial true residual=" << std::setprecision(17) << initial_true_residual
				       << ", final true residual=" << absolute_residual << ", check target=" << check_target << '\n';
		}
		if (info.absolute_residual > check_target) {
			auto out = amrex::Print();
			out << "MLABecLapAMG residual check: solve=" << solve_count << ", iterations=" << info.iterations << ", restarts=" << restarts
			    << ", GMRES estimated residual=" << std::setprecision(17) << solver.getResidualNorm()
			    << ", GMRES initial residual=" << solver.getInitialResidualNorm() << ", true residual=" << info.absolute_residual
			    << ", rhs norm=" << rhs_norm << ", relative tolerance=" << relative_tolerance << ", absolute tolerance=" << absolute_tolerance
			    << ", target=" << target << ", check target=" << check_target << ", true residual history=[";
			for (int i = 0; i <= restarts; ++i) {
				if (i != 0) {
					out << ", ";
				}
				out << true_residual_history[i];
			}
			out << "]" << '\n';
		}
		if (!info.converged && abort_on_failure) {
			abort_once(nullptr);
		}

		op->toFields(solution, algebra_solution, RowScale::None);
		return info;
	}

	void precondition(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &rhs)
	{
		BL_PROFILE("FLD::MLABecLapAMG::precondition"); // NOLINT(misc-const-correctness)
		require_current_setup("MLABecLapAMG::setup must be called before precondition, and "
				      "again after the operator is reassembled",
				      true);
		op->validateFields(output, rhs);
		for (auto const *field : rhs) {
			AMREX_ALWAYS_ASSERT(field->nGrow() == 0);
		}

		if (preconditioner->appliesToFields()) {
			BL_PROFILE("FLD::MLABecLapAMG::preconditioner_cycle"); // NOLINT(misc-const-correctness)
			double const start = amrex::second();
			++current_preconditioner_applications;
			preconditioner->applyFields(output, rhs);
			current_preconditioner_seconds += amrex::second() - start;
			return;
		}
		auto const &partition = op->topology().partition();
		AlgVector<Real> algebra_rhs(partition);
		AlgVector<Real> algebra_output(partition);
		using RowScale = CompositeABecOperator::RowScale;
		op->toAlgebra(algebra_rhs, rhs, RowScale::Volume);
		apply_preconditioner(algebra_output, algebra_rhs);
		op->toFields(output, algebra_output, RowScale::None);
	}

	CompositeABecOperator *op; // the operator outlives this solver
	CompositePreconditionerSpec spec;
	std::string parmparse_prefix;
	int max_iter = 500;
	int diagnose_iterations = 0; // > 0: compare the MLMG and FAC preconditioners once, on the first setup
	bool diagnosed = false;

	// Diagnostic (diagnose_preconditioner = n): on the assembled operator of these coefficients and a
	// random right-hand side, n steps of the stationary iteration x += P (b - A x) and one GMRES solve
	// to 1e-8, for the MLMG and the FAC preconditioner; the residual is also reported per level (max
	// norm of the pointwise residual, covered cells holding averages of the finer level).
	void diagnose_preconditioners(ABecCoefficients const &coefficients)
	{
		auto const &topo = op->topology();
		int const L = topo.numLevels();
		CompositeABecOperator ref(topo.geometry(), topo.grids(), topo.dmap());
		ref.assemble(coefficients);
		auto const &partition = topo.partition();
		using RowScale = CompositeABecOperator::RowScale;
		Vector<MultiFab> f(L);
		for (int l = 0; l < L; ++l) {
			f[l].define(topo.grids()[l], topo.dmap()[l], 1, 0);
			FillRandom(f[l], 0, 1);
			f[l].plus(Real(-0.5), 0, 1, 0);
		}
		AlgVector<Real> b(partition);
		ref.toAlgebra(b, GetVecOfConstPtrs(f), RowScale::Volume);
		Real const b0 = b.norm2();
		for (MLABecPreconditioner const kind : {MLABecPreconditioner::MLMG, MLABecPreconditioner::FAC}) {
			CompositePreconditionerSpec s = spec;
			s.kind = kind;
			auto P = make_composite_preconditioner(s, ref, coefficients);
			char const *name = kind == MLABecPreconditioner::MLMG ? "mlmg" : "fac";
			AlgVector<Real> x(partition);
			AlgVector<Real> r(partition);
			AlgVector<Real> z(partition);
			x.setVal(0);
			LinComb(r, Real(1), b, Real(0), b);
			Real prev = b0;
			for (int it = 1; it <= diagnose_iterations; ++it) {
				P->apply(z, r);
				LinComb(x, Real(1), x, Real(1), z);
				SpMV(r, ref.matrix(), x);
				LinComb(r, Real(1), b, Real(-1), r);
				Real const rn = r.norm2();
				ref.toFields(GetVecOfPtrs(f), r, RowScale::InverseVolume);
				amrex::Print() << "precond diag " << name << " it " << it << " |r|/|b| " << rn / b0 << " factor " << rn / prev << " levels";
				for (int l = 0; l < L; ++l) {
					amrex::Print() << " " << f[l].norminf(0);
				}
				amrex::Print() << "\n";
				prev = rn;
			}
			GMRES_MV<Real> g(&ref.matrix());
			g.setPrecond([&](AlgVector<Real> &lhs, AlgVector<Real> const &rhs) { P->apply(lhs, rhs); });
			g.getGMRES().setRestartLength(200);
			g.getGMRES().setMaxIters(400);
			x.setVal(0);
			g.solve(x, b, Real(1.e-8), Real(0));
			amrex::Print() << "precond diag " << name << " GMRES iterations to 1e-8: " << g.getGMRES().getNumIters() << "\n";
		}
	}
	int restart_length = 50;
	Real true_residual_factor = static_cast<Real>(5);
	bool abort_on_failure = true;
	double last_setup_seconds = 0.0;
	int current_preconditioner_applications = 0;
	int solve_count = 0;
	double current_preconditioner_seconds = 0.0;
	// The operator's assembly generation at the last setup().
	int generation = -1;

	std::unique_ptr<CompositePreconditioner> preconditioner;
	std::unique_ptr<GMRES_MV<Real>> gmres;
};

MLABecLapAMG::MLABecLapAMG(CompositeABecOperator &op, MLABecAMGOptions options, std::string parmparse_prefix)
    : m_impl(std::make_unique<Impl>(op, options, MLABecPreconditioner::AMG, true, std::move(parmparse_prefix)))
{
}

MLABecLapAMG::MLABecLapAMG(CompositeABecOperator &op, MLABecAMGOptions options, MLABecPreconditioner preconditioner, std::string parmparse_prefix)
    : m_impl(std::make_unique<Impl>(op, options, preconditioner, false, std::move(parmparse_prefix)))
{
}

MLABecLapAMG::~MLABecLapAMG() = default;

void MLABecLapAMG::setVerbose(int value)
{
	m_impl->spec.verbose = value;
	if (m_impl->gmres) {
		m_impl->gmres->setVerbose(value);
	}
	if (m_impl->preconditioner) {
		m_impl->preconditioner->setVerbose(value);
	}
}

void MLABecLapAMG::setMaxIter(int value)
{
	AMREX_ALWAYS_ASSERT(value > 0);
	m_impl->max_iter = value;
	if (m_impl->gmres) {
		m_impl->gmres->getGMRES().setMaxIters(value);
	}
}

void MLABecLapAMG::setAbortOnFailure(bool value) { m_impl->abort_on_failure = value; }

void MLABecLapAMG::setup(ABecCoefficients const &coefficients) { m_impl->setup(coefficients); }

void MLABecLapAMG::setupPreconditioner(ABecCoefficients const &coefficients) { m_impl->setup_preconditioner(coefficients); }

auto MLABecLapAMG::solve(Vector<MultiFab *> const &solution, Vector<MultiFab const *> const &rhs, Real relative_tolerance, Real absolute_tolerance) -> SolveInfo
{
	return m_impl->solve(solution, rhs, relative_tolerance, absolute_tolerance);
}

void MLABecLapAMG::precondition(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &rhs) { m_impl->precondition(output, rhs); }

auto MLABecLapAMG::diagnostics() const noexcept -> MLABecAMGDiagnostics const &
{
	MLABecAMGDiagnostics const *result = m_impl->preconditioner ? m_impl->preconditioner->hierarchyDiagnostics() : nullptr;
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(result != nullptr, "Native AMG hierarchy diagnostics require preconditioner=amg");
	return *result; // NOLINT(clang-analyzer-core.uninitialized.UndefReturn): the assertion above aborts on null
}

auto MLABecLapAMG::preconditioner() const noexcept -> MLABecPreconditioner { return m_impl->spec.kind; }

auto MLABecLapAMG::preconditioner_name() const noexcept -> char const * { return quokka::fld::preconditioner_name(m_impl->spec.kind); }

auto MLABecLapAMG::setup_seconds() const noexcept -> double { return m_impl->last_setup_seconds; }

} // namespace quokka::fld
