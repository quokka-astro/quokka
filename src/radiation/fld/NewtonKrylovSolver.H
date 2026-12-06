#ifndef NEWTON_KRYLOV_SOLVER_H_
#define NEWTON_KRYLOV_SOLVER_H_

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_GMRES.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

namespace quokka::fld
{

struct NewtonKrylovOptions {
	amrex::Real nonlinear_tolerance = amrex::Real(1.e-7);
	// The residual norm is compared with nonlinear_tolerance after
	// multiplication by this (e.g. the time step, for a residual that is a
	// rate); the change is compared as it is.
	amrex::Real residual_scale = amrex::Real(1);
	amrex::Real linear_tolerance = amrex::Real(1.e-4);
	// When false, a failed line search, a failed prepare(), or a non-finite
	// initial residual returns a result with converged = false (the state is left at the
	// last accepted iterate) instead of aborting.  An unconverged linear
	// solve is not a failure by itself.
	bool abort_on_failure = true;
	amrex::Real armijo_coefficient = amrex::Real(1.e-4);
	int maximum_nonlinear_iterations = 20;
	// Stop (unconverged) when the residual norm has not fallen below
	// stagnation_factor times its value stagnation_window iterations
	// earlier: a stalled solve then fails early, and its caller can retry
	// with a shorter step, instead of running to the iteration limit.  0
	// disables the test, as does abort_on_failure.
	int stagnation_window = 0;
	amrex::Real stagnation_factor = amrex::Real(0.5);
	// Nonlinear preconditioning: before a Newton iteration whose
	// predecessor left the residual norm above this fraction of its previous
	// value, apply the problem's nonlinear_precondition(state) (if it has
	// one) and keep its result, even if the residual norm rises: at a
	// stalled Newton iteration the sweep moves the state off the stationary
	// point of ||R|| that the iteration is stuck at.  0 disables.
	amrex::Real nonlinear_preconditioning_ratio = amrex::Real(0);
	int maximum_linear_iterations = 100;
	int krylov_restart_length = 30;
	int maximum_line_search_iterations = 14;
	int linear_verbosity = 0;
	// Diagnostic: after each linear solve, print how well the Jacobian
	// product predicts the residual along the correction (expensive).
	bool jacobian_check = false;
	std::string problem_name = "nonlinear system";
};

struct NewtonKrylovResult {
	bool converged = false;
	int nonlinear_iterations = 0;
	int total_linear_iterations = 0;
	int maximum_linear_iterations = 0;
	amrex::Real final_change = std::numeric_limits<amrex::Real>::max();
	amrex::Real final_residual_norm = std::numeric_limits<amrex::Real>::max();
};

/**
 * Newton--Krylov solver with an Armijo backtracking line search.
 *
 * Problem supplies its state type, residual evaluation, the Jacobian product
 * (`jacobian_action`, of the Jacobian set up by `prepare`), preconditioner,
 * vector algebra, admissibility test, candidate construction, and change
 * metric.  `norm2Data` computes scale-independent global squared-norm components;
 * `norm2FromData` applies the current weights without communication. These
 * components remain valid across prepare() for an unchanged vector.
 * prepare() returns false if the Jacobian at the state cannot be set up;
 * the solve then fails.  prepare(state) always follows residual(state) for
 * the same state (the initial residual or the accepted line-search
 * candidate), so a problem may reuse work from that evaluation.  Likewise,
 * on a converged return the last residual() was at the returned state.
 */
template <typename Problem> class NewtonKrylovSolver
{
      public:
	using State = typename Problem::State;
	using RT = typename Problem::RT;

	explicit NewtonKrylovSolver(Problem &problem, NewtonKrylovOptions options = {}) : m_problem(problem), m_options(std::move(options))
	{
		AMREX_ALWAYS_ASSERT(m_options.nonlinear_tolerance > RT(0));
		AMREX_ALWAYS_ASSERT(m_options.linear_tolerance > RT(0));
		AMREX_ALWAYS_ASSERT(m_options.armijo_coefficient > RT(0));
		AMREX_ALWAYS_ASSERT(m_options.maximum_nonlinear_iterations > 0);
		AMREX_ALWAYS_ASSERT(m_options.maximum_linear_iterations > 0);
		AMREX_ALWAYS_ASSERT(m_options.krylov_restart_length > 0);
		AMREX_ALWAYS_ASSERT(m_options.maximum_line_search_iterations > 0);
	}

	[[nodiscard]] NewtonKrylovResult solve(State &state)
	{
		BL_PROFILE("FLD::NewtonKrylov::solve");
		NewtonKrylovResult result;
		State residual = m_problem.makeVecRHS();
		State candidate_residual = m_problem.makeVecRHS();
		m_problem.residual(state, residual);
		auto residual_norm_data = m_problem.norm2Data(residual);
		result.final_residual_norm = m_problem.norm2FromData(residual_norm_data);
		if (!std::isfinite(result.final_residual_norm)) {
			std::string const initial_failure = m_options.problem_name + " initial residual is not finite";
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_options.abort_on_failure, initial_failure.c_str());
			return result;
		}
		if (result.final_residual_norm * m_options.residual_scale <= m_options.nonlinear_tolerance) {
			result.final_change = RT(0);
			result.converged = true;
			return result;
		}

		RT const linear_tolerance = m_options.linear_tolerance;
		std::vector<RT> residual_history;
		for (int iteration = 0; iteration < m_options.maximum_nonlinear_iterations; ++iteration) {
			if constexpr (requires { m_problem.nonlinear_precondition(state); }) {
				RT const ratio = m_options.nonlinear_preconditioning_ratio;
				if (ratio > RT(0) && iteration > 0 && result.final_residual_norm > ratio * residual_history[iteration - 1]) {
					nonlinear_precondition(state, residual, candidate_residual, residual_norm_data, result);
				}
			}
			if (m_options.linear_verbosity > 0) {
				amrex::Print() << m_options.problem_name << " Newton " << iteration
					       << ": residual=" << result.final_residual_norm * m_options.residual_scale << ", change=" << result.final_change
					       << ", GMRES rtol=" << linear_tolerance << '\n';
			}
			residual_history.push_back(result.final_residual_norm);
			int const window = m_options.stagnation_window;
			if (window > 0 && !m_options.abort_on_failure && iteration >= window &&
			    result.final_residual_norm > m_options.stagnation_factor * residual_history[iteration - window]) {
				if (m_options.linear_verbosity > 0) {
					amrex::Print() << m_options.problem_name << " Newton stagnated: the residual fell by less than a factor "
						       << RT(1) / m_options.stagnation_factor << " in " << window << " iterations\n";
				}
				return result;
			}
			bool prepared;
			{
				BL_PROFILE("FLD::NewtonKrylov::prepare");
				prepared = m_problem.prepare(state);
			}
			if (!prepared) {
				std::string const prepare_failure = m_options.problem_name + " Jacobian setup failed";
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_options.abort_on_failure, prepare_failure.c_str());
				return result;
			}
			LinearizedOperator linearized(m_problem);
			amrex::GMRES<State, LinearizedOperator> gmres;
			gmres.define(linearized);
			gmres.setRestartLength(m_options.krylov_restart_length);
			gmres.setMaxIters(m_options.maximum_linear_iterations);
			gmres.setVerbose(m_options.linear_verbosity);

			State correction = linearized.makeVecLHS();
			linearized.setToZero(correction);
			State linear_rhs = linearized.makeVecRHS();
			linearized.linComb(linear_rhs, RT(-1), residual, RT(0), residual);
			{
				BL_PROFILE("FLD::NewtonKrylov::linear_solve");
				gmres.solve(correction, linear_rhs, linear_tolerance, RT(0));
			}
			result.total_linear_iterations += gmres.getNumIters();
			result.maximum_linear_iterations = amrex::max(result.maximum_linear_iterations, gmres.getNumIters());
			// An unconverged GMRES correction still goes to the line search,
			// which rejects it if it is not a descent direction.
			bool const linear_converged = gmres.getStatus() == 0;

			// The residual is unchanged, but prepare may change the norm's
			// scaling weights. Reweight its cached global sums locally.
			RT const residual_norm = m_problem.norm2FromData(residual_norm_data);
			bool accepted = false;
			State candidate = m_problem.clone(state);
			if (m_options.jacobian_check) {
				check_jacobian(linearized, state, residual, correction, candidate, candidate_residual);
			}
			RT accepted_step = RT(0);
			bool report_full_step = false;
			int rejected_inadmissible = 0;
			auto const try_line_search = [&]() {
				BL_PROFILE("FLD::NewtonKrylov::line_search");
				RT step_length = RT(1);
				for (int line_search = 0; line_search < m_options.maximum_line_search_iterations; ++line_search) {
					m_problem.fill_candidate(candidate, state, correction, step_length);
					if (line_search == 0 && m_options.linear_verbosity > 0) {
						// Which cells reject the full step, if any.
						if constexpr (requires { m_problem.report_rejected_step(candidate); }) {
							report_full_step = true;
						}
					}
					if (m_problem.admissible(candidate)) {
						m_problem.residual(candidate, candidate_residual);
						auto const candidate_norm_data = m_problem.norm2Data(candidate_residual);
						RT const candidate_norm = m_problem.norm2FromData(candidate_norm_data);
						bool const sufficient = candidate_norm <= (RT(1) - m_options.armijo_coefficient * step_length) * residual_norm;
						if (line_search == 0 && report_full_step && !sufficient) {
							if constexpr (requires { m_problem.report_rejected_step(candidate); }) {
								m_problem.report_rejected_step(candidate);
							}
						}
						if (sufficient) {
							result.final_residual_norm = candidate_norm;
							residual_norm_data = candidate_norm_data;
							accepted_step = step_length;
							return true;
						}
					} else {
						++rejected_inadmissible;
					}
					step_length *= RT(0.5);
				}
				return false;
			};
			accepted = try_line_search();
			bool const quasi_newton = !accepted;
			if (!accepted) {
				// A noisy Jacobian product or an inexact Krylov solve can
				// produce a non-descent Newton direction.  The frozen-
				// Jacobian preconditioner supplies a robust quasi-Newton
				// fallback while retaining the same globalization test.
				m_problem.precondition(correction, linear_rhs);
				accepted = try_line_search();
			}
			// The residual already meets the tolerance, but the change has not
			// settled: the residual is at its round-off floor, where a Newton
			// direction is noise.  Accept the current iterate.
			if (!accepted && iteration > 0 && result.final_residual_norm * m_options.residual_scale <= m_options.nonlinear_tolerance) {
				result.converged = true;
				break;
			}
			if (!accepted && !m_options.abort_on_failure) {
				return result;
			}
			if (m_options.linear_verbosity > 0) {
				amrex::Print() << m_options.problem_name << " Newton " << iteration << ": GMRES iterations=" << gmres.getNumIters()
					       << (linear_converged ? "" : " (not converged)") << ", step=" << accepted_step
					       << ", inadmissible trials=" << rejected_inadmissible << (quasi_newton ? ", quasi-Newton direction" : "") << '\n';
			}
			std::string const line_search_failure = m_options.problem_name + (linear_converged ? " Newton line search failed"
													   : " Newton linear solve did not converge, and the "
													     "line search failed");
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(accepted, line_search_failure.c_str());

			result.final_change = m_problem.relative_change(candidate, state);
			m_problem.assign(state, candidate);
			m_problem.assign(residual, candidate_residual);
			++result.nonlinear_iterations;
			if (result.final_change <= m_options.nonlinear_tolerance &&
			    result.final_residual_norm * m_options.residual_scale <= m_options.nonlinear_tolerance) {
				result.converged = true;
				break;
			}
		}
		return result;
	}

      private:
	class LinearizedOperator;

	// Apply the problem's nonlinear preconditioner to `state` and keep the
	// result, with its residual, unless the preconditioner fails or the residual
	// is not finite; then restore the state (whose residual vector is unchanged).
	template <class NormData>
	void nonlinear_precondition(State &state, State &residual, State &candidate_residual, NormData &residual_norm_data, NewtonKrylovResult &result)
	{
		BL_PROFILE("FLD::NewtonKrylov::nonlinear_precondition");
		State saved = m_problem.clone(state);
		bool kept = false;
		RT candidate_norm = std::numeric_limits<RT>::quiet_NaN();
		if (m_problem.nonlinear_precondition(state)) {
			m_problem.residual(state, candidate_residual);
			auto const candidate_norm_data = m_problem.norm2Data(candidate_residual);
			candidate_norm = m_problem.norm2FromData(candidate_norm_data);
			if (std::isfinite(candidate_norm)) {
				kept = true;
				m_problem.assign(residual, candidate_residual);
				residual_norm_data = candidate_norm_data;
			}
		}
		if (m_options.linear_verbosity > 0) {
			amrex::Print() << m_options.problem_name << " nonlinear preconditioning: residual "
				       << result.final_residual_norm * m_options.residual_scale << " -> " << candidate_norm * m_options.residual_scale
				       << (kept ? ", kept" : ", discarded") << '\n';
		}
		if (kept) {
			result.final_residual_norm = candidate_norm;
		} else {
			m_problem.assign(state, saved);
		}
	}

	// ||J c + R||/||R|| for the Newton correction c, and along it, for
	// steps s, ||R(x + s c)||/||R|| and the relative error of the linear
	// model, ||R(x + s c) - R(x) - s J c|| / ||s J c||.
	void check_jacobian(LinearizedOperator &linearized, State const &state, State const &residual, State const &correction, State &candidate,
			    State &candidate_residual)
	{
		State jc = linearized.makeVecRHS();
		linearized.apply(jc, correction);
		State difference = linearized.makeVecRHS();
		State error = linearized.makeVecRHS();
		RT const residual_norm = m_problem.norm2(residual);
		linearized.linComb(difference, RT(1), jc, RT(1), residual);
		amrex::Print() << m_options.problem_name << " Jacobian check: ||Jc + R||/||R|| = " << m_problem.norm2(difference) / residual_norm
			       << ", ||c|| = " << m_problem.norm2(correction) << '\n';
		RT const jc_norm = m_problem.norm2(jc);
		for (RT step = RT(1); step >= RT(0.99e-6); step *= RT(0.1)) {
			m_problem.fill_candidate(candidate, state, correction, step);
			if (!m_problem.admissible(candidate)) {
				amrex::Print() << "    s=" << step << ": inadmissible\n";
				continue;
			}
			m_problem.residual(candidate, candidate_residual);
			linearized.linComb(difference, RT(1), candidate_residual, RT(-1), residual);
			linearized.linComb(error, RT(1), difference, -step, jc);
			amrex::Print() << "    s=" << step << ": ||R(x+sc)||/||R|| = " << m_problem.norm2(candidate_residual) / residual_norm
				       << ", model error = " << m_problem.norm2(error) / (step * jc_norm) << '\n';
		}
		// Where the model fails: at steps where curvature can dominate, and
		// at the smallest step, where the linear model should be exact.
		if constexpr (requires { m_problem.report_model_error(state, error, difference, jc, correction, RT(1)); }) {
			for (RT const step : {RT(0.1), RT(0.01), RT(1.e-6)}) {
				m_problem.fill_candidate(candidate, state, correction, step);
				if (m_problem.admissible(candidate)) {
					m_problem.residual(candidate, candidate_residual);
					linearized.linComb(difference, RT(1), candidate_residual, RT(-1), residual);
					State sjc = linearized.makeVecRHS();
					linearized.linComb(sjc, step, jc, RT(0), jc);
					linearized.linComb(error, RT(1), difference, RT(-1), sjc);
					m_problem.report_model_error(state, error, difference, sjc, correction, step);
				}
			}
		}
	}

	class LinearizedOperator
	{
	      public:
		using RT = typename Problem::RT;

		explicit LinearizedOperator(Problem &problem) : m_problem(problem) {}

		State makeVecRHS() const { return m_problem.makeVecRHS(); }
		State makeVecLHS() const { return m_problem.makeVecLHS(); }

		void apply(State &output, State const &direction)
		{
			BL_PROFILE("FLD::NewtonKrylov::Jacobian_action");
			m_problem.jacobian_action(output, direction);
		}

		void precond(State &output, State const &rhs) { m_problem.precondition(output, rhs); }

		void assign(State &lhs, State const &rhs) const { m_problem.assign(lhs, rhs); }

		RT dotProduct(State const &lhs, State const &rhs) const { return m_problem.dotProduct(lhs, rhs); }

		void dotProducts(State const &lhs, amrex::Vector<State const *> const &basis, amrex::Vector<RT> &result) const requires
		    requires(Problem &problem, State const &vector, amrex::Vector<State const *> const &vectors, amrex::Vector<RT> &dots)
		{
			problem.dotProducts(vector, vectors, dots);
		}
		{
			m_problem.dotProducts(lhs, basis, result);
		}

		void increment(State &lhs, State const &rhs, RT scale) const { m_problem.increment(lhs, rhs, scale); }

		void linComb(State &lhs, RT a, State const &rhs_a, RT b, State const &rhs_b) const { m_problem.linComb(lhs, a, rhs_a, b, rhs_b); }

		RT norm2(State const &vector) const { return m_problem.norm2(vector); }

		void scale(State &vector, RT factor) const { m_problem.scale(vector, factor); }

		void setToZero(State &vector) const { m_problem.setToZero(vector); }

	      private:
		Problem &m_problem;
	};

	Problem &m_problem;
	NewtonKrylovOptions m_options;
};

} // namespace quokka::fld

#endif
