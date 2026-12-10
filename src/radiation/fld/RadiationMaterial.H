#ifndef RADIATION_MATERIAL_H_
#define RADIATION_MATERIAL_H_

#include "DiffusionHierarchy.H"
#include "FLDFieldOps.H"
#include "Opacity.H"
#include "SolverSummary.H"

#include <AMReX_Array.H>
#include <AMReX_REAL.H>

#include <limits>
#include <memory>
#include <string>

namespace quokka::fld
{

/** Radiation boundary condition on one face of the domain.  The material
 *  energy has no flux.  Robin: a E + b dE/dn = incoming, with
 *  b = 1/(6 sigma_F); a = 1/4 is the Marshak condition. */
enum class RadiationBoundary { Periodic, Neumann, Robin };

struct RadiationMaterialOptions {
	/** Indexed 2*direction + side (side 0 = low). */
	amrex::Array<RadiationBoundary, 2 * AMREX_SPACEDIM> boundary{};
	/** Robin a and right-hand side, indexed like `boundary`. */
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> robin_a{amrex::Real(0.25), amrex::Real(0.25), amrex::Real(0.25),
							      amrex::Real(0.25), amrex::Real(0.25), amrex::Real(0.25)};
	amrex::Array<amrex::Real, 2 * AMREX_SPACEDIM> incoming{};
	/** Newton converges when dt times the scaled residual norm (the
	 *  relative change the residual implies over one step, independent of
	 *  the time unit) and the relative change fall below this. */
	amrex::Real nonlinear_tolerance = amrex::Real(1.e-8);
	int maximum_nonlinear_iterations = 50;
	int maximum_lag_iterations = 50;
	/** Fail an attempt early when a Newton solve, or the lagged-work
	 *  iteration, has not reduced its residual by the factor
	 *  1/stagnation_factor over the last stagnation_window iterations
	 *  (passes): a stalled attempt is then retried sooner with a shorter
	 *  step.  0 disables the test. */
	int stagnation_window = 0;
	amrex::Real stagnation_factor = amrex::Real(0.5);
	/** Cell-local nonlinear preconditioning: when a Newton iteration
	 *  leaves the residual norm above this fraction of its previous value,
	 *  each cell's own residual is solved for its E (neighbours fixed, in
	 *  red-black order) by a bracketed 1-D iteration of at most
	 *  cell_solve_iterations residual evaluations per colour, before the
	 *  next Newton iteration.  0 disables.  Only cells whose residual is at
	 *  least cell_solve_threshold times the largest are solved.  The sweep is
	 *  kept even if it raises the residual norm. */
	amrex::Real nonlinear_preconditioning_ratio = amrex::Real(0);
	int cell_solve_iterations = 30;
	amrex::Real cell_solve_threshold = amrex::Real(0.1);
	/** Newton-Krylov GMRES and line-search limits. */
	int maximum_linear_iterations = 100;
	int krylov_restart_length = 30;
	int maximum_line_search_iterations = 14;
	/** amrex::GMRES verbosity for the Newton linear solves. */
	int linear_verbosity = 0;
	/** Diagnostic: test the Jacobian products after each linear solve. */
	bool jacobian_check = false;
	/** Opacity, emission and face temperatures use max(T, this); the
	 *  T-derivatives vanish below it. */
	amrex::Real temperature_floor = amrex::Real(1.e-6);
	/** Lower bounds of the energy and temperature norm scales. */
	amrex::Real energy_scale_floor = amrex::Real(1.e-30);
	amrex::Real temperature_scale_floor = amrex::Real(1.e-30);
	/** Floor of the flux-mean opacity sigma_F in the diffusion
	 *  coefficient and flux limiter, which use sqrt(sigma_F^2 + floor^2)
	 *  (a smooth lower bound): it must be positive if sigma_F can
	 *  vanish, so that D stays finite where E is uniform.  The momentum
	 *  coupling (the radiation force and its work term) uses sigma_F
	 *  without it. */
	amrex::Real opacity_floor = amrex::Real(0);
	/** Abort if a step cannot be converged; otherwise advance() restores
	 *  the state and returns false. */
	bool abort_on_failure = true;
};

struct RadiationMaterialState {
	LevelData energy;
	LevelData temperature;
};

struct RadiationMaterialCounters {
	int nonlinear = 0;	   // Newton iterations
	int maximum_nonlinear = 0; // per step
	int krylov = 0;		   // Newton GMRES iterations
	int maximum_krylov = 0;	   // per Newton solve
	int lag_iterations = 0;
	int maximum_lag_iterations = 0;
	int predictor_fallbacks = 0;
	amrex::Long eliminations = 0; // cell-local solve passes
	int maximum_local_iterations = 0;
	amrex::Real final_change = amrex::Real(0);
	amrex::Real maximum_coupled_residual = amrex::Real(0);
	amrex::Real final_coupled_residual = amrex::Real(0);
	SolverSummary summary; // multigrid setups and linear solves
};

/**
 * Grey flux-limited diffusion coupled to a material energy equation, with
 * a velocity field to O(v/c), on a composite AMR hierarchy.  In units with
 * a_r = c = 1 and v in units of c:
 *
 *   dE/dt + div[F0 + v.(E I + P)]
 *       = sigma_P (T^4 - E) + (2 sigma_P - sigma_F) v.F0 + S_E
 *   C dT/dt = sigma_P (E - T^4) - 2 sigma_P v.F0 + S_T
 *
 * with F0 = -D grad E the comoving FLD flux, D = lambda(R)/sigma_F with the
 * Levermore-Pomraning limiter lambda and R = |grad E|/(sigma_F E), sigma_F
 * the flux-mean opacity, P the Levermore Eddington tensor of the limiter, C
 * the heat capacity per unit volume, sigma_P the Planck-mean opacity, and
 * the mixed-frame four-force of He, Wibking & Krumholz (2024): the flow
 * gains momentum at the rate G = sigma_F F0 + sigma_P v (E - T^4)
 * (fill_radiation_force) and kinetic energy at the rate sigma_F v.F0.  The
 * material is not advected here (the caller's hydrodynamics does that).
 * Each step is backward Euler, with the flux limiter's R and the Eddington
 * tensor's direction taking E from the start of the step (first order in
 * time).  It is solved by nonlinear elimination: T(E) cell by cell, then
 * Newton-Krylov on E with an assembled Jacobian, preconditioned by one
 * multigrid cycle (MLABecLapAMG), and with the work term's flux lagged over
 * an outer iteration.  If Newton fails, a step is retried from damped
 * linearized (Picard) predictor iterations.
 *
 * The opacities sigma_P and sigma_F come from the model `Opacity` (see
 * Opacity.H), evaluated at every temperature the solver tries.  A code
 * instantiates the solver for its model by including RadiationMaterialImpl.H.
 */
template <class Opacity> class BasicRadiationMaterialSolver
{
      public:
	BasicRadiationMaterialSolver(DiffusionHierarchy const &hierarchy, RadiationMaterialOptions options, Opacity opacity = Opacity{});
	~BasicRadiationMaterialSolver();

	BasicRadiationMaterialSolver(BasicRadiationMaterialSolver const &) = delete;
	BasicRadiationMaterialSolver &operator=(BasicRadiationMaterialSolver const &) = delete;

	[[nodiscard]] RadiationMaterialState make_state() const;

	/** The opacity model's per-cell parameters, Opacity::ncomp components
	 *  (copied); zero by default. */
	void set_opacities(LevelData const &opacity);

	/** Heat capacity per unit volume C (copied); one by default. */
	void set_heat_capacity(LevelData const &heat_capacity);

	/** Velocity in units of c, AMREX_SPACEDIM components with at least one
	 *  ghost layer, which is copied too (ghost cells outside the domain
	 *  give the velocity of the advective flux through a physical
	 *  boundary).  Zero by default. */
	void set_velocity(LevelData const &velocity);

	/** Manufactured sources S_E and S_T (copied); zero by default. */
	void set_sources(LevelData const &energy_source, LevelData const &temperature_source);

	/** Diagnostic: test the Jacobian products after each linear solve
	 *  (RadiationMaterialOptions::jacobian_check) from the next advance on. */
	void set_jacobian_check(bool check);

	/** Advance by dt.  If the step cannot be converged it aborts, or with
	 *  abort_on_failure = false restores `state` and returns false. */
	bool advance(RadiationMaterialState &state, amrex::Real dt);

	/** Cell-centered comoving flux F0 (the mean of the face fluxes in each
	 *  direction; AMREX_SPACEDIM components), for plotfiles. */
	void fill_cell_flux(RadiationMaterialState const &state, LevelData &flux);

	/** Momentum per unit volume and time the radiation gives the flow,
	 *  G = sigma_F F0 + sigma_P v (E - T^4) (AMREX_SPACEDIM components), at
	 *  `state`; sigma_F without opacity_floor. */
	void fill_radiation_force(RadiationMaterialState const &state, LevelData &force);

	[[nodiscard]] RadiationMaterialCounters const &counters() const;
	[[nodiscard]] amrex::Vector<amrex::iMultiFab> const &masks() const;

	/** Opaque implementation; public so its helper classes can name it. */
	struct Impl;

      private:
	std::unique_ptr<Impl> m_impl;
};

} // namespace quokka::fld

#endif
