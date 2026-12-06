#ifndef RADIATION_MATERIAL_IMPL_H_
#define RADIATION_MATERIAL_IMPL_H_

// The implementation of BasicRadiationMaterialSolver, for codes that
// instantiate it with their opacity model.

#include "RadiationMaterial.H"

#include "CompositeExchange.H"
#include "MLABecLapAMG.H"
#include "NewtonKrylovSolver.H"

#include <AMReX_GpuBuffer.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace quokka::fld
{

using namespace amrex;

namespace rm_detail
{

inline Real linear_tolerance() { return (sizeof(Real) == sizeof(float)) ? Real(5.e-5) : Real(2.e-10); }

inline void record_setup(SolverSummary &summary, MLABecLapAMG const &solver)
{
	if (summary.preconditioner.empty()) {
		summary.preconditioner = solver.preconditioner_name();
	}
	AMREX_ALWAYS_ASSERT(summary.preconditioner == solver.preconditioner_name());
	++summary.setups;
	summary.setup_seconds += solver.setup_seconds();
	if (solver.preconditioner() == MLABecPreconditioner::AMG) {
		auto const &diagnostics = solver.diagnostics();
		summary.maximum_levels = amrex::max(summary.maximum_levels, diagnostics.levels);
		summary.maximum_operator_complexity = amrex::max(summary.maximum_operator_complexity, diagnostics.operator_complexity);
	}
}

inline void record_solve(SolverSummary &summary, SolveInfo const &solution)
{
	++summary.solves;
	summary.total_iterations += solution.iterations;
	summary.maximum_iterations = amrex::max(summary.maximum_iterations, solution.iterations);
	summary.maximum_relative_residual = amrex::max(summary.maximum_relative_residual, solution.relative_residual);
	summary.solve_seconds += solution.solve_seconds;
	summary.preconditioner_seconds += solution.preconditioner_seconds;
}

int constexpr rm_periodic = 0;
int constexpr rm_neumann = 1;
int constexpr rm_robin = 2;

// Everything the kernels need, copied into device lambdas by value,
// including the opacity model.  dx and the domain bounds are those of the
// level being processed.
template <class Opacity> struct RMPhysics {
	Opacity opacity{};
	Real temperature_floor = Real(1.e-6);
	Real opacity_floor = Real(0);
	GpuArray<Real, 3> dx{};
	Real dt = Real(1);
	bool moving = false;
	GpuArray<int, 6> boundary{};
	GpuArray<Real, 6> robin_a{};
	GpuArray<Real, 6> incoming{};
	GpuArray<int, 3> domain_lo{};
	GpuArray<int, 3> domain_hi{};
};

// Face diffusion coefficients of one box, by direction.
using RMFaces = GpuArray<Array4<Real const>, 3>;

template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_positive(P const &p, Real t) noexcept { return amrex::max(t, p.temperature_floor); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_fourth(Real t) noexcept
{
	Real const t2 = t * t;
	return t2 * t2;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_dot(GpuArray<Real, 3> const &a, GpuArray<Real, 3> const &b) noexcept
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE GpuArray<Real, 3> rm_velocity(Array4<Real const> const &v, IntVect const &c) noexcept
{
	return {v(c, 0), v(c, 1), v(c, 2)};
}

// sigma_P of cell c at temperature t (at least the temperature floor), and
// its derivative in `dsigma`, which vanishes below the floor: there the
// opacity does not depend on T.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_planck(P const &p, Array4<Real const> const &o, IntVect const &c, Real t, Real &dsigma) noexcept
{
	Real const sigma = p.opacity.planck(o, c, rm_positive(p, t), dsigma);
	if (!(t > p.temperature_floor)) {
		dsigma = Real(0);
	}
	return sigma;
}

template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_planck(P const &p, Array4<Real const> const &o, IntVect const &c, Real t) noexcept
{
	Real unused;
	return rm_planck(p, o, c, t, unused);
}

// sigma_F of cell c at temperature t, without the opacity floor: the
// momentum coupling (the force sigma_F F on the gas and its work term in the
// radiation energy equation).  The floor bounds the diffusion coefficient
// only; it carries no gas, so it must exert no force: in near-vacuum gas a
// floor many times rho kappa_F would accelerate it without bound.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_coupling_flux_opacity(P const &p, Array4<Real const> const &o, IntVect const &c, Real t) noexcept
{
	return p.opacity.flux(o, c, rm_positive(p, t));
}

// sigma_F of cell c at temperature t combined with the opacity floor as
// sqrt(sigma_F^2 + floor^2): the diffusion coefficient and flux limiter.
// Smooth in T, unlike max(sigma_F, floor), whose kink where sigma_F crosses
// the floor stalls the Newton iteration as the kinks of a linearly
// interpolated opacity table do.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_floored_opacity(Real sigma, Real floor) noexcept { return std::sqrt(sigma * sigma + floor * floor); }

template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_flux_opacity(P const &p, Array4<Real const> const &o, IntVect const &c, Real t) noexcept
{
	return rm_floored_opacity(rm_coupling_flux_opacity(p, o, c, t), p.opacity_floor);
}

// The data of one cell's material equation g(T) = 0 (see
// rm_material_residual); E is clamped at zero.
struct RMCellData {
	Array4<Real const> opacity; // the opacity model's cell parameters
	IntVect cell;
	Real heat_capacity;
	Real energy;
	Real work; // v . (lagged flux)
	Real old_temperature;
	Real source;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE RMCellData rm_cell_data(Array4<Real const> const &o, Array4<Real const> const &hc, Real energy, Real work,
								 Real old_temperature, Real source, IntVect const &c) noexcept
{
	return {o, c, hc(c), amrex::max(energy, Real(0)), work, old_temperature, source};
}

// g(T) = C (T - T^n)/dt - sigma_P (E - T^4) + 2 sigma_P work - S_T, and
// dg/dT in `slope`.  sigma_P and T^4 are flat below the rm_positive floor.
// `scale` is the sum of the magnitudes of g's terms: |g| below a few ulps of
// it is roundoff, and no Newton step from there is meaningful.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto rm_material_residual(P const &p, Real inverse_dt, RMCellData const &c, Real temperature, Real &slope,
								   Real &scale) noexcept -> Real
{
	Real const tp = rm_positive(p, temperature);
	Real dsigma;
	Real const sigma = rm_planck(p, c.opacity, c.cell, temperature, dsigma);
	Real const t4 = rm_fourth(tp);
	Real const dt4 = temperature > p.temperature_floor ? Real(4) * tp * tp * tp : Real(0);
	Real const heat = c.heat_capacity * inverse_dt;
	slope = heat - dsigma * (c.energy - t4) + sigma * dt4 + Real(2) * dsigma * c.work;
	scale = std::abs(heat * temperature) + std::abs(heat * c.old_temperature) + std::abs(sigma * c.energy) + std::abs(sigma * t4) +
		std::abs(Real(2) * sigma * c.work) + std::abs(c.source);
	return heat * (temperature - c.old_temperature) - sigma * (c.energy - t4) + Real(2) * sigma * c.work - c.source;
}

template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto rm_material_residual(P const &p, Real inverse_dt, RMCellData const &c, Real temperature, Real &slope) noexcept
    -> Real
{
	Real unused;
	return rm_material_residual(p, inverse_dt, c, temperature, slope, unused);
}

// dT/dE = -g_E/g_T at the root x, with g_E = -sigma_P(T).  C tau enters the
// reaction coefficient (1 + C tau)/dt of the ReducedProblem preconditioner,
// which AMG needs positive.  Where
// g_T lies in [-sigma_P, 0] (runaway opacity) the derivative is dropped;
// it is exact everywhere else.  NaN g_T gives 0.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_temperature_derivative(P const &p, Real inverse_dt, RMCellData const &c, Real x, Real &exact) noexcept
{
	Real gp;
	rm_material_residual(p, inverse_dt, c, x, gp);
	Real const sigma = rm_planck(p, c.opacity, c.cell, x);
	exact = gp != Real(0) && std::isfinite(sigma / gp) ? sigma / gp : Real(0);
	return gp > Real(0) || gp < -sigma ? sigma / gp : Real(0);
}

// Relative temperature step of the Jacobian's centred differences of
// sigma_F.  A tabulated opacity is interpolated piecewise (in log-log
// space for the FLD tables, with nodes about 1% apart), so its slope jumps
// at the nodes; a step much shorter than the node spacing gives the slope
// of the segment the temperature lies in, which is the derivative of the
// residual, except within this step of a node.  A step of 1e-3 straddled
// a node in a fifth of the cells and averaged the two slopes there.
inline constexpr Real rm_opacity_derivative_step = Real(1.e-7);

// Levermore-Pomraning flux limiter lambda(R).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_levermore(Real r) noexcept
{
	if (r > Real(1.e8)) {
		return Real(1) / r;
	}
	return (Real(2) + r) / (Real(6) + Real(3) * r + r * r);
}

// lambda(R)/sigma for R = gradient/(sigma E), finite for sigma = 0 when the
// gradient is not: then E/gradient, the free-streaming limit.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_limited_diffusion(Real sigma, Real e, Real gradient) noexcept
{
	Real const ep = amrex::max(e, Real(1.e-30));
	if (sigma * ep * Real(1.e8) < gradient) {
		return ep / gradient;
	}
	return rm_levermore(gradient / (sigma * ep)) / sigma;
}

template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool rm_is_boundary_face(P const &p, IntVect const &c, int d, int side) noexcept
{
	if (p.boundary[2 * d + side] == rm_periodic) {
		return false;
	}
	return side == 0 ? c[d] == p.domain_lo[d] : c[d] == p.domain_hi[d];
}

// For a ghost cell g outside the domain across exactly one non-periodic
// face, that face (2 d + side) and the boundary cell inside it; -1
// otherwise.  Robin data live in these exterior ghost cells, one value per
// face, so the faces of edge and corner cells are independent.  Periodic
// directions are ignored: a ghost cell also outside across a periodic face
// is the periodic image of an exterior ghost cell, and must hold the same
// data, because the solver copies Robin data together with their ghost
// cells and a periodic shift can map one onto the other.  Its boundary cell
// is then a periodic ghost cell, which FillBoundary fills.
template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int rm_exterior_face(P const &p, IntVect const &g, IntVect &inside) noexcept
{
	int face = -1;
	for (int d = 0; d < 3; ++d) {
		int side = -1;
		if (g[d] < p.domain_lo[d]) {
			side = 0;
		}
		if (g[d] > p.domain_hi[d]) {
			side = 1;
		}
		if (side < 0 || p.boundary[2 * d + side] == rm_periodic) {
			continue;
		}
		if (face >= 0) {
			return -1;
		}
		face = 2 * d + side;
	}
	if (face >= 0) {
		int const d = face / 2;
		inside = g;
		inside[d] = face % 2 == 0 ? p.domain_lo[d] : p.domain_hi[d];
	}
	return face;
}

// Cell D = lambda(R)/sigma_F with the Levermore-Pomraning limiter and
// R = |grad E|/(sigma_F E) from central differences of `e` (the flux
// limiter's E).  Across a Robin face the outside value is reflected about
// the equilibrium incoming/a; across a Neumann face it is the cell's.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_cell_diffusion_sigma(P const &p, Array4<Real const> const &e, IntVect const &c, Real sigma) noexcept
{
	Real gradient_squared = Real(0);
	for (int d = 0; d < 3; ++d) {
		IntVect const s = IntVect::TheDimensionVector(d);
		Real value[2];
		for (int side = 0; side < 2; ++side) {
			int const face = 2 * d + side;
			if (rm_is_boundary_face(p, c, d, side)) {
				value[side] = p.boundary[face] == rm_robin ? Real(2) * p.incoming[face] / p.robin_a[face] - e(c) : e(c);
			} else {
				value[side] = side == 0 ? e(c - s) : e(c + s);
			}
		}
		Real const g = (value[1] - value[0]) / (Real(2) * p.dx[d]);
		gradient_squared += g * g;
	}
	return rm_limited_diffusion(sigma, e(c), std::sqrt(gradient_squared));
}

template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_cell_diffusion(P const &p, Array4<Real const> const &e, Array4<Real const> const &t,
								Array4<Real const> const &o, IntVect const &c) noexcept
{
	return rm_cell_diffusion_sigma(p, e, c, rm_flux_opacity(p, o, c, t(c)));
}

// Diffusion coefficient on `face` (normal to d): the harmonic mean of the
// cell coefficients `dcell`.  At a non-periodic domain face the outside cell
// is replaced by the inside one.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_face_coefficient(P const &p, Array4<Real const> const &dcell, IntVect const &face, int d) noexcept
{
	IntVect lo = face - IntVect::TheDimensionVector(d);
	IntVect hi = face;
	if (p.boundary[2 * d] != rm_periodic) {
		if (face[d] == p.domain_lo[d]) {
			lo = hi;
		}
		if (face[d] == p.domain_hi[d] + 1) {
			hi = lo;
		}
	}
	Real const dl = dcell(lo);
	Real const dr = dcell(hi);
	return Real(2) * dl * dr / (dl + dr);
}

// Flux out of the domain through the Robin face (d, side) of a boundary
// cell: a linear profile to the face in a E + b dE/dn = incoming gives
// F_out = D (a E - incoming)/(b + a h/2).  Zero for Neumann.
template <class P> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_robin_outflow(P const &p, Real face_diffusion, Real e, Real b, int d, int side) noexcept
{
	int const face = 2 * d + side;
	if (p.boundary[face] != rm_robin) {
		return Real(0);
	}
	Real const a = p.robin_a[face];
	return face_diffusion * (a * e - p.incoming[face]) / (b + a * Real(0.5) * p.dx[d]);
}

// Comoving flux F0 (positive in +d) on the face of cell c on `side`.  The
// Robin b of a domain face is in the exterior ghost cell across it.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_face_flux(P const &p, Array4<Real const> const &e, RMFaces const &b, Array4<Real const> const &rb,
							   IntVect const &c, int d, int side) noexcept
{
	IntVect const s = IntVect::TheDimensionVector(d);
	if (rm_is_boundary_face(p, c, d, side)) {
		Real const out = rm_robin_outflow(p, b[d](side == 0 ? c : c + s), e(c), rb(side == 0 ? c - s : c + s), d, side);
		return side == 0 ? -out : out;
	}
	if (side == 0) {
		return -b[d](c) * (e(c) - e(c - s)) / p.dx[d];
	}
	return -b[d](c + s) * (e(c + s) - e(c)) / p.dx[d];
}

// Cell-centered F0: the mean of the two face fluxes in each direction.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE GpuArray<Real, 3> rm_cell_flux(P const &p, Array4<Real const> const &e, RMFaces const &b, Array4<Real const> const &rb,
									IntVect const &c) noexcept
{
	GpuArray<Real, 3> flux{};
	for (int d = 0; d < 3; ++d) {
		flux[d] = Real(0.5) * (rm_face_flux(p, e, b, rb, c, d, 0) + rm_face_flux(p, e, b, rb, c, d, 1));
	}
	return flux;
}

// Radiation enthalpy flux v.(E I + P) at a cell center, with the Levermore
// tensor P = E[(1 - f)/2 I + (3f - 1)/2 n n], f = lambda + (lambda R)^2,
// R = |grad E|/(sigma_F E), and the lambda(R) of the diffusion coefficient.
// R and n take E from `el`, the E of the flux limiter.
template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE GpuArray<Real, 3> rm_enthalpy_flux_sigma(P const &p, Array4<Real const> const &e, Array4<Real const> const &el,
										  GpuArray<Real, 3> const &v, IntVect const &c, Real sigma) noexcept
{
	Real const ec = e(c);
	Real f = Real(1) / Real(3);
	GpuArray<Real, 3> n{};
	Real g[3];
	for (int d = 0; d < 3; ++d) {
		IntVect const s = IntVect::TheDimensionVector(d);
		g[d] = (el(c + s) - el(c - s)) / (Real(2) * p.dx[d]);
	}
	Real const gmag = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
	Real const ep = amrex::max(el(c), Real(1.e-30));
	if (sigma * ep * Real(1.e8) < gmag) {
		f = Real(1); // free streaming
	} else {
		Real const r = gmag / (sigma * ep);
		Real const lambda = rm_levermore(r);
		f = lambda + lambda * lambda * r * r;
	}
	if (gmag > Real(0)) {
		for (int d = 0; d < 3; ++d) {
			n[d] = g[d] / gmag;
		}
	}
	Real const vn = rm_dot(v, n);
	GpuArray<Real, 3> a{};
	for (int d = 0; d < 3; ++d) {
		a[d] = ec * (v[d] + Real(0.5) * (Real(1) - f) * v[d] + Real(0.5) * (Real(3) * f - Real(1)) * vn * n[d]);
	}
	return a;
}

template <class P>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE GpuArray<Real, 3> rm_enthalpy_flux(P const &p, Array4<Real const> const &e, Array4<Real const> const &el,
									    Array4<Real const> const &t, Array4<Real const> const &o,
									    GpuArray<Real, 3> const &v, IntVect const &c) noexcept
{
	return rm_enthalpy_flux_sigma(p, e, el, v, c, rm_flux_opacity(p, o, c, t(c)));
}

// Velocity normal to the low face of cell c in direction d: the mean of
// the two cells' (ghost cells give it at physical and coarse/fine faces).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_face_velocity(Array4<Real const> const &v, IntVect const &c, int d) noexcept
{
	return Real(0.5) * (v(c - IntVect::TheDimensionVector(d), d) + v(c, d));
}

// Upwind face value of a cell-centered advective quantity.  (Centered
// values with the explicit forward-Euler material update are unstable once
// radiation diffusion no longer damps grid-scale modes.)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rm_upwind(Real face_velocity, Real left, Real right) noexcept { return face_velocity >= Real(0) ? left : right; }

enum class WorkCoupling { Current, Lagged };

inline LinOpBCType rm_linop_type(RadiationBoundary boundary)
{
	switch (boundary) {
		case RadiationBoundary::Periodic:
			return LinOpBCType::Periodic;
		case RadiationBoundary::Neumann:
			return LinOpBCType::Neumann;
		case RadiationBoundary::Robin:
			return LinOpBCType::Robin;
	}
	return LinOpBCType::Neumann;
}

inline RMFaces rm_faces(FaceData const &bcoef, int level, MFIter const &mfi)
{
	return {bcoef[level][0]->const_array(mfi), bcoef[level][1]->const_array(mfi), bcoef[level][2]->const_array(mfi)};
}

} // namespace rm_detail

using namespace rm_detail;

template <class Opacity> struct BasicRadiationMaterialSolver<Opacity>::Impl {
	Impl(DiffusionHierarchy const &a_hierarchy, RadiationMaterialOptions a_options, Opacity a_opacity)
	    : hierarchy(a_hierarchy), options(std::move(a_options)), masks_(make_composite_masks(a_hierarchy)),
	      op(a_hierarchy.geom, a_hierarchy.grids, a_hierarchy.dmap), solver(op), opacity(make_cell_data(a_hierarchy, Opacity::ncomp, 1)),
	      heat_capacity(make_cell_data(a_hierarchy, 1, 0)), velocity(make_cell_data(a_hierarchy, 3, 1)), old_energy(make_cell_data(a_hierarchy, 1, 0)),
	      old_temperature(make_cell_data(a_hierarchy, 1, 0)), source_energy(make_cell_data(a_hierarchy, 1, 0)),
	      source_temperature(make_cell_data(a_hierarchy, 1, 0)), energy(make_cell_data(a_hierarchy, 1, 2)), temperature(make_cell_data(a_hierarchy, 1, 2)),
	      eliminated_temperature(make_cell_data(a_hierarchy, 1, 2)), cell_diffusion(make_cell_data(a_hierarchy, 1, 2)),
	      limiter_energy(make_cell_data(a_hierarchy, 1, 2)), enthalpy_flux(make_cell_data(a_hierarchy, 3, 1)),
	      lagged_flux(make_cell_data(a_hierarchy, 3, 0)), residual_energy(make_cell_data(a_hierarchy, 1, 0)),
	      residual_temperature(make_cell_data(a_hierarchy, 1, 0)), temperature_derivative(make_cell_data(a_hierarchy, 2, 0)),
	      acoef(make_cell_data(a_hierarchy, 1, 0)), robin_a(make_cell_data(a_hierarchy, 1, 1)), robin_b(make_cell_data(a_hierarchy, 1, 1)),
	      robin_f(make_cell_data(a_hierarchy, 1, 1)), robin_zero(make_cell_data(a_hierarchy, 1, 1)), zero(make_cell_data(a_hierarchy, 1, 0)),
	      update_correction(make_cell_data(a_hierarchy, 1, 1)), update_rhs(make_cell_data(a_hierarchy, 1, 0)),
	      next_energy(make_cell_data(a_hierarchy, 1, 0)), next_temperature(make_cell_data(a_hierarchy, 1, 0)), bcoef(make_face_data(a_hierarchy))
	{
		// Linear-solve failures fail the step attempt; see attempt_step.
		solver.setAbortOnFailure(false);
		physics.opacity = a_opacity;
		energy_temperature = make_cell_data(hierarchy, 3, energy[0]->nGrow());
		for (int level = 0; level < levels(); ++level) {
			energy[level] = std::make_unique<MultiFab>(*energy_temperature[level], amrex::make_alias, 0, 1);
			temperature[level] = std::make_unique<MultiFab>(*energy_temperature[level], amrex::make_alias, 1, 1);
			cell_diffusion[level] = std::make_unique<MultiFab>(*energy_temperature[level], amrex::make_alias, 2, 1);
		}
		for (int d = 0; d < 3; ++d) {
			bool const periodic_lo = options.boundary[2 * d] == RadiationBoundary::Periodic;
			bool const periodic_hi = options.boundary[2 * d + 1] == RadiationBoundary::Periodic;
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(periodic_lo == periodic_hi && periodic_lo == hierarchy.geom[0].isPeriodic(d),
							 "Periodic boundaries must match the geometry on both sides");
			for (int side = 0; side < 2; ++side) {
				int const face = 2 * d + side;
				RadiationBoundary const type = options.boundary[face];
				physics.boundary[face] = type == RadiationBoundary::Periodic  ? rm_periodic
							 : type == RadiationBoundary::Neumann ? rm_neumann
											      : rm_robin;
				physics.robin_a[face] = options.robin_a[face];
				physics.incoming[face] = options.incoming[face];
				if (type == RadiationBoundary::Robin) {
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(options.robin_a[face] > Real(0), "Robin a must be positive");
					has_robin = true;
				}
			}
			lobc[d] = rm_linop_type(options.boundary[2 * d]);
			hibc[d] = rm_linop_type(options.boundary[2 * d + 1]);
		}
		// At rest until set_velocity.
		set_level_data(velocity, Real(0));
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(options.temperature_floor > Real(0), "temperature_floor must be positive");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(options.opacity_floor >= Real(0), "opacity_floor must not be negative");
		physics.temperature_floor = options.temperature_floor;
		physics.opacity_floor = options.opacity_floor;
		set_level_data(opacity, Real(0));
		set_level_data(heat_capacity, Real(1));
		set_level_data(source_energy, Real(0));
		set_level_data(source_temperature, Real(0));
		set_level_data(lagged_flux, Real(0));
		set_level_data(enthalpy_flux, Real(0));
		set_level_data(acoef, Real(0));
		set_level_data(cell_diffusion, Real(0));
		set_level_data(zero, Real(0));
		set_level_data(robin_zero, Real(0));
		// Each Robin face's a and right-hand side in its exterior ghost
		// cells.
		set_level_data(robin_a, Real(1));
		set_level_data(robin_b, Real(1));
		set_level_data(robin_f, Real(0));
		fill_robin_data();
	}

	// Each Robin face's a and right-hand side into its exterior ghost cells.
	// (Not in the constructor: CUDA forbids device lambdas there.)
	void fill_robin_data()
	{
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			for (MFIter mfi(*robin_f[level]); mfi.isValid(); ++mfi) {
				auto const a = robin_a[level]->array(mfi);
				auto const f = robin_f[level]->array(mfi);
				ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					IntVect const g(AMREX_D_DECL(i, j, k));
					IntVect inside;
					int const face = rm_exterior_face(p, g, inside);
					if (face >= 0 && p.boundary[face] == rm_robin) {
						a(g) = p.robin_a[face];
						f(g) = p.incoming[face];
					}
				});
			}
		}
	}

	// Allocate the velocity work fields and include the velocity terms.
	void enable_motion()
	{
		if (physics.moving) {
			return;
		}
		physics.moving = true;
		advection_flux = make_face_data(hierarchy);
		// Whether each level's cells next to its coarse/fine boundary are not covered by the
		// level above it (AMReX's proper nesting keeps a blocking factor's width between them).
		faces_nested = true;
		for (int level = 0; level + 2 < levels(); ++level) {
			BoxArray const &middle = hierarchy.grids[level + 1];
			BoxArray const &top = hierarchy.grids[level + 2];
			Box const domain = hierarchy.geom[level + 1].Domain();
			for (int i = 0; i < top.size(); ++i) {
				Box const b = amrex::grow(amrex::coarsen(top[i], hierarchy.ref_ratio[level + 1]), 1) & domain;
				faces_nested = faces_nested && middle.contains(b);
			}
		}
		// Each finer level's faces coarsened, on its distribution: the
		// average-down target before the ParallelCopy to the coarse level.
		// Kept for the solver's lifetime, so that the copy's communication
		// pattern (cached by BoxArray) is reused.
		advection_flux_coarsened.resize(levels());
		for (int level = 1; level < levels(); ++level) {
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				MultiFab const &fine = *advection_flux[level][d];
				advection_flux_coarsened[level][d] =
				    std::make_unique<MultiFab>(amrex::coarsen(fine.boxArray(), hierarchy.ref_ratio[level - 1]), fine.DistributionMap(), 1, 0);
			}
		}
	}

	DiffusionHierarchy const &hierarchy;
	RadiationMaterialOptions options;
	Vector<iMultiFab> masks_;
	RMPhysics<Opacity> physics;
	bool has_robin = false;
	// Norms are volume averages over the domain, so that they do not depend
	// on the length unit.
	Real inverse_volume = Real(1) / hierarchy.geom[0].ProbDomain().volume();
	Array<LinOpBCType, AMREX_SPACEDIM> lobc{};
	Array<LinOpBCType, AMREX_SPACEDIM> hibc{};
	// The composite diffusion operator, and the linear solver and
	// preconditioner for it.
	CompositeABecOperator op;
	MLABecLapAMG solver;
	RadiationMaterialCounters counters;
	// coupled_residual_norm at the accepted state, if attempt_step already
	// evaluated it there; negative otherwise.
	Real accepted_coupled_residual = Real(-1);
	// Lag iterations in this step, over all attempts (like step_nonlinear).
	int step_lag = 0;
	// Bumped whenever the loaded state, T(E), the lagged flux, or the
	// residual changes, so a problem can tell whether the work fields
	// still hold its last residual().
	long generation = 0;
	// Bumped whenever bcoef changes (see ABecCoefficients::bcoef_generation).
	long face_generation = 0;

	LevelData opacity; // the opacity model's Opacity::ncomp per-cell parameters
	LevelData heat_capacity;
	LevelData velocity;
	LevelData old_energy;	   // E^n
	LevelData old_temperature; // T^n
	LevelData source_energy;
	LevelData source_temperature;
	LevelData energy; // work copies with halos
	LevelData temperature;
	// E, T and the cell D as components 0, 1 and 2 of one field, of which
	// `energy`, `temperature` and `cell_diffusion` are aliases, so that one
	// ghost fill serves all three (see load_loaded_energy).
	LevelData energy_temperature;
	LevelData eliminated_temperature; // T(E), also the warm start
	LevelData cell_diffusion;	  // cell D
	// E at the start of the step, with halos: the flux limiter's
	// R = |grad E|/(sigma_F E) takes |grad E|/E from it (see lag_limiter()).
	LevelData limiter_energy;
	bool limiter_lagged = false;
	LevelData enthalpy_flux;
	LevelData lagged_flux;
	LevelData residual_energy;
	LevelData residual_temperature;
	// Diagnostic (Jacobian check): with record_terms, evaluate_residual also
	// stores the terms of R_E + C R_T separately (see rm_term_names).
	static constexpr int n_residual_terms = 8;
	LevelData residual_terms;
	bool record_terms = false;
	// dT/dE of the elimination: component 0 without the runaway band (for
	// the preconditioner; see rm_temperature_derivative), 1 exact.
	LevelData temperature_derivative;
	LevelData acoef;
	LevelData robin_a; // Robin data in the exterior ghost cells
	LevelData robin_b;
	LevelData robin_f;
	LevelData robin_zero;
	LevelData zero;
	// Scratch for the predictor iterations, allocated once instead of on
	// every iteration.
	LevelData update_correction;
	LevelData update_rhs;
	LevelData next_energy;
	LevelData next_temperature;
	// The assembled Jacobian (see assemble_jacobian): per cell dT/dE, dD/dT
	// and d(enthalpy flux)/dT with a halo; its diagonal and stencil.
	LevelData jac_cell;
	LevelData jac_acoef;
	LevelData jac_stencil;
	std::unique_ptr<CompositeABecOperator> jac_op;
	CompositeABecOperator *jacobian_operator = nullptr;
	FaceData bcoef; // face D of the loaded state
	// Only with a moving medium: the upwind enthalpy flux on faces, with
	// each coarse face under a finer level replaced by the mean of the fine
	// faces it covers, so the advection is conservative across levels.
	FaceData advection_flux;
	FaceData advection_flux_coarsened; // see enable_motion
	bool faces_nested = false;	   // see enable_motion
	CompositeExchange face_exchange;

	[[nodiscard]] int levels() const { return static_cast<int>(hierarchy.geom.size()); }

	[[nodiscard]] RMPhysics<Opacity> level_physics(int level) const
	{
		RMPhysics<Opacity> p = physics;
		Box const domain = hierarchy.geom[level].Domain();
		for (int d = 0; d < 3; ++d) {
			p.dx[d] = hierarchy.geom[level].CellSize(d);
			p.domain_lo[d] = domain.smallEnd(d);
			p.domain_hi[d] = domain.bigEnd(d);
		}
		return p;
	}

	Real scale(LevelData const &field, Real floor) const { return amrex::max(composite_maximum(field, masks_), floor); }

	// Copy (E, T) into the halo-carrying work fields (averaged down, with
	// periodic images, coarse-fine interpolation, or constant extrapolation)
	// and evaluate the face diffusion coefficients and Robin data; for a
	// moving medium also the cell enthalpy fluxes with one halo layer and
	// the upwind face fluxes.
	void load_state(LevelData const &e, LevelData const &t)
	{
		copy_level_data(energy, e);
		load_loaded_energy(t);
	}

	// load_state with E already copied into `energy`, as eliminate()
	// leaves it.
	void load_loaded_energy(LevelData const &t)
	{
		BL_PROFILE("FLD::load");
		++generation;
		BL_PROFILE_VAR("FLD::load::copy_average_down", copy_timer);
		copy_level_data(temperature, t);
		average_down_hierarchy(energy_temperature, hierarchy); // D is computed anew below
		BL_PROFILE_VAR_STOP(copy_timer);
		if (limiter_lagged) {
			// D of a cell takes T there and the lagged limiter E with its halo, which lag_limiter
			// filled: compute it first, and fill E, T and D together.
			update_cell_diffusion();
			BL_PROFILE_VAR("FLD::load::fill_ghosts", ghost_timer);
			fill_level_ghosts(energy_temperature, hierarchy);
			BL_PROFILE_VAR_STOP(ghost_timer);
		} else {
			// D takes the gradient of the loaded E: fill E and T first, then D.
			BL_PROFILE_VAR("FLD::load::fill_ghosts", ghost_timer);
			fill_level_ghosts(energy_temperature, hierarchy);
			BL_PROFILE_VAR_STOP(ghost_timer);
			update_cell_diffusion();
			BL_PROFILE("FLD::load::coefficients::fill_ghosts");
			fill_level_ghosts(cell_diffusion, hierarchy);
		}
		update_face_coefficients();
		if (!physics.moving) {
			return;
		}
		BL_PROFILE_VAR("FLD::load::advection_fluxes", advection_timer);
		// One launch per level and field, over all boxes.
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			{
				auto const ea = energy[level]->const_arrays();
				auto const la = limiter_source()[level]->const_arrays();
				auto const ta = temperature[level]->const_arrays();
				auto const oa = opacity[level]->const_arrays();
				auto const va = velocity[level]->const_arrays();
				auto const a = enthalpy_flux[level]->arrays();
				ParallelFor(*enthalpy_flux[level], IntVect(1), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					IntVect const c(AMREX_D_DECL(i, j, k));
					auto const flux = rm_enthalpy_flux(p, ea[b], la[b], ta[b], oa[b], rm_velocity(va[b], c), c);
					for (int d = 0; d < 3; ++d) {
						a[b](c, d) = flux[d];
					}
				});
			}
			auto const a = enthalpy_flux[level]->const_arrays();
			auto const va = velocity[level]->const_arrays();
			for (int d = 0; d < 3; ++d) {
				auto const out = advection_flux[level][d]->arrays();
				ParallelFor(*advection_flux[level][d], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					IntVect const face(AMREX_D_DECL(i, j, k));
					IntVect const lo = face - IntVect::TheDimensionVector(d);
					out[b](face) = rm_upwind(rm_face_velocity(va[b], face, d), a[b](lo, d), a[b](face, d));
				});
			}
		}
		BL_PROFILE_VAR_STOP(advection_timer);
		BL_PROFILE("FLD::load::average_down_faces");
		// amrex::average_down_faces, with its temporaries cached and
		// without its stream synchronization.
		if (faces_nested) {
			// Every level from its finer level's own faces, in one exchange.  A coarse face
			// read by an uncovered cell is on the boundary of the finer level, whose cells
			// there are not covered by the level above it (faces_nested): so it gets what
			// the level-by-level average gives.  Faces deeper under the finer levels differ,
			// but nothing reads them.
			std::vector<CompositeExchange::Op> ops;
			for (int level = levels() - 2; level >= 0; --level) {
				IntVect const ratio = hierarchy.ref_ratio[level];
				for (int d = 0; d < AMREX_SPACEDIM; ++d) {
					MultiFab &ctmp = *advection_flux_coarsened[level + 1][d];
					auto const c = ctmp.arrays();
					auto const f = advection_flux[level + 1][d]->const_arrays();
					ParallelFor(ctmp, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
						amrex_avgdown_faces(i, j, k, 0, c[b], f[b], 0, 0, ratio, d);
					});
					ops.push_back(CompositeExchange::parallelCopy(*advection_flux[level][d], ctmp, 0, 0, 1, IntVect(0), IntVect(0),
										      hierarchy.geom[level].periodicity()));
				}
			}
			face_exchange.execute(ops);
			return;
		}
		for (int level = levels() - 2; level >= 0; --level) {
			IntVect const ratio = hierarchy.ref_ratio[level];
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				MultiFab &ctmp = *advection_flux_coarsened[level + 1][d];
				auto const c = ctmp.arrays();
				auto const f = advection_flux[level + 1][d]->const_arrays();
				ParallelFor(ctmp, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					amrex_avgdown_faces(i, j, k, 0, c[b], f[b], 0, 0, ratio, d);
				});
				// the three directions in flight at once (the levels go in order: a level's
				// averages take the finer level's)
				advection_flux[level][d]->ParallelCopy_nowait(ctmp, 0, 0, 1, IntVect(0), IntVect(0), hierarchy.geom[level].periodicity());
			}
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				advection_flux[level][d]->ParallelCopy_finish();
			}
		}
	}

	// The E of the flux limiter: the start of the step's, once advance()
	// has lagged it, else (before the first step) the loaded E.
	[[nodiscard]] LevelData const &limiter_source() const { return limiter_lagged ? limiter_energy : energy; }

	// Freeze the flux limiter over the step: R = |grad E|/(sigma_F E) takes
	// |grad E|/E from the step's initial E, while sigma_F follows T; so do
	// the Eddington factor and direction of the enthalpy flux.  (Not from
	// E^n + dt S_E: around a compact source that switches on, the cells
	// just outside it would see a steep gradient but only background E,
	// and their streaming D = E/|grad E| would trap the source's energy.)  The
	// limiter is then first-order in time (as in ORION; Krumholz et al.
	// 2007, ApJ 667, 626), but the implicit system is as smooth as without
	// it: |grad E| is not differentiable where the gradient vanishes, and
	// the free-streaming flux E grad E/|grad E| turns with grad E, which
	// limits Newton to short steps.
	void lag_limiter(LevelData const &e)
	{
		BL_PROFILE("FLD::lag_limiter");
		copy_level_data(limiter_energy, e);
		average_down_hierarchy(limiter_energy, hierarchy);
		fill_level_ghosts(limiter_energy, hierarchy);
		limiter_lagged = true;
	}

	// The cell D on the valid cells, covered ones included.  Its halo comes
	// from a ghost fill, not from D computed in the halo from the halos of E
	// and T: at coarse/fine ghosts the composite operator needs the coarse D
	// interpolated (D of interpolated E and T gives the coarse/fine stencil a
	// nonpositive diagonal).
	void update_cell_diffusion()
	{
		BL_PROFILE("FLD::load::cell_diffusion");
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			auto const e = limiter_source()[level]->const_arrays();
			auto const t = temperature[level]->const_arrays();
			auto const o = opacity[level]->const_arrays();
			auto const dc = cell_diffusion[level]->arrays();
			ParallelFor(*cell_diffusion[level], [=] AMREX_GPU_DEVICE(int b, int i, int j, int kk) noexcept {
				IntVect const c(AMREX_D_DECL(i, j, kk));
				dc[b](c) = rm_cell_diffusion(p, e[b], t[b], o[b], c);
			});
		}
	}

	// The face D from the cell D with its halo, and the Robin b.
	void update_face_coefficients()
	{
		BL_PROFILE("FLD::load::coefficients");
		++face_generation;
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			auto const t = temperature[level]->const_arrays();
			auto const o = opacity[level]->const_arrays();
			auto const dc = cell_diffusion[level]->const_arrays();
			for (int d = 0; d < 3; ++d) {
				auto const bc = bcoef[level][d]->arrays();
				ParallelFor(*bcoef[level][d], [=] AMREX_GPU_DEVICE(int b, int i, int j, int kk) noexcept {
					IntVect const face(AMREX_D_DECL(i, j, kk));
					bc[b](face) = rm_face_coefficient(p, dc[b], face, d);
				});
			}
			if (!has_robin) {
				continue;
			}
			// b of each Robin face from the boundary cell inside it, into
			// the face's exterior ghost cell.  Every box covering a ghost
			// cell computes it (from its own halo), so the copies agree.
			auto const rb = robin_b[level]->arrays();
			ParallelFor(*robin_b[level], robin_b[level]->nGrowVect(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int kk) noexcept {
				IntVect const g(AMREX_D_DECL(i, j, kk));
				IntVect n;
				int const face = rm_exterior_face(p, g, n);
				if (face < 0 || p.boundary[face] != rm_robin) {
					return;
				}
				// Marshak: b = 1/(6 sigma_F).
				rb[b](g) = Real(1) / (Real(6) * rm_flux_opacity(p, o[b], n, t[b](n)));
			});
		}
	}

	[[nodiscard]] RobinBCData robin_data(bool homogeneous) const
	{
		if (!has_robin) {
			return {};
		}
		return RobinBCData{get_level_const_ptrs(robin_a), get_level_const_ptrs(robin_b), get_level_const_ptrs(homogeneous ? robin_zero : robin_f)};
	}

	// ascalar * acoef - div(bcoef grad) with the loaded state's face
	// coefficients and the Robin data, homogeneous or not.
	[[nodiscard]] ABecCoefficients coefficients(Real ascalar, bool homogeneous) const
	{
		ABecCoefficients c;
		c.ascalar = ascalar;
		c.bscalar = Real(1);
		c.acoef = get_level_const_ptrs(acoef);
		c.bcoef = get_face_const_ptrs(bcoef);
		c.lobc = lobc;
		c.hibc = hibc;
		c.robin = robin_data(homogeneous);
		c.bcoef_generation = face_generation;
		return c;
	}

	// Residuals of both equations at the loaded state, zero on covered
	// cells: R_E, and R_T as the material energy equation divided by C
	// (a temperature rate).  div F0 comes from the composite diffusion operator, the
	// enthalpy advection from the conservative face fluxes; the material
	// work term uses the current flux, or the lagged flux.
	void evaluate_residual(WorkCoupling coupling)
	{
		BL_PROFILE("FLD::evaluate_residual");
		++generation;
		op.residualWithoutAssembly(get_level_ptrs(residual_energy), get_level_const_ptrs(energy), get_level_const_ptrs(zero),
					   coefficients(Real(0), false));
		BL_PROFILE("FLD::evaluate_residual::local");
		bool const lagged = coupling == WorkCoupling::Lagged;
		// One launch per level over all boxes.
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			Real const inverse_dt = Real(1) / p.dt;
			auto const e = energy[level]->const_arrays();
			auto const t = temperature[level]->const_arrays();
			auto const o = opacity[level]->const_arrays();
			auto const hc = heat_capacity[level]->const_arrays();
			auto const va = velocity[level]->const_arrays();
			auto const b0 = bcoef[level][0]->const_arrays();
			auto const b1 = bcoef[level][1]->const_arrays();
			auto const b2 = bcoef[level][2]->const_arrays();
			auto const rb = robin_b[level]->const_arrays();
			auto const eo = old_energy[level]->const_arrays();
			auto const to = old_temperature[level]->const_arrays();
			auto const se = source_energy[level]->const_arrays();
			auto const st = source_temperature[level]->const_arrays();
			auto const lag = lagged_flux[level]->const_arrays();
			auto const mask = masks_[level].const_arrays();
			auto const re = residual_energy[level]->arrays();
			auto const rt = residual_temperature[level]->arrays();
			bool const moving = p.moving;
			GpuArray<MultiArray4<Real const>, 3> af{};
			if (moving) {
				for (int d = 0; d < 3; ++d) {
					af[d] = advection_flux[level][d]->const_arrays();
				}
			}
			bool const record = record_terms;
			MultiArray4<Real> terms{};
			if (record) {
				terms = residual_terms[level]->arrays();
			}
			ParallelFor(*residual_energy[level], [=] AMREX_GPU_DEVICE(int bx, int i, int j, int kk) noexcept {
				IntVect const c(AMREX_D_DECL(i, j, kk));
				if (!mask[bx](c)) {
					re[bx](c) = Real(0);
					rt[bx](c) = Real(0);
					if (record) {
						for (int n = 0; n < n_residual_terms; ++n) {
							terms[bx](c, n) = Real(0);
						}
					}
					return;
				}
				Real const ec = e[bx](c);
				Real const tc = t[bx](c);
				Real const diffusion = re[bx](c);
				Real divergence = diffusion;
				Real work = Real(0);
				Real material_work = Real(0);
				if (moving) {
					auto const v = rm_velocity(va[bx], c);
					RMFaces const b{b0[bx], b1[bx], b2[bx]};
					auto const flux = rm_cell_flux(p, e[bx], b, rb[bx], c);
					work = rm_dot(v, flux);
					GpuArray<Real, 3> const lagged_flux{lag[bx](c, 0), lag[bx](c, 1), lag[bx](c, 2)};
					material_work = lagged ? rm_dot(v, lagged_flux) : work;
					for (int d = 0; d < 3; ++d) {
						IntVect const s = IntVect::TheDimensionVector(d);
						divergence += (af[d][bx](c + s) - af[d][bx](c)) / p.dx[d];
					}
				}
				Real const sigma_p = rm_planck(p, o[bx], c, tc);
				Real const sigma_f = rm_coupling_flux_opacity(p, o[bx], c, tc);
				Real const t4 = rm_fourth(rm_positive(p, tc));
				re[bx](c) = inverse_dt * (ec - eo[bx](c)) + divergence - sigma_p * (t4 - ec) - (Real(2) * sigma_p - sigma_f) * work - se[bx](c);
				// A temperature rate: the material energy equation
				// divided by C.
				rt[bx](c) = inverse_dt * (tc - to[bx](c)) + (-sigma_p * (ec - t4) + Real(2) * sigma_p * material_work - st[bx](c)) / hc[bx](c);
				if (record) {
					// The terms of R_E + C R_T (the reaction terms cancel).
					auto const out = terms[bx];
					out(c, 0) = inverse_dt * (ec - eo[bx](c));
					out(c, 1) = diffusion;
					out(c, 2) = divergence - diffusion;
					out(c, 3) = -(Real(2) * sigma_p - sigma_f) * work;
					out(c, 4) = -se[bx](c);
					out(c, 5) = inverse_dt * hc[bx](c) * (tc - to[bx](c));
					out(c, 6) = Real(2) * sigma_p * material_work;
					out(c, 7) = -st[bx](c);
				}
			});
		}
	}

	// Store the current cell flux F0 as the lagged work flux.
	void freeze_work_flux()
	{
		++generation;
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			{
				auto const e_all = energy[level]->const_arrays();
				auto const b_x = bcoef[level][0]->const_arrays();
				auto const b_y = bcoef[level][1]->const_arrays();
				auto const b_z = bcoef[level][2]->const_arrays();
				auto const rb_all = robin_b[level]->const_arrays();
				auto const lag_all = lagged_flux[level]->arrays();
				ParallelFor(*lagged_flux[level], [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int kk) noexcept {
					auto const e = e_all[box_no];
					RMFaces const b{b_x[box_no], b_y[box_no], b_z[box_no]};
					auto const rb = rb_all[box_no];
					auto const lag = lag_all[box_no];
					IntVect const c(AMREX_D_DECL(i, j, kk));
					auto const flux = rm_cell_flux(p, e, b, rb, c);
					for (int d = 0; d < 3; ++d) {
						lag(c, d) = flux[d];
					}
				});
			}
		}
	}

	// T(E): cell-local material solves for the energy in `e`, with the work
	// term from the lagged flux.  g(T) is solved with a bracketed Newton
	// iteration (analytic slope, bisection fallback) into
	// eliminated_temperature; optionally returns dT/dE.  The bracket grows
	// from the old temperature in steps of 1.25 toward the sign of -g(T^n),
	// so it holds the first root in the direction the cell heats or cools.
	// Where sigma_P T^4 falls with T (opacity dropping faster than T^-4, as
	// across dust sublimation) g can have several roots for a long step;
	// this one is the state the cell reaches, and it does not depend on the
	// Newton iterate, which a warm start from the previous T(E) would: T(E)
	// then hops between roots and the outer Newton line search fails.
	// The solve absorbs max(E, 0): with E < 0, g may have no positive root.
	// False when a cell-local solve did not converge (on any rank).
	[[nodiscard]] bool eliminate(LevelData const &e, bool with_derivative)
	{
		BL_PROFILE("FLD::rm_eliminate");
		++generation;
		copy_level_data(energy, e);
		++counters.eliminations;
		auto const p = physics;
		Real const inverse_dt = Real(1) / p.dt;
		int constexpr maximum_iterations = 100;
		// Relative; 1e-13 in double, a few ulps in single precision.
		Real constexpr tolerance = std::max(Real(1.e-13), Real(100) * std::numeric_limits<Real>::epsilon());
		ReduceOps<ReduceOpMax, ReduceOpMin> reduce_op;
		ReduceData<int, int> reduce_data(reduce_op);
		using Tuple = typename decltype(reduce_data)::Type;
		for (int level = 0; level < levels(); ++level) {
			{
				// One launch per level over all boxes.
				auto const ea_all = energy[level]->const_arrays();
				auto const oa_all = opacity[level]->const_arrays();
				auto const hc_all = heat_capacity[level]->const_arrays();
				auto const va_all = velocity[level]->const_arrays();
				auto const to_all = old_temperature[level]->const_arrays();
				auto const st_all = source_temperature[level]->const_arrays();
				auto const lag_all = lagged_flux[level]->const_arrays();
				auto const out_all = eliminated_temperature[level]->arrays();
				auto const mask_all = masks_[level].const_arrays();
				auto const tau_all = temperature_derivative[level]->arrays();
				reduce_op.eval(*eliminated_temperature[level], IntVect(0), reduce_data,
					       [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int kk) noexcept -> Tuple {
						       auto const ea = ea_all[box_no];
						       auto const oa = oa_all[box_no];
						       auto const hc = hc_all[box_no];
						       auto const va = va_all[box_no];
						       auto const to = to_all[box_no];
						       auto const st = st_all[box_no];
						       auto const lag = lag_all[box_no];
						       auto const out = out_all[box_no];
						       auto const mask = mask_all[box_no];
						       auto const tau = with_derivative ? tau_all[box_no] : Array4<Real>{};
						       IntVect const c(AMREX_D_DECL(i, j, kk));
						       GpuArray<Real, 3> const lagged_flux{lag(c, 0), lag(c, 1), lag(c, 2)};
						       RMCellData const cell =
							   rm_cell_data(oa, hc, ea(c), rm_dot(rm_velocity(va, c), lagged_flux), to(c), st(c), c);
						       auto evaluate = [&](Real temperature, Real &slope) -> Real {
							       return rm_material_residual(p, inverse_dt, cell, temperature, slope);
						       };
						       auto g = [&](Real temperature) -> Real {
							       Real unused;
							       return evaluate(temperature, unused);
						       };
						       Real x = rm_positive(p, cell.old_temperature);
						       Real lo = x;
						       Real hi = x;
						       int expansions = 0;
						       Real g_lo = g(x);
						       Real g_hi = g_lo;
						       if (g_lo <= Real(0)) {
							       while (g_hi < Real(0) && expansions < 400) {
								       lo = hi;
								       g_lo = g_hi;
								       hi *= Real(1.25);
								       g_hi = g(hi);
								       ++expansions;
							       }
						       } else {
							       while (g_lo > Real(0) && expansions < 400) {
								       hi = lo;
								       g_hi = g_lo;
								       lo *= Real(0.8);
								       g_lo = g(lo);
								       ++expansions;
							       }
						       }
						       // No bracket, or a NaN (which fails both tests).
						       if (!(g_lo <= Real(0) && g_hi >= Real(0))) {
							       if (tau) {
								       tau(c, 0) = Real(0);
								       tau(c, 1) = Real(0);
							       }
							       return {0, mask(c) ? 0 : 1};
						       }
						       // After two or more expansions the old temperature
						       // lies outside the bracket: start from its nearer end.
						       if (x < lo || x > hi) {
							       x = -g_lo < g_hi ? lo : hi;
						       }
						       // Safeguarded Newton: take the Newton step only if it lands inside the
						       // bracket and is at most half the step before last; otherwise bisect, so
						       // the bracket at least halves every other iteration.  (dsigma_P/dT is a
						       // centred difference, which across a node of a tabulated opacity is not the
						       // slope on either side; unguarded, Newton then oscillates inside the
						       // bracket.)  Stop when g is at roundoff, or the bracket or the Newton step
						       // is below the tolerance.
						       int iterations = 0;
						       bool converged = lo == hi;
						       Real dx_old = hi - lo;
						       Real dx = dx_old;
						       while (!converged && iterations < maximum_iterations) {
							       ++iterations;
							       Real gp;
							       Real scale;
							       Real const gx = rm_material_residual(p, inverse_dt, cell, x, gp, scale);
							       if (gx == Real(0) || std::abs(gx) <= Real(16) * std::numeric_limits<Real>::epsilon() * scale) {
								       converged = true;
								       break;
							       }
							       if (gx < Real(0)) {
								       lo = x;
							       } else {
								       hi = x;
							       }
							       if (hi - lo <= tolerance * hi) {
								       x = Real(0.5) * (lo + hi);
								       converged = true;
								       break;
							       }
							       Real const step = gp > Real(0) ? -gx / gp : Real(0);
							       bool const newton = gp > Real(0) && x + step > lo && x + step < hi &&
										   std::abs(Real(2) * step) <= std::abs(dx_old);
							       dx_old = dx;
							       if (newton) {
								       dx = step;
								       x += step;
								       if (std::abs(step) <= tolerance * x) {
									       converged = true;
									       break;
								       }
							       } else {
								       dx = Real(0.5) * (hi - lo);
								       x = lo + dx;
							       }
						       }
						       out(c) = x;
						       if (tau) {
							       Real exact;
							       tau(c, 0) = rm_temperature_derivative(p, inverse_dt, cell, x, exact);
							       tau(c, 1) = exact;
						       }
						       // Covered cells are solved for the warm start, but
						       // do not enter the composite solution.
						       return {iterations, (converged || !mask(c)) ? 1 : 0};
					       });
			}
		}
		auto const values = reduce_data.value(reduce_op);
		int iterations = amrex::get<0>(values);
		int all_converged = amrex::get<1>(values);
		ParallelDescriptor::ReduceIntMax(iterations);
		ParallelDescriptor::ReduceIntMin(all_converged);
		counters.maximum_local_iterations = amrex::max(counters.maximum_local_iterations, iterations);
		return all_converged != 0;
	}

	// eliminate()'s dT/dE without the solve, for an eliminated_temperature
	// that is already T(E) for the E in `energy`.
	void eliminated_derivative()
	{
		BL_PROFILE("FLD::rm_eliminated_derivative");
		auto const p = physics;
		Real const inverse_dt = Real(1) / p.dt;
		for (int level = 0; level < levels(); ++level) {
			{
				auto const ea_all = energy[level]->const_arrays();
				auto const oa_all = opacity[level]->const_arrays();
				auto const hc_all = heat_capacity[level]->const_arrays();
				auto const va_all = velocity[level]->const_arrays();
				auto const to_all = old_temperature[level]->const_arrays();
				auto const st_all = source_temperature[level]->const_arrays();
				auto const lag_all = lagged_flux[level]->const_arrays();
				auto const x_all = eliminated_temperature[level]->const_arrays();
				auto const tau_all = temperature_derivative[level]->arrays();
				ParallelFor(*eliminated_temperature[level], [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int kk) noexcept {
					auto const ea = ea_all[box_no];
					auto const oa = oa_all[box_no];
					auto const hc = hc_all[box_no];
					auto const va = va_all[box_no];
					auto const to = to_all[box_no];
					auto const st = st_all[box_no];
					auto const lag = lag_all[box_no];
					auto const x = x_all[box_no];
					auto const tau = tau_all[box_no];
					IntVect const c(AMREX_D_DECL(i, j, kk));
					GpuArray<Real, 3> const lagged_flux{lag(c, 0), lag(c, 1), lag(c, 2)};
					RMCellData const cell = rm_cell_data(oa, hc, ea(c), rm_dot(rm_velocity(va, c), lagged_flux), to(c), st(c), c);
					Real exact;
					tau(c, 0) = rm_temperature_derivative(p, inverse_dt, cell, x(c), exact);
					tau(c, 1) = exact;
				});
			}
		}
	}

	// Scaled norm of the full (unlagged) coupled residual at (E, T).
	Real coupled_residual_norm(LevelData const &e, LevelData const &t)
	{
		load_state(e, t);
		return loaded_coupled_residual_norm(e, t);
	}

	// coupled_residual_norm with (e, t) already loaded.
	Real loaded_coupled_residual_norm(LevelData const &e, LevelData const &t)
	{
		evaluate_residual(WorkCoupling::Current);
		return evaluated_coupled_residual_norm(e, t);
	}

	// coupled_residual_norm with the residual at (e, t) already in
	// residual_energy and residual_temperature.
	Real evaluated_coupled_residual_norm(LevelData const &e, LevelData const &t)
	{
		Real const es = scale(e, options.energy_scale_floor);
		Real const ts = scale(t, options.temperature_scale_floor);
		return std::sqrt((composite_weighted_dot(residual_energy, residual_energy, hierarchy, masks_) / (es * es) +
				  composite_weighted_dot(residual_temperature, residual_temperature, hierarchy, masks_) / (ts * ts)) *
				 inverse_volume);
	}

	// R_E + C R_T, the residual of total energy conservation.
	void total_energy_residual(LevelData &output)
	{
		BL_PROFILE("FLD::total_energy_residual");
		for (int level = 0; level < levels(); ++level) {
			auto const re = residual_energy[level]->const_arrays();
			auto const rt = residual_temperature[level]->const_arrays();
			auto const hc = heat_capacity[level]->const_arrays();
			auto const out = output[level]->arrays();
			ParallelFor(*output[level], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
				out[b](i, j, k) = re[b](i, j, k) + hc[b](i, j, k) * rt[b](i, j, k);
			});
		}
	}

	// Linear solver setup with the current acoef and the loaded state's
	// face coefficients: the reaction-diffusion operator alone, without the
	// velocity terms.  Robin data are homogeneous: the solver only ever
	// solves for corrections.  With `preconditioner_only`, for the
	// Newton-Krylov preconditioner, whose GMRES does not use the solver's
	// matrix: MLMG then skips the assembly (see
	// MLABecLapAMG::setupPreconditioner).
	void setup_solver(bool preconditioner_only = false)
	{
		if (preconditioner_only) {
			solver.setupPreconditioner(coefficients(Real(1), true));
		} else {
			solver.setup(coefficients(Real(1), true));
		}
		record_setup(counters.summary, solver);
	}

	// ---- The assembled Jacobian of the reduced (nonlinear elimination)
	// residual R(E) = R_E + C R_T at T = T(E), with the work flux lagged.
	// R is linear in E at fixed T: with the limiter lagged, D depends on E
	// only through T, the enthalpy flux is E times a factor of T, and the
	// reaction terms cancel in R_E + C R_T.  Then
	// J = dR/dE + dR/dT dT/dE is
	//   (1 + C tau)/dt + d[2 sigma_P v.F_lag - (2 sigma_P - sigma_F) v.F0]/dT tau
	//   - div D grad (with the homogeneous Robin data)
	//   + div(upwind (a/E + da/dT tau)) [enthalpy advection]
	//   - (2 sigma_P - sigma_F) v.dF0 [work, through the current flux]
	//   + the T derivatives of the face coefficients D and Robin b in F0,
	// assembled into one composite matrix: the products of the Newton
	// linear solves are then matrix-vector products, not two residual
	// evaluations.  Exact apart from the advection, work and T-derivative
	// terms across coarse/fine faces, which the stencil couples to the
	// coarse cell (the residual averages the fine faces down).
	void assemble_jacobian()
	{
		BL_PROFILE("FLD::assemble_jacobian");
		if (jac_cell.empty()) {
			jac_cell = make_cell_data(hierarchy, 6, 1);
			jac_acoef = make_cell_data(hierarchy, 1, 0);
			jac_stencil = make_cell_data(hierarchy, 7, 0);
		}
		BL_PROFILE_VAR("FLD::assemble_jacobian::cells", cells_timer);
		// Per cell: tau = dT/dE, dD/dT of the cell coefficient, and d(a)/dT
		// of the enthalpy flux; and the diagonal.
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			Real const inverse_dt = Real(1) / p.dt;
			bool const moving = p.moving;
			for (MFIter mfi(*jac_acoef[level]); mfi.isValid(); ++mfi) {
				auto const el = limiter_source()[level]->const_array(mfi);
				auto const e = energy[level]->const_array(mfi);
				auto const t = temperature[level]->const_array(mfi);
				auto const o = opacity[level]->const_array(mfi);
				auto const hc = heat_capacity[level]->const_array(mfi);
				auto const va = velocity[level]->const_array(mfi);
				auto const tau = temperature_derivative[level]->const_array(mfi);
				auto const lag = lagged_flux[level]->const_array(mfi);
				auto const rb = robin_b[level]->const_array(mfi);
				auto const b = rm_faces(bcoef, level, mfi);
				auto const jc = jac_cell[level]->array(mfi);
				auto const ja = jac_acoef[level]->array(mfi);
				ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					IntVect const c(AMREX_D_DECL(i, j, k));
					Real const tc = t(c);
					Real const tauc = tau(c, 1);
					Real const h = rm_opacity_derivative_step * amrex::max(tc, p.temperature_floor);
					// The table lookups, shared: sigma_F(T +- h) and
					// sigma_P(T) with its derivative.  The work term uses
					// sigma_F without the floor, the diffusion with it.
					Real const sfp_c = rm_coupling_flux_opacity(p, o, c, tc + h);
					Real const sfm_c = rm_coupling_flux_opacity(p, o, c, tc - h);
					Real const sfp = rm_floored_opacity(sfp_c, p.opacity_floor);
					Real const sfm = rm_floored_opacity(sfm_c, p.opacity_floor);
					Real const dsf = (sfp_c - sfm_c) / (Real(2) * h);
					Real dsp;
					Real const sp = rm_planck(p, o, c, tc, dsp);
					// sigma_F(T) to second order, without another lookup
					Real const sf = Real(0.5) * (sfp_c + sfm_c);
					jc(c, 0) = tauc;
					jc(c, 1) = (rm_cell_diffusion_sigma(p, el, c, sfp) - rm_cell_diffusion_sigma(p, el, c, sfm)) / (Real(2) * h);
					Real const work_coefficient = Real(2) * sp - sf;
					jc(c, 5) = work_coefficient;
					Real diagonal = inverse_dt * (Real(1) + hc(c) * tauc);
					if (moving) {
						auto const v = rm_velocity(va, c);
						auto const ap = rm_enthalpy_flux_sigma(p, e, el, v, c, sfp);
						auto const am = rm_enthalpy_flux_sigma(p, e, el, v, c, sfm);
						for (int d = 0; d < 3; ++d) {
							jc(c, 2 + d) = (ap[d] - am[d]) / (Real(2) * h);
						}
						RMFaces const bf{b[0], b[1], b[2]};
						Real const work = rm_dot(v, rm_cell_flux(p, e, bf, rb, c));
						GpuArray<Real, 3> const lagged{lag(c, 0), lag(c, 1), lag(c, 2)};
						diagonal += (Real(2) * dsp * rm_dot(v, lagged) - (Real(2) * dsp - dsf) * work) * tauc;
					} else {
						for (int d = 0; d < 3; ++d) {
							jc(c, 2 + d) = Real(0);
						}
					}
					ja(c) = diagonal;
				});
			}
		}
		BL_PROFILE_VAR_STOP(cells_timer);
		BL_PROFILE_VAR("FLD::assemble_jacobian::fill_ghosts", fill_timer);
		fill_level_ghosts(jac_cell, hierarchy);
		BL_PROFILE_VAR_STOP(fill_timer);

		BL_PROFILE_VAR("FLD::assemble_jacobian::stencil", stencil_timer);
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			bool const moving = p.moving;
			for (MFIter mfi(*jac_stencil[level]); mfi.isValid(); ++mfi) {
				auto const e = energy[level]->const_array(mfi);
				auto const t = temperature[level]->const_array(mfi);
				auto const o = opacity[level]->const_array(mfi);
				auto const va = velocity[level]->const_array(mfi);
				auto const a = enthalpy_flux[level]->const_array(mfi);
				auto const dc = cell_diffusion[level]->const_array(mfi);
				auto const rb = robin_b[level]->const_array(mfi);
				auto const jc = jac_cell[level]->const_array(mfi);
				auto const b = rm_faces(bcoef, level, mfi);
				auto const stencil = jac_stencil[level]->array(mfi);
				ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					IntVect const c(AMREX_D_DECL(i, j, k));
					Real const tauc = jc(c, 0);
					// dD_f/dT_side tau_side on the face between l and r.
					auto const face_derivatives = [&](IntVect const &l, IntVect const &r, int d, Real &kl, Real &kr) {
						Real const dl = dc(l);
						Real const dr = dc(r);
						Real const sum2 = (dl + dr) * (dl + dr);
						kl = Real(2) * dr * dr / sum2 * jc(l, 1) * jc(l, 0);
						kr = Real(2) * dl * dl / sum2 * jc(r, 1) * jc(r, 0);
					};
					Real const work_coefficient = moving ? jc(c, 5) : Real(0);
					// Advected per unit E, with its T dependence.
					auto const alpha = [&](IntVect const &n, int d) {
						Real const w = e(n) > Real(0) ? a(n, d) / e(n) : Real(0);
						return w + jc(n, 2 + d) * jc(n, 0);
					};
					Real diagonal = Real(0);
					for (int d = 0; d < 3; ++d) {
						IntVect const s = IntVect::TheDimensionVector(d);
						Real const dx = p.dx[d];
						Real lo = Real(0);
						Real hi = Real(0);
						Real const wv = moving ? work_coefficient * va(c, d) : Real(0);
						for (int side = 0; side < 2; ++side) {
							// dF on this face = cl dE_l + cr dE_r (l the
							// lower cell); this cell is r on the low face.
							Real cl = Real(0);
							Real cr = Real(0);
							if (rm_is_boundary_face(p, c, d, side)) {
								int const face = 2 * d + side;
								if (p.boundary[face] != rm_robin) {
									continue;
								}
								// F = +-D (a E - incoming)/(rb + a h/2)
								IntVect const fc = side == 0 ? c : c + s;
								IntVect const g = side == 0 ? c - s : c + s;
								Real const D = b[d](fc);
								Real const ra = p.robin_a[face];
								Real const den = rb(g) + ra * Real(0.5) * dx;
								Real const drive = ra * e(c) - p.incoming[face];
								Real const dD = jc(c, 1);
								// Marshak b = 1/(6 sigma_F)
								Real const tc = t(c);
								Real const hh = rm_opacity_derivative_step * amrex::max(tc, p.temperature_floor);
								Real const sf = rm_flux_opacity(p, o, c, tc);
								Real const dsf =
								    (rm_flux_opacity(p, o, c, tc + hh) - rm_flux_opacity(p, o, c, tc - hh)) / (Real(2) * hh);
								Real const drb = sf > Real(0) ? -dsf / (Real(6) * sf * sf) : Real(0);
								Real const out_e = D * ra / den;
								Real const out_t = (dD * drive / den - D * drive * drb / (den * den)) * tauc;
								Real const sgn = side == 0 ? Real(-1) : Real(1);
								// div: +-(F_hi - F_lo)/dx; the E part is in
								// the ABec operator
								diagonal += out_t / dx;
								if (moving) {
									diagonal -= Real(0.5) * wv * sgn * (out_e + out_t);
								}
								continue;
							}
							IntVect const l = side == 0 ? c - s : c;
							IntVect const r = side == 0 ? c : c + s;
							Real const D = b[d](r);
							Real const gradient = (e(r) - e(l)) / dx;
							Real kl;
							Real kr;
							face_derivatives(l, r, d, kl, kr);
							// T part of dF: -gradient (kl dE_l + kr dE_r)
							Real const tl_coef = -gradient * kl;
							Real const tr_coef = -gradient * kr;
							Real const sdiv = side == 1 ? Real(1) : Real(-1);
							// work through dF = (D/dx + tl) dE_l + (-D/dx + tr) dE_r
							cl = D / dx + tl_coef;
							cr = -D / dx + tr_coef;
							Real const div_l = sdiv * tl_coef / dx;
							Real const div_r = sdiv * tr_coef / dx;
							Real const work_l = moving ? -Real(0.5) * wv * cl : Real(0);
							Real const work_r = moving ? -Real(0.5) * wv * cr : Real(0);
							if (side == 1) {
								diagonal += div_l + work_l;
								hi += div_r + work_r;
							} else {
								lo += div_l + work_l;
								diagonal += div_r + work_r;
							}
						}
						if (moving) {
							// Upwind enthalpy advection: (F_hi - F_lo)/dx.
							bool const boundary_lo = rm_is_boundary_face(p, c, d, 0);
							bool const boundary_hi = rm_is_boundary_face(p, c, d, 1);
							Real const v_lo = rm_face_velocity(va, c, d);
							Real const v_hi = rm_face_velocity(va, c + s, d);
							if (v_hi >= Real(0)) {
								diagonal += alpha(c, d) / dx;
							} else if (boundary_hi) {
								diagonal += alpha(c + s, d) / dx;
							} else {
								hi += alpha(c + s, d) / dx;
							}
							if (v_lo < Real(0)) {
								diagonal -= alpha(c, d) / dx;
							} else if (boundary_lo) {
								diagonal -= alpha(c - s, d) / dx;
							} else {
								lo -= alpha(c - s, d) / dx;
							}
						}
						stencil(c, 2 * d) = lo;
						stencil(c, 2 * d + 1) = hi;
					}
					stencil(c, 6) = diagonal;
				});
			}
		}
		BL_PROFILE_VAR_STOP(stencil_timer);
		ABecCoefficients c = coefficients(Real(1), true);
		c.acoef = get_level_const_ptrs(jac_acoef);
		// With a field-based (MLMG, FAC) preconditioner the solver's operator holds no matrix
		// that the preconditioner uses: assemble J there (the solver's own
		// linear solves re-assemble before they solve); otherwise in an
		// operator of its own.
		if (is_field_based(solver.preconditioner())) {
			jacobian_operator = &op;
		} else {
			if (!jac_op) {
				jac_op = std::make_unique<CompositeABecOperator>(hierarchy.geom, hierarchy.grids, hierarchy.dmap);
			}
			jacobian_operator = jac_op.get();
		}
		jacobian_operator->assemble(c, get_level_const_ptrs(jac_stencil), false);
	}

	// J v with the assembled Jacobian; zero on covered cells, like R.
	void jacobian_action(LevelData &output, LevelData const &v) const
	{
		BL_PROFILE("FLD::jacobian_action");
		// Only the uncovered cells are written; the covered ones are zeroed below.
		jacobian_operator->apply(get_level_ptrs(output), get_level_const_ptrs(v), false);
		for (int level = 0; level < levels(); ++level) {
			auto const out = output[level]->arrays();
			auto const mask = masks_[level].const_arrays();
			ParallelFor(*output[level], [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				if (!mask[bx](i, j, k)) {
					out[bx](i, j, k) = Real(0);
				}
			});
		}
	}

	bool attempt_step(RadiationMaterialState &state, bool allow_failure, int &step_nonlinear);

	// Diagnostic (CPU builds): the uncovered cells with the largest scaled
	// residuals at `state`, with their data.
	void report_residual_peaks(RadiationMaterialState const &state)
	{
		load_state(state.energy, state.temperature);
		evaluate_residual(WorkCoupling::Current);
		auto const peak = report_loaded_peaks("failed attempt");
		// The global peak cell, on every rank.
		Real global = peak.value;
		ParallelDescriptor::ReduceRealMax(global);
		bool const mine = peak.level >= 0 && peak.value == global;
		int where[4] = {mine ? peak.level : -1, mine ? peak.cell[0] : -1, mine ? peak.cell[1] : -1, mine ? peak.cell[2] : -1};
		ParallelDescriptor::ReduceIntMax(where, 4);
		if (where[0] >= 0) {
			scan_cell_residual(state.energy, where[0], IntVect(AMREX_D_DECL(where[1], where[2], where[3])));
		}
	}

	// Diagnostic: the reduced residual R = R_E + C R_T (T = T(E), the work
	// flux lagged, as Newton sees it) of one cell as a function of that
	// cell's E, with every other cell's E held fixed: a wide logarithmic scan
	// over [E/2, 2E] and a fine one over E (1 +- 2%).  If R has no zero in the
	// cell, the cell has no solution at fixed neighbors (a fold), which
	// Newton cannot converge to.  Collective: every rank must call it.
	void scan_cell_residual(LevelData const &e0, int level, IntVect const &c)
	{
		int constexpr nw = 41;
		int constexpr nf = 21;
		int constexpr ns = nw + nf;
		LevelData trial = clone_level_data(e0);
		LevelData r = make_cell_data(hierarchy, 1, 0);
		Vector<Real> factors(ns);
		Vector<Real> values(ns, Real(0));
		Vector<Real> temperatures(ns, Real(0));
		for (int k = 0; k < ns; ++k) {
			factors[k] = k < nw ? Real(0.5) * std::pow(Real(4), Real(k) / Real(nw - 1)) : Real(0.98) + Real(0.04) * Real(k - nw) / Real(nf - 1);
		}
		Real e_cell = Real(0);
		bool owner = false;
		for (int k = 0; k < ns; ++k) {
			copy_level_data(trial, e0);
			Real const factor = factors[k];
			for (MFIter mfi(*trial[level]); mfi.isValid(); ++mfi) {
				if (!mfi.validbox().contains(c)) {
					continue;
				}
				owner = true;
				auto const t = trial[level]->array(mfi);
				amrex::single_task([=] AMREX_GPU_DEVICE() noexcept { t(c) *= factor; });
			}
			if (!eliminate(trial, false)) {
				values[k] = std::numeric_limits<Real>::quiet_NaN();
				continue;
			}
			load_loaded_energy(eliminated_temperature);
			evaluate_residual(WorkCoupling::Lagged);
			total_energy_residual(r);
			if (owner) {
				values[k] = get_cell_data(*r[level], c)[0] * physics.dt;
				temperatures[k] = get_cell_data(*eliminated_temperature[level], c)[0];
				if (k == 0) {
					e_cell = get_cell_data(*e0[level], c)[0];
				}
			}
		}
		if (!owner) {
			return;
		}
		amrex::AllPrint out;
		out << std::setprecision(5) << "  cell residual scan, level " << level << " cell " << c << ", E=" << e_cell << ": dt R(f E) at fixed neighbors";
		for (int part = 0; part < 2; ++part) {
			int const begin = part == 0 ? 0 : nw;
			int const end = part == 0 ? nw : ns;
			out << (part == 0 ? "\n    wide, sign changes in" : "\n    fine, sign changes in");
			Real smallest = std::numeric_limits<Real>::max();
			for (int k = begin; k < end; ++k) {
				smallest = amrex::min(smallest, std::abs(values[k]));
				if (k > begin && (values[k - 1] < Real(0)) != (values[k] < Real(0))) {
					out << " [" << factors[k - 1] << "," << factors[k] << "]";
				}
			}
			out << ", min |dt R|=" << smallest << ":";
			for (int k = begin; k < end; ++k) {
				out << " " << factors[k] << ":" << values[k] << "(T=" << temperatures[k] << ")";
			}
		}
		out << '\n';
	}

	// The cells of the largest dt |R_E|/scale and dt |R_T|/scale of the
	// loaded state and its last evaluated residual, with their neighbors,
	// face coefficients, and the flux limiter's E.  A diagnostic: it copies
	// the fields to the host.
	struct LoadedPeak {
		Real value = Real(-1);
		int level = -1;
		IntVect cell;
	};
	// Returns this rank's peak of dt |R_E|/scale.
	LoadedPeak report_loaded_peaks(char const *label, std::vector<std::pair<std::string, LevelData const *>> const &extras = {})
	{
		auto const host = [](MultiFab const &mf) {
			auto h =
			    std::make_unique<MultiFab>(mf.boxArray(), mf.DistributionMap(), mf.nComp(), mf.nGrowVect(), MFInfo().SetArena(The_Pinned_Arena()));
			amrex::Copy(*h, mf, 0, 0, mf.nComp(), mf.nGrowVect());
			Gpu::streamSynchronize();
			return h;
		};
		Real const es = scale(energy, options.energy_scale_floor);
		Real const ts = scale(temperature, options.temperature_scale_floor);
		Real const dt = physics.dt;
		struct Peak {
			Real value = -1;
			int level = -1;
			IntVect cell;
		};
		Peak peaks[2];
		for (int level = 0; level < levels(); ++level) {
			auto const hre = host(*residual_energy[level]);
			auto const hrt = host(*residual_temperature[level]);
			iMultiFab hmask(masks_[level].boxArray(), masks_[level].DistributionMap(), 1, 0, MFInfo().SetArena(The_Pinned_Arena()));
			amrex::Copy(hmask, masks_[level], 0, 0, 1, 0);
			Gpu::streamSynchronize();
			for (MFIter mfi(*hre); mfi.isValid(); ++mfi) {
				auto const re = hre->const_array(mfi);
				auto const rt = hrt->const_array(mfi);
				auto const mask = hmask.const_array(mfi);
				amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
					IntVect const c(AMREX_D_DECL(i, j, k));
					if (!mask(c)) {
						return;
					}
					Real const values[2] = {std::abs(re(c)) * dt / es, std::abs(rt(c)) * dt / ts};
					for (int f = 0; f < 2; ++f) {
						if (values[f] > peaks[f].value) {
							peaks[f] = {values[f], level, c};
						}
					}
				});
			}
		}
		for (int field = 0; field < 2; ++field) {
			Peak const &peak = peaks[field];
			if (peak.level < 0) {
				continue;
			}
			int const level = peak.level;
			auto const p = level_physics(level);
			auto const he = host(*energy[level]);
			auto const ht = host(*temperature[level]);
			auto const ho = host(*opacity[level]);
			auto const hhc = host(*heat_capacity[level]);
			auto const hv = host(*velocity[level]);
			auto const hre = host(*residual_energy[level]);
			auto const hrt = host(*residual_temperature[level]);
			auto const hl = host(*limiter_source()[level]);
			auto const hdc = host(*cell_diffusion[level]);
			std::unique_ptr<MultiFab> hbc[3];
			for (int d = 0; d < 3; ++d) {
				hbc[d] = host(*bcoef[level][d]);
			}
			auto const htau = host(*temperature_derivative[level]);
			Vector<std::unique_ptr<MultiFab>> hextras;
			for (auto const &extra : extras) {
				hextras.push_back(host(*(*extra.second)[level]));
			}
			for (MFIter mfi(*hre); mfi.isValid(); ++mfi) {
				if (!mfi.validbox().contains(peak.cell)) {
					continue;
				}
				IntVect const c = peak.cell;
				auto const e = he->const_array(mfi);
				auto const t = ht->const_array(mfi);
				auto const o = ho->const_array(mfi);
				auto const hc = hhc->const_array(mfi);
				auto const va = hv->const_array(mfi);
				auto const re = hre->const_array(mfi);
				auto const rt = hrt->const_array(mfi);
				auto const el = hl->const_array(mfi);
				auto const dc = hdc->const_array(mfi);
				// The opacity model may only be callable on the device.
				Gpu::Buffer<Real> opacities({Real(0), Real(0), Real(0)});
				Real *const op = opacities.data();
				auto const od = opacity[level]->const_array(mfi);
				auto const td = temperature[level]->const_array(mfi);
				amrex::single_task([=] AMREX_GPU_DEVICE() noexcept {
					Real ds;
					op[0] = rm_planck(p, od, c, td(c), ds);
					op[1] = ds;
					op[2] = rm_flux_opacity(p, od, c, td(c));
				});
				Real const *const ho3 = opacities.copyToHost();
				Real const sp = ho3[0];
				Real const dsigma = ho3[1];
				Real const sf = ho3[2];
				amrex::AllPrint out;
				out << std::setprecision(6) << "  " << label << " peak dt*|R_" << (field == 0 ? "E" : "T") << "|/scale=" << peak.value
				    << " level " << level << " cell " << c << ": E=" << e(c) << " T=" << t(c)
				    << " T_rad=" << std::pow(amrex::max(e(c), Real(0)), Real(0.25)) << " param0=" << o(c, 0) << " sigma_P=" << sp
				    << " dsigma_P/dT=" << dsigma << " sigma_F=" << sf << " C=" << hc(c)
				    << " |v|=" << std::sqrt(va(c, 0) * va(c, 0) + va(c, 1) * va(c, 1) + va(c, 2) * va(c, 2)) << " R_E*dt=" << re(c) * dt
				    << " R_T*dt=" << rt(c) * dt << " dx=" << p.dx[0] << " dt=" << dt << '\n';
				{
					auto const ta = htau->const_array(mfi);
					out << "    dT/dE (preconditioner, exact)=" << ta(c, 0) << " " << ta(c, 1);
					for (std::size_t x = 0; x < extras.size(); ++x) {
						out << ", " << extras[x].first << "=" << hextras[x]->const_array(mfi)(c);
					}
					out << '\n';
				}
				out << "    cell D=" << dc(c) << ", limiter E=" << el(c) << ", limiter E neighbors (x-,x+,y-,y+,z-,z+):";
				for (int d = 0; d < 3; ++d) {
					IntVect const sh = IntVect::TheDimensionVector(d);
					out << " " << el(c - sh) << " " << el(c + sh);
				}
				out << "\n    E neighbors (x-,x+,y-,y+,z-,z+):";
				for (int d = 0; d < 3; ++d) {
					IntVect const sh = IntVect::TheDimensionVector(d);
					out << " " << e(c - sh) << " " << e(c + sh);
				}
				out << "\n    T neighbors (x-,x+,y-,y+,z-,z+):";
				for (int d = 0; d < 3; ++d) {
					IntVect const sh = IntVect::TheDimensionVector(d);
					out << " " << t(c - sh) << " " << t(c + sh);
				}
				out << "\n    D faces (x-,x+,y-,y+,z-,z+):";
				for (int d = 0; d < 3; ++d) {
					IntVect const sh = IntVect::TheDimensionVector(d);
					auto const b = hbc[d]->const_array(mfi);
					out << " " << b(c) << " " << b(c + sh);
				}
				out << '\n';
			}
		}
		return {peaks[0].value, peaks[0].level, peaks[0].cell};
	}
	[[nodiscard]] bool predictors(RadiationMaterialState &state);
	bool advance(RadiationMaterialState &state, Real dt);
};

namespace rm_detail
{

// Newton candidate x exp(s dx/x), which keeps E positive across many
// decades.  A cell whose s dx/x is below -rm_maximum_decrease_exponent is
// set to zero, which makes the candidate inadmissible, so that the line
// search shortens the step: dx < -x means the linear model has E change
// sign, and taking exp(s dx/x) of a large such exponent (it was clipped at
// -50) collapsed E in a cell by up to 22 decades in one iteration, which
// later iterations had to undo.  The bound limits the decrease to a factor
// of 100 per iteration, as the fraction-to-boundary rule of interior-point
// methods (x + s dx >= 0.01 x) would; +50 only guards against overflow.
inline constexpr Real rm_maximum_decrease_exponent = Real(4.605170185988091); // ln 100
inline void rm_update(LevelData &candidate, LevelData const &state, LevelData const &correction, Real step_length)
{
	for (int level = 0; level < static_cast<int>(candidate.size()); ++level) {
		{
			auto const next_all = candidate[level]->arrays();
			auto const x_all = state[level]->const_arrays();
			auto const dx_all = correction[level]->const_arrays();
			ParallelFor(*candidate[level], [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
				auto const next = next_all[box_no];
				auto const x = x_all[box_no];
				auto const dx = dx_all[box_no];
				Real const exponent = step_length * dx(i, j, k) / amrex::max(x(i, j, k), Real(1.e-30));
				next(i, j, k) = exponent < -rm_maximum_decrease_exponent ? Real(0) : x(i, j, k) * std::exp(amrex::min(Real(50), exponent));
			});
		}
	}
}

// Whether every uncovered valid cell on this rank is finite and positive.
// NaN and infinity fail both comparisons.  Callers combine the ranks with
// rm_all_ranks.
inline bool rm_locally_admissible(LevelData const &field, Vector<iMultiFab> const &masks)
{
	Real const upper_bound = std::numeric_limits<Real>::max();
	ReduceOps<ReduceOpMin> reduce_op;
	ReduceData<int> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	for (int level = 0; level < static_cast<int>(field.size()); ++level) {
		{
			auto const array_all = field[level]->const_arrays();
			auto const mask_all = masks[level].const_arrays();
			reduce_op.eval(*field[level], IntVect(0), reduce_data, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept -> Tuple {
				auto const array = array_all[box_no];
				auto const mask = mask_all[box_no];
				Real const value = array(i, j, k);
				bool const admissible = value > Real(0) && value < upper_bound;
				return {(!mask(i, j, k) || admissible) ? 1 : 0};
			});
		}
	}
	return amrex::get<0>(reduce_data.value(reduce_op)) != 0;
}

inline bool rm_all_ranks(bool local)
{
	int result = local ? 1 : 0;
	ParallelDescriptor::ReduceIntMin(result);
	return result != 0;
}

// max(|E' - E| / E scale, |T' - T| / T scale) over uncovered valid cells,
// each scale the field's maximum (at least `floor`) as in Impl::scale, in
// one pass and one reduction.
inline Real rm_scaled_change(LevelData const &next_energy, LevelData const &energy, Real energy_floor, LevelData const &next_temperature,
			     LevelData const &temperature, Real temperature_floor, Vector<iMultiFab> const &masks)
{
	AMREX_ALWAYS_ASSERT(energy.size() == masks.size() && next_energy.size() == masks.size() && temperature.size() == masks.size() &&
			    next_temperature.size() == masks.size());
	ReduceOps<ReduceOpMax, ReduceOpMax, ReduceOpMax, ReduceOpMax> reduce_op;
	ReduceData<Real, Real, Real, Real> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	Real const low = std::numeric_limits<Real>::lowest();
	for (int level = 0; level < static_cast<int>(masks.size()); ++level) {
		{
			auto const en_all = next_energy[level]->const_arrays();
			auto const e_all = energy[level]->const_arrays();
			auto const tn_all = next_temperature[level]->const_arrays();
			auto const t_all = temperature[level]->const_arrays();
			auto const mask_all = masks[level].const_arrays();
			reduce_op.eval(*energy[level], IntVect(0), reduce_data, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept -> Tuple {
				auto const en = en_all[box_no];
				auto const e = e_all[box_no];
				auto const tn = tn_all[box_no];
				auto const t = t_all[box_no];
				auto const mask = mask_all[box_no];
				if (!mask(i, j, k)) {
					return {Real(0), low, Real(0), low};
				}
				return {amrex::Math::abs(en(i, j, k) - e(i, j, k)), e(i, j, k), amrex::Math::abs(tn(i, j, k) - t(i, j, k)), t(i, j, k)};
			});
		}
	}
	auto const values = reduce_data.value(reduce_op);
	Real result[4] = {amrex::get<0>(values), amrex::get<1>(values), amrex::get<2>(values), amrex::get<3>(values)};
	ParallelDescriptor::ReduceRealMax(result, 4);
	return amrex::max(result[0] / amrex::max(result[1], energy_floor), result[2] / amrex::max(result[3], temperature_floor));
}

// Sum local dot products over ranks in one reduction, then divide by the
// norm scale.
inline void rm_reduce_dots(Vector<Real> &dots, Real scale_squared)
{
	if (!dots.empty()) {
		ParallelDescriptor::ReduceRealSum(dots.data(), static_cast<int>(dots.size()));
	}
	for (Real &value : dots) {
		value /= scale_squared;
	}
}

inline void rm_scale(LevelData &field, Real a)
{
	for (auto &level : field) {
		level->mult(a, 0, 1, 0);
	}
}

template <class Opacity> using RMImpl = typename BasicRadiationMaterialSolver<Opacity>::Impl;

// The vector space NewtonKrylovSolver and GMRES work in: E, weighted by
// 1/scale^2 in the norm (the scale set by the problem).  Each norm, dot
// product, and change takes one reduction.
template <class Opacity> class RMEnergySpace
{
      public:
	using State = LevelData;
	using RT = Real;

	State makeVecRHS() const { return make_cell_data(m_impl.hierarchy, 1, 0); }
	State makeVecLHS() const { return make_cell_data(m_impl.hierarchy, 1, 1); }
	State clone(State const &x) const { return clone_level_data(x); }

	void assign(State &lhs, State const &rhs) const { copy_level_data(lhs, rhs); }
	void increment(State &lhs, State const &rhs, Real a) const { saxpy_level_data(lhs, a, rhs); }
	void linComb(State &lhs, Real a, State const &x, Real b, State const &y) const { lincomb_level_data(lhs, a, x, b, y); }
	void scale(State &x, Real a) const { rm_scale(x, a); }
	void setToZero(State &x) const { set_level_data(x, Real(0)); }

	Real dotProduct(State const &lhs, State const &rhs) const { return norm2FromSquares(global_dot(lhs, rhs)); }
	// All of a GMRES orthogonalization's dot products in one reduction.
	void dotProducts(State const &lhs, Vector<State const *> const &basis, Vector<Real> &result) const
	{
		result.assign(basis.size(), Real(0));
		Vector<Real> dots;
		composite_weighted_dots(lhs, basis, m_impl.hierarchy, m_impl.masks_, dots);
		for (std::size_t j = 0; j < basis.size(); ++j) {
			result[j] += m_impl.inverse_volume * dots[j];
		}
		rm_reduce_dots(result, m_scale * m_scale);
	}
	Real norm2(State const &x) const { return std::sqrt(amrex::max(dotProduct(x, x), Real(0))); }
	// The unweighted global sum of squares.
	Real norm2Data(State const &x) const { return global_dot(x, x); }
	Real norm2FromData(Real sum) const { return std::sqrt(amrex::max(norm2FromSquares(sum), Real(0))); }

	void fill_candidate(State &candidate, State const &state, State const &correction, Real step_length) const
	{
		rm_update(candidate, state, correction, step_length);
		average_down_hierarchy(candidate, m_impl.hierarchy);
	}
	bool admissible(State const &state) const { return rm_all_ranks(rm_locally_admissible(state, m_impl.masks_)); }
	// Measured against the norm scale, like the residual (see
	// Impl::predictors).
	Real relative_change(State const &lhs, State const &rhs) const
	{
		Real change = composite_maximum_difference(lhs, rhs, m_impl.masks_, true);
		ParallelDescriptor::ReduceRealMax(change);
		return change / m_scale;
	}

      protected:
	explicit RMEnergySpace(RMImpl<Opacity> &impl) : m_impl(impl) {}

	RMImpl<Opacity> &m_impl;
	Real m_scale = Real(1);

      private:
	Real global_dot(State const &lhs, State const &rhs) const
	{
		Real dot = composite_weighted_dot(lhs, rhs, m_impl.hierarchy, m_impl.masks_, true) * m_impl.inverse_volume;
		ParallelDescriptor::ReduceRealSum(dot);
		return dot;
	}
	Real norm2FromSquares(Real sum) const { return sum / (m_scale * m_scale); }
};

// Nonlinear elimination: Newton-Krylov on R(E) = R_E + C R_T with T = T(E)
// (the work term's flux lagged), preconditioned by one multigrid cycle of
// (1 + C dT/dE)/dt - div D grad.  Advection and work terms are left out of
// the preconditioner.  The reaction coefficient is at least 1/(2 dt): just
// below g_T = -sigma, 1 + tau approaches zero and the multigrid row becomes
// nearly singular.
template <class Opacity> class ReducedProblem : public RMEnergySpace<Opacity>
{
	using Base = RMEnergySpace<Opacity>;
	using Base::m_impl;
	using Base::m_scale;

      public:
	using State = LevelData;

	// The norm scale is set from the initial state, because the Newton
	// solver checks the initial residual before the first prepare().
	ReducedProblem(RMImpl<Opacity> &impl, State const &initial) : Base(impl) { m_scale = impl.scale(initial, impl.options.energy_scale_floor); }

	// True when the work fields still hold the last residual(), and it
	// was at `e`: T(E) is in eliminated_temperature, (E, T(E)) is loaded,
	// and the lagged residual is in residual_energy/residual_temperature.
	// Only the generation is checked: callers pass the state of the last
	// residual() (NewtonKrylovSolver's contract), and comparing the data
	// would cost a global reduction per Newton step.  Debug builds check it.
	[[nodiscard]] bool evaluated_at([[maybe_unused]] State const &e) const
	{
		if (m_evaluated != m_impl.generation) {
			return false;
		}
		AMREX_ASSERT(composite_maximum_difference(e, m_impl.energy, m_impl.masks_) == Real(0));
		return true;
	}

	// NewtonKrylovSolver calls this right after residual(e), so only dT/dE
	// is normally left to compute; any other call order falls back to a
	// fresh solve.
	bool prepare(State const &e)
	{
		if (!evaluated_at(e)) {
			return prepare_unsolved(e);
		}
		BL_PROFILE("FLD::rm_reduced_prepare");
		m_scale = m_impl.scale(e, m_impl.options.energy_scale_floor);
		m_impl.eliminated_derivative();
		setup_preconditioner();
		m_impl.assemble_jacobian();
		return true;
	}

	// prepare() for an E whose T(E) has not been evaluated.  Fails, leaving
	// the preconditioner unset, if a cell-local solve fails: tau is then
	// not written in those cells.
	bool prepare_unsolved(State const &e)
	{
		BL_PROFILE("FLD::rm_reduced_prepare");
		m_scale = m_impl.scale(e, m_impl.options.energy_scale_floor);
		if (!m_impl.eliminate(e, true)) {
			return false;
		}
		m_impl.load_loaded_energy(m_impl.eliminated_temperature);
		setup_preconditioner();
		m_impl.assemble_jacobian();
		return true;
	}

	// R(E) is undefined where the cell-local solves fail: the residual is
	// then NaN, which the line search rejects.
	void residual(State const &e, State &output)
	{
		m_evaluated = -1;
		if (!m_impl.eliminate(e, false)) {
			set_level_data(output, std::numeric_limits<Real>::quiet_NaN());
			return;
		}
		m_impl.load_loaded_energy(m_impl.eliminated_temperature);
		m_impl.evaluate_residual(WorkCoupling::Lagged);
		m_evaluated = m_impl.generation;
		m_impl.total_energy_residual(output);
	}

	// Cell-local nonlinear preconditioning: nonlinear red-black
	// Gauss-Seidel on R(E).  R of a cell depends on E only there and in its
	// six face neighbours (through T(E), D, the face coefficients, the
	// advection and work fluxes), so the cells of one colour (i + j + k
	// even or odd) are independent while the other colour is held fixed:
	// all of them solve their own equation R_c(E_c) = 0 at once, each
	// "evaluation" being one evaluation of the whole residual.  Only the
	// cells whose dt |R_c|/scale is at least cell_solve_threshold times the
	// largest at the start of the sweep are solved (nonlinear elimination of
	// the components that hold Newton back, as in Cai and Li 2011, SIAM J.
	// Sci. Comput. 33, 746): a sweep over all cells, a step of nonlinear
	// Gauss-Seidel on a stiff diffusion problem, raises the residual norm.
	// Each solved cell
	// brackets its root, stepping E by factors of 2 against the sign of R,
	// then narrows the bracket by Illinois regula falsi in log E, until
	// dt |R_c|/scale falls below max(0.1 tol, 1e-3 of its initial value) or
	// cell_solve_iterations evaluations pass; it keeps the E of the
	// smallest |R_c| it has seen.  Across coarse/fine interfaces the colours
	// are coupled weakly, and the sweep is only approximately Gauss-Seidel
	// there.  This
	// carries cells across stretches where R_c falls with E_c (as across
	// dust sublimation), where Newton's linearization points the wrong way.
	// False if a residual evaluation fails (a cell-local material solve).
	// (Public: CUDA device lambdas cannot be in private member functions.)
	bool nonlinear_precondition(State &e)
	{
		BL_PROFILE("FLD::rm_cell_local_sweep");
		int constexpr xa_c = 0;
		int constexpr ra_c = 1;
		int constexpr xb_c = 2;
		int constexpr rb_c = 3;
		int constexpr x_c = 4;
		int constexpr best_c = 5;
		int constexpr best_r_c = 6;
		int constexpr status_c = 7; // 0 done or left alone, 1 bracketing, 2 narrowing
		int constexpr side_c = 8;   // the bracket end replaced last: -1 none, 0 a, 1 b
		int constexpr tol_c = 9;
		int constexpr x0_c = 10; // E at the start
		int constexpr n_work = 11;
		auto &impl = m_impl;
		int const maximum_iterations = impl.options.cell_solve_iterations;
		Real const dt = impl.physics.dt;
		Real const scale = impl.scale(e, impl.options.energy_scale_floor);
		Real const tolerance = Real(0.1) * impl.options.nonlinear_tolerance;
		Real cutoff = tolerance;
		State r = this->makeVecRHS();
		LevelData work = make_cell_data(impl.hierarchy, n_work, 0);
		set_level_data(work, Real(0));
		int evaluations = 0;
		int started[2] = {0, 0};
		int unconverged[2] = {0, 0};
		Real largest_move = Real(0); // max |ln(E/E_start)| of the solved cells
		for (int colour = 0; colour < 2; ++colour) {
			for (int iteration = 0;; ++iteration) {
				if (iteration > 0) {
					for (int level = 0; level < impl.levels(); ++level) {
						auto const ea = e[level]->arrays();
						auto const wa = work[level]->const_arrays();
						ParallelFor(*work[level], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
							if (((i + j + k) % 2 + 2) % 2 == colour && wa[b](i, j, k, status_c) > Real(0)) {
								ea[b](i, j, k) = wa[b](i, j, k, x_c);
							}
						});
					}
				}
				residual(e, r);
				++evaluations;
				bool const first = iteration == 0;
				if (first && colour == 0) {
					// The selection threshold, from the residual at the start.
					ReduceOps<ReduceOpMax> max_op;
					ReduceData<Real> max_data(max_op);
					using MaxTuple = typename decltype(max_data)::Type;
					for (int level = 0; level < impl.levels(); ++level) {
						auto const ra = r[level]->const_arrays();
						auto const mask = impl.masks_[level].const_arrays();
						max_op.eval(*r[level], IntVect(0), max_data,
							    [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> MaxTuple {
								    return {mask[b](i, j, k) ? std::abs(ra[b](i, j, k)) : Real(0)};
							    });
					}
					Real largest = amrex::get<0>(max_data.value(max_op));
					ParallelDescriptor::ReduceRealMax(largest);
					cutoff = amrex::max(tolerance, impl.options.cell_solve_threshold * dt * largest / scale);
				}
				Real const selected = cutoff;
				ReduceOps<ReduceOpSum, ReduceOpSum> reduce_op;
				ReduceData<int, int> reduce_data(reduce_op);
				using Tuple = typename decltype(reduce_data)::Type;
				for (int level = 0; level < impl.levels(); ++level) {
					auto const ea = e[level]->const_arrays();
					auto const ra = r[level]->const_arrays();
					auto const wa = work[level]->arrays();
					auto const mask = impl.masks_[level].const_arrays();
					reduce_op.eval(*work[level], IntVect(0), reduce_data,
						       [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Tuple {
							       if (((i + j + k) % 2 + 2) % 2 != colour || !mask[b](i, j, k)) {
								       return {0, 0};
							       }
							       auto const w = wa[b];
							       Real const res = ra[b](i, j, k);
							       if (!std::isfinite(res)) {
								       return {0, 1};
							       }
							       Real const size = dt * std::abs(res) / scale;
							       if (first) {
								       Real const x = ea[b](i, j, k);
								       w(i, j, k, x0_c) = x;
								       w(i, j, k, best_c) = x;
								       w(i, j, k, best_r_c) = std::abs(res);
								       w(i, j, k, tol_c) = amrex::max(tolerance, Real(1.e-3) * size);
								       if (size < selected || !(x > Real(0))) {
									       w(i, j, k, status_c) = Real(0);
									       return {0, 0};
								       }
								       w(i, j, k, xa_c) = x;
								       w(i, j, k, ra_c) = res;
								       w(i, j, k, x_c) = res > Real(0) ? Real(0.5) * x : Real(2) * x;
								       w(i, j, k, status_c) = Real(1);
								       w(i, j, k, side_c) = Real(-1);
								       return {1, 0};
							       }
							       Real const status = w(i, j, k, status_c);
							       if (status == Real(0)) {
								       return {0, 0};
							       }
							       Real const x = w(i, j, k, x_c);
							       if (std::abs(res) < w(i, j, k, best_r_c)) {
								       w(i, j, k, best_c) = x;
								       w(i, j, k, best_r_c) = std::abs(res);
							       }
							       if (size <= w(i, j, k, tol_c)) {
								       w(i, j, k, status_c) = Real(0);
								       return {0, 0};
							       }
							       Real xa = w(i, j, k, xa_c);
							       Real fa = w(i, j, k, ra_c);
							       bool const same_as_a = (res > Real(0)) == (fa > Real(0));
							       if (status == Real(1)) {
								       if (same_as_a) {
									       // Still on the same side: step on.
									       w(i, j, k, xa_c) = x;
									       w(i, j, k, ra_c) = res;
									       w(i, j, k, x_c) = res > Real(0) ? Real(0.5) * x : Real(2) * x;
									       return {1, 0};
								       }
								       w(i, j, k, xb_c) = x;
								       w(i, j, k, rb_c) = res;
								       w(i, j, k, status_c) = Real(2);
							       } else {
								       Real xb = w(i, j, k, xb_c);
								       Real fb = w(i, j, k, rb_c);
								       int const side = static_cast<int>(w(i, j, k, side_c));
								       // Illinois: halve the residual of an end kept twice in a row.
								       if (same_as_a) {
									       xa = x;
									       fa = res;
									       if (side == 0) {
										       fb *= Real(0.5);
									       }
									       w(i, j, k, side_c) = Real(0);
								       } else {
									       xb = x;
									       fb = res;
									       if (side == 1) {
										       fa *= Real(0.5);
									       }
									       w(i, j, k, side_c) = Real(1);
								       }
								       w(i, j, k, xa_c) = xa;
								       w(i, j, k, ra_c) = fa;
								       w(i, j, k, xb_c) = xb;
								       w(i, j, k, rb_c) = fb;
							       }
							       Real const la = std::log(w(i, j, k, xa_c));
							       Real const lb = std::log(w(i, j, k, xb_c));
							       Real const ga = w(i, j, k, ra_c);
							       Real const gb = w(i, j, k, rb_c);
							       if (std::abs(lb - la) <= Real(1.e-12)) {
								       w(i, j, k, status_c) = Real(0);
								       return {0, 0};
							       }
							       Real l = (la * gb - lb * ga) / (gb - ga);
							       if (!(l > amrex::min(la, lb) && l < amrex::max(la, lb))) {
								       l = Real(0.5) * (la + lb);
							       }
							       w(i, j, k, x_c) = std::exp(l);
							       return {1, 0};
						       });
				}
				auto const values = reduce_data.value(reduce_op);
				int active = amrex::get<0>(values);
				int failed = amrex::get<1>(values);
				ParallelDescriptor::ReduceIntSum(active);
				ParallelDescriptor::ReduceIntSum(failed);
				if (failed > 0) {
					return false;
				}
				if (first) {
					started[colour] = active;
				}
				if (active == 0 || iteration >= maximum_iterations) {
					unconverged[colour] = active;
					break;
				}
			}
			// The best E of each cell of this colour.
			ReduceOps<ReduceOpMax> move_op;
			ReduceData<Real> move_data(move_op);
			using MoveTuple = typename decltype(move_data)::Type;
			for (int level = 0; level < impl.levels(); ++level) {
				auto const ea = e[level]->arrays();
				auto const wa = work[level]->const_arrays();
				auto const mask = impl.masks_[level].const_arrays();
				move_op.eval(*work[level], IntVect(0), move_data, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> MoveTuple {
					if (((i + j + k) % 2 + 2) % 2 != colour || !mask[b](i, j, k)) {
						return {Real(0)};
					}
					Real const best = wa[b](i, j, k, best_c);
					Real const x0 = wa[b](i, j, k, x0_c);
					ea[b](i, j, k) = best;
					return {best > Real(0) && x0 > Real(0) ? std::abs(std::log(best / x0)) : Real(0)};
				});
			}
			largest_move = amrex::max(largest_move, amrex::get<0>(move_data.value(move_op)));
		}
		average_down_hierarchy(e, impl.hierarchy);
		ParallelDescriptor::ReduceRealMax(largest_move);
		if (impl.options.linear_verbosity > 0) {
			amrex::Print() << "  cell-local sweep: largest change of E by a factor " << std::exp(largest_move) << ", " << evaluations
				       << " residual evaluations; cells solved (red, black) " << started[0] << ", " << started[1] << "; not converged "
				       << unconverged[0] << ", " << unconverged[1] << '\n';
		}
		return true;
	}

	// The residual peaks at E (the full Newton step the line search
	// rejected).
	void report_rejected_step(State const &e)
	{
		State r = this->makeVecRHS();
		residual(e, r);
		m_impl.report_loaded_peaks("rejected full Newton step");
	}

	// The cells where the Jacobian product misses the residual's change
	// along a direction: `error` = R(e + s c) - R(e) - s J c, shown as the
	// E residual of the state e.  At the global peak cell, the change is
	// also split by term and into its E part (T held at T(e)) and T part,
	// against the Jacobian's E part (dT/dE = 0) and T part, and g(T) is
	// scanned for other roots.  A diagnostic: it reassembles the Jacobian.
	void report_model_error(State const &e, State const &error, State const &difference, State const &jc, State const &correction, Real step)
	{
		using Impl = RMImpl<Opacity>;
		int constexpr nt = Impl::n_residual_terms;
		State r = this->makeVecRHS();
		if (m_impl.residual_terms.empty()) {
			m_impl.residual_terms = make_cell_data(m_impl.hierarchy, nt, 0);
		}
		m_impl.record_terms = true;
		residual(e, r);
		LevelData const terms0 = clone_level_data(m_impl.residual_terms);
		LevelData const t0 = clone_level_data(m_impl.eliminated_temperature);
		State candidate = this->clone(e);
		this->fill_candidate(candidate, e, correction, step);
		residual(candidate, r);
		LevelData const terms1 = clone_level_data(m_impl.residual_terms);
		LevelData const t1 = clone_level_data(m_impl.eliminated_temperature);
		m_impl.load_state(candidate, t0);
		m_impl.evaluate_residual(WorkCoupling::Lagged);
		LevelData const terms_e = clone_level_data(m_impl.residual_terms);
		m_impl.record_terms = false;

		// s J_E c with dT/dE = 0, then the Jacobian at e restored.
		State sc = this->clone(correction);
		rm_scale(sc, step);
		State je = this->makeVecRHS();
		bool const split = m_impl.eliminate(e, true);
		if (split) {
			m_impl.load_loaded_energy(m_impl.eliminated_temperature);
			LevelData const tau = clone_level_data(m_impl.temperature_derivative);
			set_level_data(m_impl.temperature_derivative, Real(0));
			m_impl.assemble_jacobian();
			m_impl.jacobian_action(je, sc);
			copy_level_data(m_impl.temperature_derivative, tau);
			m_impl.assemble_jacobian();
		}

		residual(e, r);
		for (int level = 0; level < m_impl.levels(); ++level) {
			MultiFab::Copy(*m_impl.residual_energy[level], *error[level], 0, 0, 1, 0);
			m_impl.residual_temperature[level]->setVal(Real(0));
		}
		std::ostringstream label;
		label << "Jacobian model error at s=" << step;
		auto const peak = m_impl.report_loaded_peaks(label.str().c_str(), {{"true change", &difference}, {"s J c", &jc}});
		Real global = peak.value;
		ParallelDescriptor::ReduceRealMax(global);
		if (!split || peak.level < 0 || peak.value != global) {
			return;
		}
		int const level = peak.level;
		IntVect const c = peak.cell;
		auto const at = [&](LevelData const &f, IntVect const &cell) { return get_cell_data(*f[level], cell); };
		auto const v0 = at(terms0, c);
		auto const v1 = at(terms1, c);
		auto const ve = at(terms_e, c);
		auto const tau = at(m_impl.temperature_derivative, c);
		Real const ds = at(difference, c)[0];
		Real const sjc = at(jc, c)[0];
		Real const sje = at(je, c)[0];
		Real const scc = at(sc, c)[0];
		amrex::AllPrint out;
		out << std::setprecision(6) << "  Jacobian split at s=" << step << ", global peak, level " << level << " cell " << c << ": E=" << at(e, c)[0]
		    << " s c=" << scc << " T_old=" << at(m_impl.old_temperature, c)[0] << " T(E)=" << at(t0, c)[0] << " T(E+sc)=" << at(t1, c)[0]
		    << " dT=" << at(t1, c)[0] - at(t0, c)[0] << " tau s c=" << tau[1] * scc << " (tau preconditioner=" << tau[0] << ", exact=" << tau[1]
		    << ")\n";
		static char const *const names[nt] = {
		    "(E-E^n)/dt", "div F0 (diffusion)", "div (enthalpy advection)", "-(2sP-sF) v.F0", "-S_E", "C (T-T^n)/dt", "2 sP v.F_lag", "-S_T"};
		Real sums[4] = {};
		out << "    term: R(E,T(E)) | E part | T part | total change\n";
		for (int n = 0; n < nt; ++n) {
			Real const values[4] = {v0[n], ve[n] - v0[n], v1[n] - ve[n], v1[n] - v0[n]};
			out << "      " << names[n] << ":";
			for (int k = 0; k < 4; ++k) {
				out << " " << values[k];
				sums[k] += values[k];
			}
			out << '\n';
		}
		out << "      sum:";
		for (Real const x : sums) {
			out << " " << x;
		}
		out << "  (R(E+sc)-R(E)=" << ds << ")\n";
		out << "    Jacobian: s J_E c=" << sje << " s J_T c=" << sjc - sje << " s J c=" << sjc << '\n';
		out << "    neighbors dT | tau s c (x-,x+,y-,y+,z-,z+):";
		for (int d = 0; d < 3; ++d) {
			for (int side = 0; side < 2; ++side) {
				IntVect const n = side == 0 ? c - IntVect::TheDimensionVector(d) : c + IntVect::TheDimensionVector(d);
				auto const a = at(t0, n);
				auto const b = at(t1, n);
				auto const tn = at(m_impl.temperature_derivative, n);
				auto const sn = at(sc, n);
				if (a.empty() || b.empty() || tn.empty() || sn.empty()) {
					out << "  n/a";
				} else {
					out << "  " << b[0] - a[0] << " | " << tn[1] * sn[0];
				}
			}
		}
		out << '\n';
		// g(T) at E and at E + s c: a wide logarithmic scan and a fine one
		// around T(E).
		int constexpr nw = 41;
		int constexpr nf = 21;
		int constexpr ns = nw + nf;
		auto const p = m_impl.physics;
		Real const inverse_dt = Real(1) / p.dt;
		Gpu::DeviceVector<Real> scan(4 * ns);
		Real *const sp = scan.data();
		for (MFIter mfi(*m_impl.energy[level]); mfi.isValid(); ++mfi) {
			if (!mfi.validbox().contains(c)) {
				continue;
			}
			auto const oa = m_impl.opacity[level]->const_array(mfi);
			auto const hc = m_impl.heat_capacity[level]->const_array(mfi);
			auto const va = m_impl.velocity[level]->const_array(mfi);
			auto const to = m_impl.old_temperature[level]->const_array(mfi);
			auto const st = m_impl.source_temperature[level]->const_array(mfi);
			auto const lag = m_impl.lagged_flux[level]->const_array(mfi);
			auto const ea = e[level]->const_array(mfi);
			auto const eb = candidate[level]->const_array(mfi);
			auto const ta = t0[level]->const_array(mfi);
			auto const tb = t1[level]->const_array(mfi);
			amrex::single_task([=] AMREX_GPU_DEVICE() noexcept {
				GpuArray<Real, 3> const lagged_flux{lag(c, 0), lag(c, 1), lag(c, 2)};
				Real const work = rm_dot(rm_velocity(va, c), lagged_flux);
				Real const lo = Real(0.5) * amrex::min(to(c), amrex::min(ta(c), tb(c)));
				Real const hi = Real(2) * amrex::max(to(c), amrex::max(ta(c), tb(c)));
				for (int which = 0; which < 2; ++which) {
					RMCellData const cell = rm_cell_data(oa, hc, which == 0 ? ea(c) : eb(c), work, to(c), st(c), c);
					for (int k = 0; k < ns; ++k) {
						Real const temperature = k < nw ? lo * std::pow(hi / lo, Real(k) / Real(nw - 1))
										: ta(c) * (Real(0.95) + Real(0.1) * Real(k - nw) / Real(nf - 1));
						Real slope;
						Real gscale;
						Real const g = rm_material_residual(p, inverse_dt, cell, temperature, slope, gscale);
						sp[(2 * which) * ns + k] = temperature;
						sp[(2 * which + 1) * ns + k] = g / gscale;
					}
				}
			});
		}
		Vector<Real> hscan(4 * ns);
		Gpu::copy(Gpu::deviceToHost, scan.begin(), scan.end(), hscan.begin());
		for (int which = 0; which < 2; ++which) {
			Real const *const ts = hscan.data() + (2 * which) * ns;
			Real const *const gs = hscan.data() + (2 * which + 1) * ns;
			for (int part = 0; part < 2; ++part) {
				int const begin = part == 0 ? 0 : nw;
				int const end = part == 0 ? nw : ns;
				out << "    g(T)/scale at " << (which == 0 ? "E" : "E+sc") << (part == 0 ? " (wide)" : " (fine)") << ", sign changes in";
				for (int k = begin + 1; k < end; ++k) {
					if ((gs[k - 1] < Real(0)) != (gs[k] < Real(0))) {
						out << " [" << ts[k - 1] << "," << ts[k] << "]";
					}
				}
				out << ":";
				for (int k = begin; k < end; ++k) {
					out << " " << std::setprecision(5) << ts[k] << ":" << std::setprecision(3) << gs[k];
				}
				out << std::setprecision(6) << '\n';
			}
		}
	}

	// J v with the Jacobian assembled by prepare() (see
	// Impl::assemble_jacobian).
	void jacobian_action(State &output, State const &v) const { m_impl.jacobian_action(output, v); }

	void precondition(State &output, State const &rhs)
	{
		set_level_data(output, Real(0));
		m_impl.solver.precondition(get_level_ptrs(output), get_level_const_ptrs(rhs));
	}

	// Reaction coefficient (1 + C dT/dE)/dt, then the multigrid setup at the
	// loaded state.  (Public: CUDA device lambdas cannot be in private
	// member functions.)
	void setup_preconditioner()
	{
		Real const inverse_dt = Real(1) / m_impl.physics.dt;
		for (int level = 0; level < m_impl.levels(); ++level) {
			{
				auto const tau_all = m_impl.temperature_derivative[level]->const_arrays();
				auto const hc_all = m_impl.heat_capacity[level]->const_arrays();
				auto const a_all = m_impl.acoef[level]->arrays();
				ParallelFor(*m_impl.acoef[level], [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
					auto const tau = tau_all[box_no];
					auto const hc = hc_all[box_no];
					auto const a = a_all[box_no];
					a(i, j, k) = inverse_dt * amrex::max(Real(1) + hc(i, j, k) * tau(i, j, k), Real(0.5));
				});
			}
		}
		// Newton-Krylov only preconditions with the solver.
		m_impl.setup_solver(true);
	}

      private:
	// Impl::generation after the last successful residual(); -1 if none.
	long m_evaluated = -1;
};

template <class Result> void rm_record_newton(RadiationMaterialCounters &counters, Result const &result, int &step_nonlinear)
{
	step_nonlinear += result.nonlinear_iterations;
	counters.krylov += result.total_linear_iterations;
	counters.maximum_krylov = amrex::max(counters.maximum_krylov, result.maximum_linear_iterations);
	counters.final_change = result.final_change;
}

} // namespace rm_detail

// Damped (0.7) Picard iterations, until the relative change falls below
// 1e-3 (at most 20); false if a linear solve or a cell-local material solve
// fails, or the result is inadmissible: with sigma_P and D frozen, a
// converged solve of (1/dt + sigma_P - div D grad) dE = -R_E, the damped E,
// and then T = T(E) from the cell-local material solves (eliminate(), with
// the work term's flux at that E), so each iterate is a pair (E, T(E)) like
// the Newton iterates.  (A linearized T update, (C/dt + 4 sigma_P T^3) dT =
// -C R_T, runs away where sigma_P falls with T, as across dust sublimation:
// T leaves the opacity table, and E follows it to T^4.)  Used to restart a
// step whose Newton iteration failed.
template <class Opacity> bool BasicRadiationMaterialSolver<Opacity>::Impl::predictors(RadiationMaterialState &state)
{
	BL_PROFILE("FLD::rm_predictors");
	auto &correction = update_correction;
	auto &rhs = update_rhs;
	Real const inverse_dt = Real(1) / physics.dt;
	for (int predictor = 0; predictor < 20; ++predictor) {
		load_state(state.energy, state.temperature);
		evaluate_residual(WorkCoupling::Current);
		for (int level = 0; level < levels(); ++level) {
			auto const p = level_physics(level);
			for (MFIter mfi(*acoef[level]); mfi.isValid(); ++mfi) {
				auto const t = temperature[level]->const_array(mfi);
				auto const oa = opacity[level]->const_array(mfi);
				auto const a = acoef[level]->array(mfi);
				ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					IntVect const c(AMREX_D_DECL(i, j, k));
					a(c) = inverse_dt + rm_planck(p, oa, c, t(c));
				});
			}
		}
		setup_solver();
		copy_level_data(rhs, residual_energy);
		rm_scale(rhs, Real(-1));
		set_level_data(correction, Real(0));
		auto const info = solver.solve(get_level_ptrs(correction), get_level_const_ptrs(rhs), linear_tolerance(), Real(0));
		record_solve(counters.summary, info);
		if (!info.converged) {
			return false;
		}
		// The damped E, then T(E) at it.
		copy_level_data(next_energy, state.energy);
		saxpy_level_data(next_energy, Real(0.7), correction);
		average_down_hierarchy(next_energy, hierarchy);
		if (physics.moving) {
			load_state(next_energy, state.temperature);
			freeze_work_flux();
		}
		if (!eliminate(next_energy, false)) {
			return false;
		}
		copy_level_data(next_temperature, eliminated_temperature);
		average_down_hierarchy(next_temperature, hierarchy);

		// Changes are measured against the norm scale, like the residual: a
		// relative change per cell stalls at round-off in cells far below
		// the scale (e.g. ahead of a radiation front).
		Real const change = rm_scaled_change(next_energy, state.energy, options.energy_scale_floor, next_temperature, state.temperature,
						     options.temperature_scale_floor, masks_);
		copy_level_data(state.energy, next_energy);
		copy_level_data(state.temperature, next_temperature);
		if (change < Real(1.e-3)) {
			break;
		}
	}
	// A positive update keeps the sign of its start, so Newton cannot
	// recover from a nonpositive predicted state.
	return rm_all_ranks(rm_locally_admissible(state.energy, masks_) && rm_locally_admissible(state.temperature, masks_));
}

// One attempt at the implicit step from `state`.  With allow_failure, a
// Newton, lag, cell-local material, or linear-solve failure
// returns false instead of aborting.
template <class Opacity> bool BasicRadiationMaterialSolver<Opacity>::Impl::attempt_step(RadiationMaterialState &state, bool allow_failure, int &step_nonlinear)
{
	// Residual norms below this (a rate) are converged: dt times the
	// residual is the relative change it implies over the step.
	Real const tolerance = options.nonlinear_tolerance / physics.dt;
	NewtonKrylovOptions newton_options;
	newton_options.nonlinear_tolerance = options.nonlinear_tolerance;
	newton_options.residual_scale = physics.dt;
	newton_options.maximum_nonlinear_iterations = options.maximum_nonlinear_iterations;
	newton_options.stagnation_window = options.stagnation_window;
	newton_options.stagnation_factor = options.stagnation_factor;
	newton_options.nonlinear_preconditioning_ratio = options.nonlinear_preconditioning_ratio;
	newton_options.maximum_linear_iterations = options.maximum_linear_iterations;
	newton_options.krylov_restart_length = options.krylov_restart_length;
	newton_options.maximum_line_search_iterations = options.maximum_line_search_iterations;
	newton_options.linear_verbosity = options.linear_verbosity;
	newton_options.jacobian_check = options.jacobian_check;
	newton_options.problem_name = "The radiation-material system";
	newton_options.abort_on_failure = !allow_failure;
	auto fail = [allow_failure](char const *message) {
		if (!allow_failure) {
			amrex::Abort(message);
		}
		return false;
	};

	copy_level_data(eliminated_temperature, state.temperature);
	if (physics.moving) {
		load_state(state.energy, state.temperature);
		freeze_work_flux();
	}

	if (!physics.moving) {
		ReducedProblem<Opacity> problem(*this, state.energy);
		NewtonKrylovSolver<ReducedProblem<Opacity>> newton(problem, newton_options);
		auto const result = newton.solve(state.energy);
		rm_record_newton(counters, result, step_nonlinear);
		if (!result.converged) {
			return fail("Reduced Newton-Krylov did not converge");
		}
		// The last residual() is normally at the returned E, so T(E) and
		// its residual are already evaluated; without motion the lagged
		// residual is the current one.
		if (!problem.evaluated_at(state.energy)) {
			if (!eliminate(state.energy, false)) {
				return fail("Cell-local material solve did not converge");
			}
			copy_level_data(state.temperature, eliminated_temperature);
			accepted_coupled_residual = coupled_residual_norm(state.energy, state.temperature);
			return true;
		}
		copy_level_data(state.temperature, eliminated_temperature);
		accepted_coupled_residual = evaluated_coupled_residual_norm(state.energy, state.temperature);
		return true;
	}
	// Lagged work: freeze the work flux, converge the reduced system to a
	// tolerance tied to the unlagged residual, and repeat until the unlagged
	// residual converges.  (The change in E between lags is not a stopping
	// criterion: an inner solve may still move E after the unlagged residual
	// has converged.)
	int lag = 0;
	// Whether eliminated_temperature already holds T(E) for the current E
	// and lagged flux, as the inner solve's last residual() leaves it.
	bool eliminated = false;
	std::vector<Real> lag_history;
	for (;; ++lag) {
		if (!eliminated && !eliminate(state.energy, false)) {
			return fail("Cell-local material solve did not converge");
		}
		copy_level_data(state.temperature, eliminated_temperature);
		Real const unlagged = coupled_residual_norm(state.energy, state.temperature);
		if (lag > 0 && unlagged <= tolerance) {
			accepted_coupled_residual = unlagged;
			break;
		}
		if (lag >= options.maximum_lag_iterations) {
			return fail("Lagged work iteration did not converge");
		}
		lag_history.push_back(unlagged);
		if (options.stagnation_window > 0 && lag >= options.stagnation_window &&
		    unlagged > options.stagnation_factor * lag_history[lag - options.stagnation_window]) {
			return fail("Lagged work iteration stagnated");
		}
		freeze_work_flux();
		NewtonKrylovOptions inner = newton_options;
		// Tighter than the outer target, or a converged inner residual can
		// stall the lag just above it.
		inner.nonlinear_tolerance = Real(0.1) * amrex::max(options.nonlinear_tolerance, unlagged * newton_options.residual_scale);
		ReducedProblem<Opacity> problem(*this, state.energy);
		NewtonKrylovSolver<ReducedProblem<Opacity>> newton(problem, inner);
		auto const result = newton.solve(state.energy);
		rm_record_newton(counters, result, step_nonlinear);
		++step_lag;
		if (!result.converged) {
			return fail("Lagged inner Newton-Krylov did not converge");
		}
		eliminated = problem.evaluated_at(state.energy);
	}
	return true;
}

// The implicit update.  Newton starts from the previous step's state; if it
// fails, the step is retried from the predictor iterations' state.
// Predictors whose linear solve fails, or that leave E or T inadmissible,
// count as a failed attempt.  If both attempts fail, abort, or without
// abort_on_failure restore the state and return false.
template <class Opacity> bool BasicRadiationMaterialSolver<Opacity>::Impl::advance(RadiationMaterialState &state, Real dt)
{
	BL_PROFILE("FLD::rm_advance");
	physics.dt = dt;
	average_down_hierarchy(state.energy, hierarchy);
	average_down_hierarchy(state.temperature, hierarchy);
	copy_level_data(old_energy, state.energy);
	lag_limiter(state.energy);
	copy_level_data(old_temperature, state.temperature);
	RadiationMaterialState const start{clone_level_data(state.energy), clone_level_data(state.temperature)};
	int step_nonlinear = 0;
	accepted_coupled_residual = Real(-1);
	step_lag = 0;
	bool converged = false;
	for (int attempt = 0; attempt < 2 && !converged; ++attempt) {
		bool const fallback = attempt == 1;
		bool const allow_failure = !fallback || !options.abort_on_failure;
		if (fallback) {
			copy_level_data(state.energy, start.energy);
			copy_level_data(state.temperature, start.temperature);
			++counters.predictor_fallbacks;
		}
		if (fallback && !predictors(state)) {
			if (!allow_failure) {
				amrex::Abort("Predictors failed: a linear solve did not "
					     "converge or E or T is inadmissible");
			}
			continue;
		}
		converged = attempt_step(state, allow_failure, step_nonlinear);
		if (!converged && options.linear_verbosity > 0) {
			report_residual_peaks(state);
		}
	}
	counters.nonlinear += step_nonlinear;
	counters.maximum_nonlinear = amrex::max(counters.maximum_nonlinear, step_nonlinear);
	counters.lag_iterations += step_lag;
	counters.maximum_lag_iterations = amrex::max(counters.maximum_lag_iterations, step_lag);
	if (!converged) {
		copy_level_data(state.energy, start.energy);
		copy_level_data(state.temperature, start.temperature);
		return false;
	}
	average_down_hierarchy(state.energy, hierarchy);
	average_down_hierarchy(state.temperature, hierarchy);
	// coupled_residual_norm averages down its work copies, so the
	// average_down above does not change it.
	counters.final_coupled_residual =
	    accepted_coupled_residual >= Real(0) ? accepted_coupled_residual : coupled_residual_norm(state.energy, state.temperature);
	counters.maximum_coupled_residual = amrex::max(counters.maximum_coupled_residual, counters.final_coupled_residual);
	return true;
}
template <class Opacity>

BasicRadiationMaterialSolver<Opacity>::BasicRadiationMaterialSolver(DiffusionHierarchy const &hierarchy, RadiationMaterialOptions options, Opacity opacity)
    : m_impl(std::make_unique<Impl>(hierarchy, std::move(options), opacity))
{
}
template <class Opacity>

BasicRadiationMaterialSolver<Opacity>::~BasicRadiationMaterialSolver() = default;

template <class Opacity> RadiationMaterialState BasicRadiationMaterialSolver<Opacity>::make_state() const
{
	return {make_cell_data(m_impl->hierarchy, 1, 1), make_cell_data(m_impl->hierarchy, 1, 1)};
}

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::set_opacities(LevelData const &opacity)
{
	Impl &s = *m_impl;
	for (int level = 0; level < s.levels(); ++level) {
		AMREX_ALWAYS_ASSERT(opacity[level]->nComp() >= Opacity::ncomp);
		MultiFab::Copy(*s.opacity[level], *opacity[level], 0, 0, Opacity::ncomp, 0);
	}
	average_down_hierarchy(s.opacity, s.hierarchy);
	fill_level_ghosts(s.opacity, s.hierarchy);
}

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::set_jacobian_check(bool check) { m_impl->options.jacobian_check = check; }

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::set_heat_capacity(LevelData const &heat_capacity)
{
	Impl &s = *m_impl;
	copy_level_data(s.heat_capacity, heat_capacity);
	average_down_hierarchy(s.heat_capacity, s.hierarchy);
	for (int level = 0; level < s.levels(); ++level) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(s.heat_capacity[level]->min(0) > Real(0), "The heat capacity must be positive");
	}
}

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::set_velocity(LevelData const &velocity)
{
	Impl &s = *m_impl;
	AMREX_ALWAYS_ASSERT(velocity.size() == s.velocity.size());
	for (int level = 0; level < s.levels(); ++level) {
		AMREX_ALWAYS_ASSERT(velocity[level]->nComp() >= 3 && velocity[level]->nGrow() >= 1);
		MultiFab::Copy(*s.velocity[level], *velocity[level], 0, 0, 3, 1);
	}
	s.enable_motion();
}

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::set_sources(LevelData const &energy_source, LevelData const &temperature_source)
{
	copy_level_data(m_impl->source_energy, energy_source);
	copy_level_data(m_impl->source_temperature, temperature_source);
}

template <class Opacity> bool BasicRadiationMaterialSolver<Opacity>::advance(RadiationMaterialState &state, Real dt) { return m_impl->advance(state, dt); }

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::fill_cell_flux(RadiationMaterialState const &state, LevelData &flux)
{
	Impl &s = *m_impl;
	s.load_state(state.energy, state.temperature);
	for (int level = 0; level < s.levels(); ++level) {
		auto const p = s.level_physics(level);
		for (MFIter mfi(*flux[level]); mfi.isValid(); ++mfi) {
			auto const e = s.energy[level]->const_array(mfi);
			auto const b = rm_faces(s.bcoef, level, mfi);
			auto const rb = s.robin_b[level]->const_array(mfi);
			auto const out = flux[level]->array(mfi);
			ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
				IntVect const c(AMREX_D_DECL(i, j, kk));
				auto const f = rm_cell_flux(p, e, b, rb, c);
				for (int d = 0; d < 3; ++d) {
					out(i, j, kk, d) = f[d];
				}
			});
		}
	}
	average_down_hierarchy(flux, s.hierarchy);
}

template <class Opacity> void BasicRadiationMaterialSolver<Opacity>::fill_radiation_force(RadiationMaterialState const &state, LevelData &force)
{
	Impl &s = *m_impl;
	s.load_state(state.energy, state.temperature);
	for (int level = 0; level < s.levels(); ++level) {
		auto const p = s.level_physics(level);
		for (MFIter mfi(*force[level]); mfi.isValid(); ++mfi) {
			auto const e = s.energy[level]->const_array(mfi);
			auto const t = s.temperature[level]->const_array(mfi);
			auto const o = s.opacity[level]->const_array(mfi);
			auto const va = s.velocity[level]->const_array(mfi);
			auto const b = rm_faces(s.bcoef, level, mfi);
			auto const rb = s.robin_b[level]->const_array(mfi);
			auto const out = force[level]->array(mfi);
			ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int kk) noexcept {
				IntVect const c(AMREX_D_DECL(i, j, kk));
				auto const f = rm_cell_flux(p, e, b, rb, c);
				Real const tc = t(c);
				Real const sigma_f = rm_coupling_flux_opacity(p, o, c, tc);
				Real const exchange = rm_planck(p, o, c, tc) * (e(c) - rm_fourth(rm_positive(p, tc)));
				for (int d = 0; d < 3; ++d) {
					out(c, d) = sigma_f * f[d] + exchange * va(c, d);
				}
			});
		}
	}
	average_down_hierarchy(force, s.hierarchy);
}

template <class Opacity> RadiationMaterialCounters const &BasicRadiationMaterialSolver<Opacity>::counters() const { return m_impl->counters; }

template <class Opacity> Vector<iMultiFab> const &BasicRadiationMaterialSolver<Opacity>::masks() const { return m_impl->masks_; }

} // namespace quokka::fld

#endif
