// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef STATE_CONSERVATIVE_INTERP_HPP_ // NOLINT
#define STATE_CONSERVATIVE_INTERP_HPP_
/// \file StateConservativeInterp.hpp
/// \brief Unified conservative coarse-to-fine AMR interpolater preserving physical admissibility and optional specific-ratio bounds.

#include <cmath>
#include <limits>

#include "AMReX_Array.H"
#include "AMReX_BCRec.H"
#include "AMReX_Box.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuDevice.H"
#include "AMReX_IntVect.H"
#include "AMReX_MFInterp_C.H"
#include "AMReX_MFInterpolater.H"
#include "AMReX_MultiFab.H"
#include "AMReX_REAL.H"
#include "AMReX_Vector.H"

#include "physics_info.hpp"
#include "radiation/radiation_system.hpp"

namespace quokka
{

/// \brief Conservative linear coarse-to-fine interpolater built on amrex::MFCellConsLinMinmaxLimitInterp.
///
/// AMReX's component-wise min/max slope limiter has two failure modes on Quokka state vectors:
/// 1. Floating-point cancellation under large dynamic range (>= ~16 decades across a coarse stencil, e.g.
///    trace primordial chemical species or shielded FUV radiation) can round `u_c - umin` to `u_c` and
///    produce zero or slightly negative fine-cell values even when all coarse stencil values are positive.
/// 2. Component-wise bounds do not preserve coupled nonlinear invariants across conserved variables:
///    radiation realizability `|F_r| <= c E_r`, dust zero-density momentum/GSD consistency, and (when
///    requested via `limit_specific_ratios`) bounds on specific hydro/dust ratios `p/rho`, `E_int/rho`,
///    and mass fractions `rho_s/rho`.
///
/// After computing AMReX's min/max-limited slopes, this interpolater independently scales the slopes of
/// each coupled physics block (hydro + scalars, each dust group, each radiation group) by a single factor
/// `theta in [0, 1]` per coarse cell so that all outermost fine child corners satisfy the block's convex
/// admissibility constraints in the exact floating-point evaluation order of `amrex::mf_cell_cons_lin_interp`.
/// Because every component in a block shares one `theta` across all siblings of a coarse cell, the
/// prolongation stays strictly conservative for every component and preserves linear invariants such as
/// `sum(rho_s) = rho`. Non-full-state fills fall back to `amrex::MFCellConsLinMinmaxLimitInterp`.
template <typename problem_t> class StateConservativeInterp final : public amrex::MFCellConsLinMinmaxLimitInterp
{
	using R = amrex::Real;
	static constexpr int dim = AMREX_SPACEDIM;
	static constexpr int nc = Physics_Indices<problem_t>::nvarTotal_cc;
	static constexpr int numCorners = 1 << dim;
	static constexpr int hydroFirst = Physics_Indices<problem_t>::hydroFirstIndex;
	static constexpr int hydroCount = Physics_NumVars::numHydroVars + Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int pscalarFirst = Physics_Indices<problem_t>::pscalarFirstIndex;
	static constexpr int numPassiveScalars = Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int dustFirst = Physics_Indices<problem_t>::dustFirstIndex;
	static constexpr int numDustVars = Physics_Indices<problem_t>::numDustVarsPerGroup;
	static constexpr int nDustGroups = Physics_Traits<problem_t>::nDustGroups;
	static constexpr int radFirst = Physics_Indices<problem_t>::radFirstIndex;
	static constexpr int numRadVars = Physics_NumVars::numRadVarsPerGroup;
	static constexpr int nRadGroups = Physics_Traits<problem_t>::nGroups;

	using Offsets = amrex::GpuArray<amrex::GpuArray<R, 2>, dim>;

	bool limitSpecificRatios_ = false;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto ComputeCornerOffsets(amrex::IntVect const &ratio) noexcept -> Offsets
	{
		Offsets offsets{};
		for (int d = 0; d < dim; ++d) {
			offsets[d][0] = R{0.5} / static_cast<R>(ratio[d]) - R{0.5};
			offsets[d][1] = (static_cast<R>(ratio[d]) - R{0.5}) / static_cast<R>(ratio[d]) - R{0.5};
		}
		return offsets;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto EvalComponent(int i, int j, int k, int comp, amrex::Array4<R const> const &u,
									   amrex::Array4<R const> const &slope, Offsets const &offsets, int corner,
									   R theta) noexcept -> R
	{
		R const ox = offsets[0][corner & 1];
		R const sx = theta * slope(i, j, k, comp);
#if AMREX_SPACEDIM >= 2
		R const oy = offsets[1][(corner >> 1) & 1];
		R const sy = theta * slope(i, j, k, comp + nc);
#endif
#if AMREX_SPACEDIM == 3
		R const oz = offsets[2][(corner >> 2) & 1];
		R const sz = theta * slope(i, j, k, comp + 2 * nc);
#endif
		// Match the exact left-to-right summation order of amrex::mf_cell_cons_lin_interp.
		return u(i, j, k, comp) + AMREX_D_TERM(ox * sx, +oy * sy, +oz * sz);
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto EvalComponentExact(int i, int j, int k, int comp, amrex::Array4<R const> const &u,
										amrex::Array4<R const> const &slope, Offsets const &offsets,
										int corner) noexcept -> R
	{
		R const ox = offsets[0][corner & 1];
		R const sx = slope(i, j, k, comp);
#if AMREX_SPACEDIM >= 2
		R const oy = offsets[1][(corner >> 1) & 1];
		R const sy = slope(i, j, k, comp + nc);
#endif
#if AMREX_SPACEDIM == 3
		R const oz = offsets[2][(corner >> 2) & 1];
		R const sz = slope(i, j, k, comp + 2 * nc);
#endif
		return u(i, j, k, comp) + AMREX_D_TERM(ox * sx, +oy * sy, +oz * sz);
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto StencilMin(int i, int j, int k, int comp, amrex::Array4<R const> const &u,
									amrex::IntVect const &halo) noexcept -> R
	{
		int const ilim = halo[0];
#if AMREX_SPACEDIM >= 2
		int const jlim = halo[1];
#else
		int const jlim = 0;
#endif
#if AMREX_SPACEDIM == 3
		int const klim = halo[2];
#else
		int const klim = 0;
#endif
		R umin = u(i, j, k, comp);
		for (int koff = -klim; koff <= klim; ++koff) {
			for (int joff = -jlim; joff <= jlim; ++joff) {
				for (int ioff = -ilim; ioff <= ilim; ++ioff) {
					umin = amrex::min(umin, u(i + ioff, j + joff, k + koff, comp));
				}
			}
		}
		return umin;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void ScaleBlockSlopes(int i, int j, int k, amrex::Array4<R> const &slope, int comp_lo, int comp_n,
									      R theta) noexcept
	{
		for (int d = 0; d < dim; ++d) {
			int const base = d * nc;
			for (int n = 0; n < comp_n; ++n) {
				slope(i, j, k, base + comp_lo + n) = (theta > R{0}) ? (theta * slope(i, j, k, base + comp_lo + n)) : R{0};
			}
		}
	}

	/// \brief Compute the closed-form slope factor beta in [0, 1] bounding ratios `u_m / u_denom` over the coarse stencil.
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto ComputeRatioBeta(int i, int j, int k, amrex::Array4<R const> const &u,
									      amrex::Array4<R const> const &slope, amrex::IntVect const &ratio,
									      amrex::IntVect const &halo, int denom, int m0_lo, int m0_n, int m1_lo,
									      int m1_n) noexcept -> R
	{
		R const denom_min = StencilMin(i, j, k, denom, u, halo);
		if (!(denom_min > R{0})) {
			return R{1};
		}

		int const ilim = halo[0];
#if AMREX_SPACEDIM >= 2
		int const jlim = halo[1];
#else
		int const jlim = 0;
#endif
#if AMREX_SPACEDIM == 3
		int const klim = halo[2];
#else
		int const klim = 0;
#endif

		R const hx = static_cast<R>(ratio[0] - 1) / static_cast<R>(2 * ratio[0]);
#if AMREX_SPACEDIM >= 2
		R const hy = static_cast<R>(ratio[1] - 1) / static_cast<R>(2 * ratio[1]);
#else
		R const hy = R{0};
#endif
#if AMREX_SPACEDIM == 3
		R const hz = static_cast<R>(ratio[2] - 1) / static_cast<R>(2 * ratio[2]);
#else
		R const hz = R{0};
#endif

		auto const change = [&](int n, R ox, R oy, R oz) noexcept -> R {
			amrex::ignore_unused(oy, oz);
			return AMREX_D_TERM(ox * slope(i, j, k, n), +oy * slope(i, j, k, n + nc), +oz * slope(i, j, k, n + 2 * nc));
		};

		R const denom_c = u(i, j, k, denom);
		R beta = R{1};

		for (int range = 0; range < 2; ++range) {
			int const lo = (range == 0) ? m0_lo : m1_lo;
			int const count = (range == 0) ? m0_n : m1_n;
			for (int m = lo; m < lo + count; ++m) {
				if (m < 0 || m >= nc || m == denom) {
					continue;
				}
				R const m_c = u(i, j, k, m);
				R q_min = m_c / denom_c;
				R q_max = q_min;
				for (int koff = -klim; koff <= klim; ++koff) {
					for (int joff = -jlim; joff <= jlim; ++joff) {
						for (int ioff = -ilim; ioff <= ilim; ++ioff) {
							R const q = u(i + ioff, j + joff, k + koff, m) / u(i + ioff, j + joff, k + koff, denom);
							q_min = amrex::min(q_min, q);
							q_max = amrex::max(q_max, q);
						}
					}
				}
				R const room_hi = amrex::max(q_max * denom_c - m_c, R{0});
				R const room_lo = amrex::max(m_c - q_min * denom_c, R{0});

				for (int sz = -klim; sz <= klim; sz += 2) {
					for (int sy = -jlim; sy <= jlim; sy += 2) {
						for (int sx = -ilim; sx <= ilim; sx += 2) {
							R const ox = static_cast<R>(sx) * hx;
							R const oy = static_cast<R>(sy) * hy;
							R const oz = static_cast<R>(sz) * hz;
							R const ddenom = change(denom, ox, oy, oz);
							R const dm = change(m, ox, oy, oz);
							R const a_hi = dm - q_max * ddenom;
							if (a_hi * beta > room_hi) {
								beta = room_hi / a_hi;
							}
							R const a_lo = q_min * ddenom - dm;
							if (a_lo * beta > room_lo) {
								beta = room_lo / a_lo;
							}
						}
					}
				}
			}
		}

		return amrex::max(beta, R{0});
	}

	/// \brief Check whether a scalar component satisfies strict positivity (`u_min > 0` or `require_strict_positive`) or non-negativity (`u_min == 0`) at
	/// all corners.
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto IsPositiveComponentAdmissible(int i, int j, int k, int comp, amrex::Array4<R const> const &u,
											   amrex::Array4<R const> const &slope, Offsets const &offsets,
											   amrex::IntVect const &halo, R theta, bool exact_eval,
											   bool require_strict_positive) noexcept -> bool
	{
		R const uc = u(i, j, k, comp);
		if (!(uc >= R{0})) {
			return true;
		}
		// Fast path: if every corner is strictly positive, no stencil scan is needed.
		bool all_positive = true;
		bool all_nonnegative = true;
		for (int corner = 0; corner < numCorners; ++corner) {
			R const v = exact_eval ? EvalComponentExact(i, j, k, comp, u, slope, offsets, corner)
					       : EvalComponent(i, j, k, comp, u, slope, offsets, corner, theta);
			if (!(v > R{0})) {
				all_positive = false;
			}
			if (!(v >= R{0})) {
				all_nonnegative = false;
				break;
			}
		}
		if (all_positive) {
			return true;
		}
		if (require_strict_positive && uc > R{0}) {
			return false;
		}
		R const umin = StencilMin(i, j, k, comp, u, halo);
		if (umin > R{0}) {
			return false;
		}
		if (umin == R{0}) {
			return all_nonnegative;
		}
		return true;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto IsHydroBlockAdmissible(int i, int j, int k, amrex::Array4<R const> const &u,
										    amrex::Array4<R const> const &slope, Offsets const &offsets,
										    amrex::IntVect const &halo, R theta, bool exact_eval) noexcept -> bool
	{
		// Density (0) must remain strictly positive whenever parent density is positive;
		// total/specific energy (4), auxiliary internal energy (5), and passive/mass scalars (6..)
		// preserve stencil positivity (u_min > 0 -> v > 0; u_min == 0 -> v >= 0).
		if (!IsPositiveComponentAdmissible(i, j, k, hydroFirst, u, slope, offsets, halo, theta, exact_eval, true)) {
			return false;
		}
		if (!IsPositiveComponentAdmissible(i, j, k, hydroFirst + 4, u, slope, offsets, halo, theta, exact_eval, false)) {
			return false;
		}
		if (!IsPositiveComponentAdmissible(i, j, k, hydroFirst + 5, u, slope, offsets, halo, theta, exact_eval, false)) {
			return false;
		}
		for (int s = 0; s < numPassiveScalars; ++s) {
			if (!IsPositiveComponentAdmissible(i, j, k, pscalarFirst + s, u, slope, offsets, halo, theta, exact_eval, false)) {
				return false;
			}
		}
		return true;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void LimitHydroAndScalars(int i, int j, int k, amrex::Array4<R const> const &u,
										  amrex::Array4<R> const &slope, Offsets const &offsets,
										  amrex::IntVect const &ratio, amrex::IntVect const &halo,
										  bool limit_specific_ratios) noexcept
	{
		amrex::Array4<R const> const cslope(slope);
		R theta = R{1};
		if (limit_specific_ratios) {
			// Bound momenta (1..3), auxiliary internal energy (5), and all passive/mass scalars (6..) relative to density (0).
			// Skip total energy (4), which FillPatch replaces with specific internal energy in PreInterpState.
			theta = ComputeRatioBeta(i, j, k, u, cslope, ratio, halo, hydroFirst, hydroFirst + 1, 3, hydroFirst + 5, 1 + numPassiveScalars);
		}

		if (theta < R{1}) {
			ScaleBlockSlopes(i, j, k, slope, hydroFirst, hydroCount, theta);
		}

		// Verify strict positivity / non-negativity of the actual rounded slopes in final evaluation order.
		if (IsHydroBlockAdmissible(i, j, k, u, cslope, offsets, halo, R{1}, true)) {
			return;
		}

		// First try a tiny ULP backoff to resolve floating-point cancellation on steep trace scalars without flattening hydro slopes.
		constexpr R eps = std::numeric_limits<R>::epsilon();
		constexpr R backoff = R{1} - R{64} * eps;
		if (IsHydroBlockAdmissible(i, j, k, u, cslope, offsets, halo, backoff, false)) {
			ScaleBlockSlopes(i, j, k, slope, hydroFirst, hydroCount, backoff);
			if (IsHydroBlockAdmissible(i, j, k, u, cslope, offsets, halo, R{1}, true)) {
				return;
			}
		}

		// Fall back to bisection on the remaining slope fraction, then zero slope if rounding still fails.
		R lo = R{0};
		R hi = backoff;
		for (int it = 0; it < 20; ++it) {
			R const mid = R{0.5} * (lo + hi);
			if (IsHydroBlockAdmissible(i, j, k, u, cslope, offsets, halo, mid, false)) {
				lo = mid;
			} else {
				hi = mid;
			}
		}
		ScaleBlockSlopes(i, j, k, slope, hydroFirst, hydroCount, lo);
		if (lo > R{0} && !IsHydroBlockAdmissible(i, j, k, u, cslope, offsets, halo, R{1}, true)) {
			ScaleBlockSlopes(i, j, k, slope, hydroFirst, hydroCount, R{0});
		}
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto IsDustGroupAdmissible(int i, int j, int k, int start, amrex::Array4<R const> const &u,
										   amrex::Array4<R const> const &slope, Offsets const &offsets,
										   amrex::IntVect const &halo, R theta, bool exact_eval) noexcept -> bool
	{
		if (!IsPositiveComponentAdmissible(i, j, k, start, u, slope, offsets, halo, theta, exact_eval, false)) {
			return false;
		}
		if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			if (!IsPositiveComponentAdmissible(i, j, k, start + 4, u, slope, offsets, halo, theta, exact_eval, false)) {
				return false;
			}
		}
		for (int corner = 0; corner < numCorners; ++corner) {
			R const rho_d = exact_eval ? EvalComponentExact(i, j, k, start, u, slope, offsets, corner)
						   : EvalComponent(i, j, k, start, u, slope, offsets, corner, theta);
			if (!std::isfinite(rho_d) || rho_d < R{0}) {
				return false;
			}
			for (int d = 0; d < 3; ++d) {
				R const mom_d = exact_eval ? EvalComponentExact(i, j, k, start + 1 + d, u, slope, offsets, corner)
							   : EvalComponent(i, j, k, start + 1 + d, u, slope, offsets, corner, theta);
				if (!std::isfinite(mom_d) || (rho_d == R{0} && mom_d != R{0})) {
					return false;
				}
			}
			if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
				R const n_d = exact_eval ? EvalComponentExact(i, j, k, start + 4, u, slope, offsets, corner)
							 : EvalComponent(i, j, k, start + 4, u, slope, offsets, corner, theta);
				if (!std::isfinite(n_d) || n_d < R{0} || ((rho_d == R{0}) != (n_d == R{0}))) {
					return false;
				}
			}
		}
		return true;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void LimitDustGroups(int i, int j, int k, amrex::Array4<R const> const &u,
									     amrex::Array4<R> const &slope, Offsets const &offsets, amrex::IntVect const &ratio,
									     amrex::IntVect const &halo, bool limit_specific_ratios) noexcept
	{
		if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
			amrex::Array4<R const> const cslope(slope);
			constexpr R eps = std::numeric_limits<R>::epsilon();
			constexpr R backoff = R{1} - R{64} * eps;
			for (int g = 0; g < nDustGroups; ++g) {
				int const start = dustFirst + g * numDustVars;
				R theta = R{1};
				if (limit_specific_ratios) {
					constexpr int gsd_count = Physics_Traits<problem_t>::is_dust_gsd_enabled ? 1 : 0;
					theta = ComputeRatioBeta(i, j, k, u, cslope, ratio, halo, start, start + 1, 3, start + 4, gsd_count);
				}
				if (theta < R{1}) {
					ScaleBlockSlopes(i, j, k, slope, start, numDustVars, theta);
				}
				if (IsDustGroupAdmissible(i, j, k, start, u, cslope, offsets, halo, R{1}, true)) {
					continue;
				}
				if (IsDustGroupAdmissible(i, j, k, start, u, cslope, offsets, halo, backoff, false)) {
					ScaleBlockSlopes(i, j, k, slope, start, numDustVars, backoff);
					if (IsDustGroupAdmissible(i, j, k, start, u, cslope, offsets, halo, R{1}, true)) {
						continue;
					}
				}
				R lo = R{0};
				R hi = backoff;
				for (int it = 0; it < 20; ++it) {
					R const mid = R{0.5} * (lo + hi);
					if (IsDustGroupAdmissible(i, j, k, start, u, cslope, offsets, halo, mid, false)) {
						lo = mid;
					} else {
						hi = mid;
					}
				}
				ScaleBlockSlopes(i, j, k, slope, start, numDustVars, lo);
				if (lo > R{0} && !IsDustGroupAdmissible(i, j, k, start, u, cslope, offsets, halo, R{1}, true)) {
					ScaleBlockSlopes(i, j, k, slope, start, numDustVars, R{0});
				}
			}
		} else {
			amrex::ignore_unused(i, j, k, u, slope, offsets, ratio, halo, limit_specific_ratios);
		}
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto IsRadGroupAdmissible(int i, int j, int k, int start, R c_light, R e_floor,
										  amrex::Array4<R const> const &u, amrex::Array4<R const> const &slope,
										  Offsets const &offsets, R theta, bool exact_eval) noexcept -> bool
	{
		R const u0 = u(i, j, k, start);
		R const e_min_req = amrex::min(u0, e_floor);
		for (int corner = 0; corner < numCorners; ++corner) {
			R const e_val = exact_eval ? EvalComponentExact(i, j, k, start, u, slope, offsets, corner)
						   : EvalComponent(i, j, k, start, u, slope, offsets, corner, theta);
			R const ce = c_light * e_val;
			if (!(e_val > R{0} && e_val >= e_min_req && ce > R{0} && std::isfinite(ce))) {
				return false;
			}
			// Normalize before squaring so very small moments do not underflow and large components do not overflow.
			R f2 = R{0};
			for (int n = 1; n < numRadVars; ++n) {
				R const f_comp = exact_eval ? EvalComponentExact(i, j, k, start + n, u, slope, offsets, corner)
							    : EvalComponent(i, j, k, start + n, u, slope, offsets, corner, theta);
				if (!(std::abs(f_comp) <= ce)) {
					return false;
				}
				R const f = f_comp / ce;
				f2 += f * f;
			}
			if (!(f2 <= R{1})) {
				return false;
			}
		}
		return true;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void LimitRadiationGroups(int i, int j, int k, amrex::Array4<R const> const &u,
										  amrex::Array4<R> const &slope, Offsets const &offsets) noexcept
	{
		if constexpr (Physics_Traits<problem_t>::is_radiation_enabled) {
			using RT = RadSystem<problem_t>;
			static_assert(RT::numRadVars_ == numRadVars);
			constexpr R c_light = RT::c_light_;
			constexpr R e_floor = RT::Erad_floor_;
			constexpr R eps = std::numeric_limits<R>::epsilon();
			constexpr R backoff = R{1} - R{64} * eps;

			amrex::Array4<R const> const cslope(slope);
			for (int g = 0; g < nRadGroups; ++g) {
				int const start = radFirst + g * numRadVars;
				if (IsRadGroupAdmissible(i, j, k, start, c_light, e_floor, u, cslope, offsets, R{1}, true)) {
					continue;
				}
				// Try a tiny ULP backoff first (resolves pure floating-point cancellation in E_r without bisection).
				if (IsRadGroupAdmissible(i, j, k, start, c_light, e_floor, u, cslope, offsets, backoff, false)) {
					ScaleBlockSlopes(i, j, k, slope, start, numRadVars, backoff);
					if (IsRadGroupAdmissible(i, j, k, start, c_light, e_floor, u, cslope, offsets, R{1}, true)) {
						continue;
					}
				}
				// Bisect the group's shared slope fraction to 2^-20, then verify the actual rounded slopes.
				R lo = R{0};
				R hi = backoff;
				for (int it = 0; it < 20; ++it) {
					R const mid = R{0.5} * (lo + hi);
					if (IsRadGroupAdmissible(i, j, k, start, c_light, e_floor, u, cslope, offsets, mid, false)) {
						lo = mid;
					} else {
						hi = mid;
					}
				}
				ScaleBlockSlopes(i, j, k, slope, start, numRadVars, lo);
				if (lo > R{0} && !IsRadGroupAdmissible(i, j, k, start, c_light, e_floor, u, cslope, offsets, R{1}, true)) {
					ScaleBlockSlopes(i, j, k, slope, start, numRadVars, R{0});
				}
			}
		} else {
			amrex::ignore_unused(i, j, k, u, slope, offsets);
		}
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void LimitStateSlopes(int i, int j, int k, amrex::Array4<R const> const &u,
									      amrex::Array4<R> const &slope, Offsets const &offsets,
									      amrex::IntVect const &ratio, amrex::IntVect const &halo,
									      bool limit_specific_ratios) noexcept
	{
		if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || numPassiveScalars > 0) {
			LimitHydroAndScalars(i, j, k, u, slope, offsets, ratio, halo, limit_specific_ratios);
		} else {
			amrex::ignore_unused(ratio, halo, limit_specific_ratios);
		}
		if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
			LimitDustGroups(i, j, k, u, slope, offsets, ratio, halo, limit_specific_ratios);
		}
		if constexpr (Physics_Traits<problem_t>::is_radiation_enabled) {
			LimitRadiationGroups(i, j, k, u, slope, offsets);
		}
	}

      public:
	explicit StateConservativeInterp(bool limit_specific_ratios = false) noexcept : limitSpecificRatios_(limit_specific_ratios) {}

	void interp(amrex::MultiFab const &crsemf, int ccomp, amrex::MultiFab &finemf, int fcomp, int ncomp, amrex::IntVect const &ng,
		    amrex::Geometry const &cgeom, amrex::Geometry const &fgeom, amrex::Box const &dest_domain, amrex::IntVect const &ratio,
		    amrex::Vector<amrex::BCRec> const &bcs, int bcomp) override
	{
		// Only apply physics-aware limiting to full cell-centered state fills; other component layouts
		// (e.g. derived diagnostics or sub-slice fills) fall back to AMReX's generic min/max limiter.
		if (ccomp != 0 || fcomp != 0 || ncomp != nc) {
			amrex::MFCellConsLinMinmaxLimitInterp::interp(crsemf, ccomp, finemf, fcomp, ncomp, ng, cgeom, fgeom, dest_domain, ratio, bcs, bcomp);
			return;
		}

		Offsets const offsets = ComputeCornerOffsets(ratio);
		amrex::IntVect halo(0);
		for (int d = 0; d < dim; ++d) {
			halo[d] = (ratio[d] > 1) ? 1 : 0;
		}
		amrex::Box const cdomain = cgeom.Domain();
		bool const limit_specific_ratios = limitSpecificRatios_;

#ifdef AMREX_USE_GPU
		if (amrex::Gpu::inLaunchRegion()) {
			amrex::IntVect const ngtmp = crsemf.nGrowVect() - halo;
			amrex::MultiFab slopes(crsemf.boxArray(), crsemf.DistributionMap(), dim * nc, crsemf.nGrowVect(),
					       amrex::MFInfo().SetArena(amrex::The_Async_Arena()));
			auto const crse = crsemf.const_arrays();
			auto const fine = finemf.arrays();
			auto const s = slopes.arrays();
			auto const cs = slopes.const_arrays();

			amrex::Gpu::AsyncVector<amrex::BCRec> d_bc(nc);
			amrex::BCRec const *pbc = d_bc.data();
			amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, bcs.begin() + bcomp, bcs.begin() + bcomp + nc, d_bc.begin());

			amrex::ParallelFor(crsemf, ngtmp, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
				amrex::mf_cell_cons_lin_interp_limit_minmax_llslope(i, j, k, s[box_no], crse[box_no], 0, nc, cdomain, ratio, pbc);
				LimitStateSlopes(i, j, k, crse[box_no], s[box_no], offsets, ratio, halo, limit_specific_ratios);
			});

			amrex::ParallelFor(finemf, ng, nc, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
				if (dest_domain.contains(i, j, k)) {
					amrex::mf_cell_cons_lin_interp(i, j, k, n, fine[box_no], 0, cs[box_no], crse[box_no], 0, nc, ratio);
				}
			});

			if (!amrex::Gpu::inNoSyncRegion()) {
				amrex::Gpu::streamSynchronize();
			}
			return;
		}
#endif
		{
			amrex::BCRec const *pbc = bcs.data() + bcomp;
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
			{
				amrex::FArrayBox work;
				for (amrex::MFIter mfi(finemf); mfi.isValid(); ++mfi) {
					amrex::Box const cbox = amrex::grow(crsemf[mfi].box(), -halo);
					amrex::Box const fbox = amrex::grow(mfi.validbox(), ng) & dest_domain;
					work.resize(cbox, dim * nc);
					auto const in = crsemf.const_array(mfi);
					auto const out = finemf.array(mfi);
					auto const s = work.array();
					auto const cs = work.const_array();

					amrex::LoopConcurrentOnCpu(cbox, [&](int i, int j, int k) noexcept {
						amrex::mf_cell_cons_lin_interp_limit_minmax_llslope(i, j, k, s, in, 0, nc, cdomain, ratio, pbc);
						LimitStateSlopes(i, j, k, in, s, offsets, ratio, halo, limit_specific_ratios);
					});

					if (ratio == amrex::IntVect(2)) {
						amrex::LoopConcurrentOnCpu(fbox, nc, [&](int i, int j, int k, int n) noexcept {
							amrex::mf_cell_cons_lin_interp(i, j, k, n, out, 0, cs, in, 0, nc, amrex::IntVect(2));
						});
					} else {
						amrex::LoopConcurrentOnCpu(fbox, nc, [&](int i, int j, int k, int n) noexcept {
							amrex::mf_cell_cons_lin_interp(i, j, k, n, out, 0, cs, in, 0, nc, ratio);
						});
					}
				}
			}
		}
	}
};

} // namespace quokka

#endif // STATE_CONSERVATIVE_INTERP_HPP_
