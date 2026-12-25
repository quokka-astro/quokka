// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef QUOKKA_RADIATION_INTERPOLATION_HPP_
#define QUOKKA_RADIATION_INTERPOLATION_HPP_

#include <cmath>

#include "AMReX_GpuAsyncArray.H"
#include "AMReX_MFInterp_C.H"
#include "AMReX_MFInterpolater.H"
#include "AMReX_MultiFab.H"
#include "radiation/radiation_system.hpp"

namespace quokka
{
// Component-wise extrema do not bound |F|/(cE). Also, subtracting a very small
// positive minimum from E can round to E, so the nominal lower bound can be zero.
// Limit the slopes before prolongation, on both ghost fills and new valid cells.
template <typename problem_t> class RadiationInterp final : public amrex::MFCellConsLinMinmaxLimitInterp
{
	using RT = RadSystem<problem_t>;
	using R = amrex::Real;
	using State = amrex::GpuArray<R, 4>;
	static constexpr int dim = AMREX_SPACEDIM;
	static constexpr int nc = Physics_Indices<problem_t>::nvarTotal_cc;
	static_assert(RT::numRadVars_ == 4);

	using Slopes = amrex::GpuArray<State, dim>;
	using Offsets = amrex::GpuArray<amrex::GpuArray<R, 2>, dim>;

	// The realizable set is convex. An affine reconstruction therefore only
	// needs testing at the outermost child centers, even for a partial fill.
	AMREX_GPU_HOST_DEVICE static auto admissible(State const &u, Slopes const &du, Offsets const &offsets, R theta) noexcept -> bool
	{
		constexpr R floor = RT::Erad_floor_;
		for (unsigned int corner = 0; corner < (1U << Offsets::size()); ++corner) {
			State v = u;
			for (int d = 0; d < dim; ++d) {
				int const side = static_cast<int>((corner >> static_cast<unsigned int>(d)) & 1U);
				R const x = offsets[d][side];
				for (int n = 0; n < 4; ++n) {
					v[n] += x * (theta * du[d][n]);
				}
			}
			// Never raise the minimum above the parent. The primitive
			// conversion needs strictly positive E even with a zero floor.
			R const ce = RT::c_light_ * v[0];
			bool const validEnergy = v[0] > 0 && v[0] >= amrex::min(u[0], floor) && ce > 0 && std::isfinite(ce);
			if (!validEnergy) {
				return false;
			}
			// Normalize before squaring so that very small moments do not
			// underflow. Reject large components before dividing by tiny E.
			R f2 = 0;
			for (int n = 1; n < 4; ++n) {
				if (!(std::abs(v[n]) <= ce)) {
					return false;
				}
				R const f = v[n] / ce;
				f2 += f * f;
			}
			if (!(f2 <= 1)) {
				return false;
			}
		}
		return true;
	}

	AMREX_GPU_HOST_DEVICE static void limit(int i, int j, int k, amrex::Array4<R const> const &parent, amrex::Array4<R> const &slope,
						Offsets const &offsets) noexcept
	{
		for (int g = 0; g < RT::nGroups_; ++g) {
			int const start = RT::radEnergy_index + RT::numRadVars_ * g;
			State u{};
			Slopes du{};
			for (int n = 0; n < 4; ++n) {
				u[n] = parent(i, j, k, start + n);
				for (int d = 0; d < dim; ++d) {
					du[d][n] = slope(i, j, k, start + n + d * nc);
				}
			}
			if (admissible(u, du, offsets, 1)) {
				continue;
			}

			// Bisect only for a failing group, resolving the slope fraction
			// to 2^-20. Sharing it across all siblings conserves each moment.
			R lo = 0;
			R hi = 1;
			for (int it = 0; it < 20; ++it) {
				R const mid = (lo + hi) * R{0.5};
				if (admissible(u, du, offsets, mid)) {
					lo = mid;
				} else {
					hi = mid;
				}
			}
			// Check the rounded slopes in the same order as the final
			// interpolation. Fall back to the parent for the entire group.
			for (auto &axis : du) {
				for (auto &value : axis) {
					value = lo > 0 ? lo * value : R{0};
				}
			}
			bool const useSlopes = lo > 0 && admissible(u, du, offsets, 1);
			for (int d = 0; d < dim; ++d) {
				for (int n = 0; n < 4; ++n) {
					slope(i, j, k, start + n + d * nc) = useSlopes ? du[d][n] : R{0};
				}
			}
		}
	}

      public:
	void interp(amrex::MultiFab const &coarse, int ccomp, amrex::MultiFab &fine, int fcomp, int ncomp, amrex::IntVect const &ng,
		    amrex::Geometry const &cgeom, amrex::Geometry const &fgeom, amrex::Box const &dest, amrex::IntVect const &ratio,
		    amrex::Vector<amrex::BCRec> const &bcs, int bcomp) override
	{
		// Quokka passes the entire cell-centered state for coarse-to-fine
		// fills. Other component layouts have no known radiation offsets.
		if (ccomp != 0 || fcomp != 0 || ncomp != nc) {
			amrex::MFCellConsLinMinmaxLimitInterp::interp(coarse, ccomp, fine, fcomp, ncomp, ng, cgeom, fgeom, dest, ratio, bcs, bcomp);
			return;
		}

		// Match AMReX's child offsets and coarse stencil, including
		// directions in which there is no refinement.
		Offsets offsets{};
		amrex::IntVect halo(0);
		for (int d = 0; d < dim; ++d) {
			halo[d] = ratio[d] > 1 ? 1 : 0;
			offsets[d][0] = R{0.5} / ratio[d] - R{0.5};
			offsets[d][1] = (ratio[d] - R{0.5}) / ratio[d] - R{0.5};
		}

		// On the CPU match the original per-box scratch allocation and threading.
#ifdef AMREX_USE_GPU
		if (!amrex::Gpu::inLaunchRegion())
#endif
		{
			auto const domain = cgeom.Domain();
			auto const *pbc = bcs.data() + bcomp;
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
			{
				amrex::FArrayBox work;
				for (amrex::MFIter it(fine); it.isValid(); ++it) {
					auto const cb = amrex::grow(coarse[it].box(), -halo);
					auto const fb = amrex::grow(it.validbox(), ng) & dest;
					work.resize(cb, dim * nc);
					auto const in = coarse.const_array(it);
					auto const out = fine.array(it);
					auto const s = work.array();
					auto const cs = work.const_array();
					amrex::LoopConcurrentOnCpu(cb, [&](int i, int j, int k) noexcept {
						amrex::mf_cell_cons_lin_interp_limit_minmax_llslope(i, j, k, s, in, 0, nc, domain, ratio, pbc);
						limit(i, j, k, in, s, offsets);
					});
					// Dispatch once per box so AMReX can fold the index and offset
					// calculations for the common 2:1 refinement ratio.
					if (ratio == amrex::IntVect(2)) {
						amrex::LoopConcurrentOnCpu(fb, nc, [&](int i, int j, int k, int n) noexcept {
							amrex::mf_cell_cons_lin_interp(i, j, k, n, out, 0, cs, in, 0, nc, amrex::IntVect(2));
						});
					} else {
						amrex::LoopConcurrentOnCpu(fb, nc, [&](int i, int j, int k, int n) noexcept {
							amrex::mf_cell_cons_lin_interp(i, j, k, n, out, 0, cs, in, 0, nc, ratio);
						});
					}
				}
			}
			return;
		}
#ifdef AMREX_USE_GPU
		// Reuse AMReX's exact min/max stencil and prolongation kernels.
		// Only the radiation slopes of a failing group change.
		amrex::MultiFab slopes(coarse.boxArray(), coarse.DistributionMap(), dim * nc, coarse.nGrowVect(),
				       amrex::MFInfo().SetArena(amrex::The_Async_Arena()));
		auto const domain = cgeom.Domain();
		auto const in = coarse.const_arrays();
		auto const out = fine.arrays();
		auto const s = slopes.arrays();
		auto const cs = slopes.const_arrays();
		amrex::Gpu::AsyncArray<amrex::BCRec> const bc(bcs.data() + bcomp, nc);
		auto const *pbc = bc.data();
		amrex::ParallelFor(coarse, coarse.nGrowVect() - halo, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
			amrex::mf_cell_cons_lin_interp_limit_minmax_llslope(i, j, k, s[b], in[b], 0, nc, domain, ratio, pbc);
			limit(i, j, k, in[b], s[b], offsets);
		});
		amrex::ParallelFor(fine, ng, nc, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k, int n) noexcept {
			if (dest.contains(i, j, k)) {
				amrex::mf_cell_cons_lin_interp(i, j, k, n, out[b], 0, cs[b], in[b], 0, nc, ratio);
			}
		});
		if (!amrex::Gpu::inNoSyncRegion()) {
			amrex::Gpu::streamSynchronize();
		}
#endif
	}
};
} // namespace quokka
#endif
