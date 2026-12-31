#ifndef SELF_FORCE_KERNEL_HPP_
#define SELF_FORCE_KERNEL_HPP_

/// \file self_force_kernel.hpp
/// \brief Table lookup of the gravitational self-force a massive particle feels from its own
/// cloud-in-cell deposit near an AMR coarse/fine interface.
///
/// On a uniform grid the cloud-in-cell gather and the discrete gradient commute with the
/// Poisson inverse, so a particle exerts no force on itself. On an AMR hierarchy they do not
/// commute and a particle within a few cells of a refinement boundary feels a spurious force
/// that reaches 14x the physical force of a binary companion. Removing it with one extra
/// Poisson solve per particle works but is unaffordable.
///
/// Three exact properties make the self-force tabulatable at zero solve cost:
///
///  1. Poisson's equation is linear, so the self-force is exactly proportional to the particle
///     mass (measured: linear to 1 part in 10^12).
///  2. Made dimensionless as K = a h^2 / (G m), with h the cell size of the level the particle
///     is on, it depends only on the *local* coarse/fine geometry measured in cells, and not on
///     the box decomposition. This is the premise that would kill the whole idea, so it was
///     measured directly with the exact single-particle self-force, at a fixed particle
///     position half a cell from the interface: changing max_grid_size over 32, 24, 16, 8 and
///     blocking_factor over 8, 16 moves K by 7e-9 (worst 3.1e-7); halving and doubling the
///     resolution at fixed geometry in cells moves it by 2.1e-4 (2.3e-5 between the two finest);
///     doubling the domain size at fixed h moves it by 2.3e-5. The kernel is a function of the
///     coarse/fine geometry alone.
///  3. Both the deposition and the gather weights are linear in the particle's sub-cell offset,
///     so K is exactly bilinear in (deposit weights) x (gather weights) and hence exactly a
///     degree-2 polynomial in each of the three offsets. Three Lagrange nodes per offset
///     reconstruct it exactly.
///
/// The tabulated geometry is a single planar interface. It is fixed by which side the particle
/// is on, the cloud-in-cell base-cell index in the normal direction relative to the interface,
/// and -- on the fine side only -- the parity of each tangential base cell relative to the
/// coarse grid, because tangential translation by one coarse cell is an exact symmetry and
/// every coarse-cell edge and centre is a reflection plane.
///
/// Contributions from several interfaces are superposed. That is exact for parallel faces but
/// not where faces meet, so two more tables hold the correction at a convex edge
/// (exact - faces) and at a convex corner (exact - faces - edges) of a refined box. Any other
/// local pattern (concave or diagonal) falls back to the sum of faces, and selfAccel says so.
/// See the note on accuracy in AMRSimulation::subtractParticleSelfForceKernel.
///
/// The tables are generated offline by scripts/selfforce_kernel_gen.py (faces) and
/// scripts/selfforce_edge_corner_gen.py (edges and corners), and stored compressed in
/// self_force_tables.tar.gz, which CMake unpacks. Nothing here does any Poisson
/// solve.

#include "AMReX_Algorithm.H"
#include "AMReX_Array4.H"
#include "AMReX_Box.H"
#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_Math.H"
#include "AMReX_REAL.H"

#include "gravity/self_force_edge_corner_data.hpp"
#include "gravity/self_force_kernel_data.hpp"

namespace quokka::SelfForceKernel
{

using Real3 = amrex::GpuArray<amrex::Real, 3>;
using Int3 = amrex::GpuArray<int, 3>;

// Number of reals in one table block: 27 nodes x 3 components.
constexpr amrex::Long block_size = 81;

// Parity (0 or 1) of an index that may be negative.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto parity(const int i) noexcept -> int { return i - (2 * amrex::coarsen(i, 2)); }

// How far to look for a coarse/fine interface, in cells of the particle's own level. The range is
// set by a tolerance of 1e-3 on the self-force left uncorrected, relative to the mutual force of
// two equal masses 8 fine cells apart: 6 fine cells from a face the self-force is down to that
// value. On the coarse side the table ends earlier, at 3.5 coarse cells.
constexpr int scan_radius = 6;

// Number of ghost cells the masks need: the scan, plus two cells for a particle that has drifted
// out of its box.
constexpr int mask_ghost = scan_radius + 2;

// Device-resident view of the tables. Raw device pointers, so this is safe to capture by
// value in a GPU lambda.
struct TableView {
	amrex::Real const *fine = nullptr;
	amrex::Real const *coarse = nullptr;
	amrex::Real const *fine_edge = nullptr;
	amrex::Real const *fine_corner = nullptr;
	amrex::Real const *coarse_edge = nullptr;
	amrex::Real const *coarse_corner = nullptr;
};

// Lagrange basis on the normal nodes w_n = {0, 1/2, 1}.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void lagrangeNormal(const amrex::Real w, Real3 &L) noexcept
{
	L[0] = 2.0 * (w - 0.5) * (w - 1.0);
	L[1] = -4.0 * w * (w - 1.0);
	L[2] = 2.0 * w * (w - 0.5);
}

// Lagrange basis on the folded tangential nodes w_t = {0, 1/4, 1/2}.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void lagrangeTangential(const amrex::Real w, Real3 &L) noexcept
{
	L[0] = 8.0 * (w - 0.25) * (w - 0.5);
	L[1] = -16.0 * w * (w - 0.5);
	L[2] = 8.0 * w * (w - 0.25);
}

// Interpolate one block of 27 nodes x 3 components with the basis values of its three directions.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void interpolateBlock(amrex::Real const *block, Real3 const &La, Real3 const &Lb, Real3 const &Lc, Real3 &K) noexcept
{
	K[0] = 0.0;
	K[1] = 0.0;
	K[2] = 0.0;
	for (int a = 0; a < 3; ++a) {
		for (int b = 0; b < 3; ++b) {
			const amrex::Real wab = La[a] * Lb[b];
			for (int c = 0; c < 3; ++c) {
				const amrex::Real w = wab * Lc[c];
				amrex::Real const *v = block + static_cast<amrex::Long>((((a * 3) + b) * 3) + c) * 3;
				K[0] += w * v[0];
				K[1] += w * v[1];
				K[2] += w * v[2];
			}
		}
	}
}

// Reconstruct K in the local interface frame (normal, t1, t2) for one interface.
// on_fine_side selects the table; qn is the normal base-cell index relative to the interface;
// qt1/qt2 are the tangential parity classes (ignored on the coarse side); the weights are the
// cloud-in-cell weights, with the tangential ones already folded into [0, 1/2].
// Returns false, leaving K untouched, if the geometry falls outside the table.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto evaluate(const TableView tab, const bool on_fine_side, const int qn, const int qt1, const int qt2,
						       const amrex::Real wn, const amrex::Real wt1, const amrex::Real wt2, Real3 &K) noexcept -> bool
{
	amrex::Real const *block = nullptr;
	if (on_fine_side) {
		if (qn < fine_qn_lo || qn > fine_qn_hi) {
			return false;
		}
		block = tab.fine + static_cast<amrex::Long>((((qn - fine_qn_lo) * 2 + qt1) * 2) + qt2) * block_size;
	} else {
		if (qn < coarse_qn_lo || qn > coarse_qn_hi) {
			return false;
		}
		block = tab.coarse + static_cast<amrex::Long>(qn - coarse_qn_lo) * block_size;
	}

	Real3 Ln{};
	Real3 L1{};
	Real3 L2{};
	lagrangeNormal(wn, Ln);
	lagrangeTangential(wt1, L1);
	lagrangeTangential(wt2, L2);

	interpolateBlock(block, Ln, L1, L2, K);
	return true;
}

// Fold a tangential cloud-in-cell weight into [0, 1/2] using the reflection symmetry about
// every coarse-cell edge and centre. Returns the sign that the tangential force component in
// that direction picks up.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto foldTangential(amrex::Real &w) noexcept -> amrex::Real
{
	if (w > 0.5) {
		w = 1.0 - w;
		return -1.0;
	}
	return 1.0;
}

// One face of the refined box, seen from the particle. q and w are the cloud-in-cell base-cell
// index and weight measured from the face, positive into the box; sigma is +1 if the box lies on
// the upper side of the face.
struct BoxFace {
	bool found = false;
	int q = 0;
	amrex::Real w = 0.0;
	amrex::Real sigma = 0.0;
};

enum class BoxStatus : int {
	planar,	    // at most one face direction is near: the planar kernels alone are enough
	applied,    // faces, edges and corners were added to accel
	unsupported // the refined region near the particle is not a box
};

// Self-acceleration of a particle near an edge or corner of a refined box: faces + edges +
// corners. Does nothing unless the refined region near the particle is a box with faces in at
// least two directions within the range of the edge table.
//
// refined(i, j, k) says whether a cell belongs to the refined region. cell, base and wgt are the
// particle's own cell and its cloud-in-cell base cell and weight.
template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto boxAccel(const TableView tab, const bool on_fine_side, F const &refined, Int3 const &cell, Int3 const &base,
						       Real3 const &wgt, const amrex::Real pref, Real3 &accel) noexcept -> BoxStatus
{
	const int edge_lo = on_fine_side ? fine_edge_q_lo : coarse_edge_q_lo;
	const int edge_hi = on_fine_side ? fine_edge_q_hi : coarse_edge_q_hi;
	const int corner_lo = on_fine_side ? fine_corner_q_lo : coarse_corner_q_lo;
	const int corner_hi = on_fine_side ? fine_corner_q_hi : coarse_corner_q_hi;

	// The refined cell nearest to the particle. A particle registered on the refined level is
	// inside the region or has just drifted out of it, by less than one cell; a coarse particle
	// can be anywhere within the reach of the tables, including diagonally outside an edge.
	Int3 anchor{cell[0], cell[1], cell[2]};
	if (!refined(cell[0], cell[1], cell[2])) {
		const int reach = on_fine_side ? 1 : -coarse_edge_q_lo;
		int best = 3 * reach * reach + 1;
		for (int k = -reach; k <= reach; ++k) {
			for (int j = -reach; j <= reach; ++j) {
				for (int i = -reach; i <= reach; ++i) {
					const int dist = i * i + j * j + k * k;
					if (dist < best && refined(cell[0] + i, cell[1] + j, cell[2] + k)) {
						best = dist;
						anchor[0] = cell[0] + i;
						anchor[1] = cell[1] + j;
						anchor[2] = cell[2] + k;
					}
				}
			}
		}
		if (best > 3 * reach * reach) {
			return BoxStatus::planar;
		}
	}

	// Walk from there to the faces of the box, no further than scan_radius from the particle. A
	// face out of reach is as good as absent.
	Int3 box_lo{0, 0, 0};
	Int3 box_hi{0, 0, 0};
	amrex::GpuArray<amrex::GpuArray<BoxFace, 2>, 3> face{};
	int n_near = 0;
	for (int d = 0; d < 3; ++d) {
		bool near = false;
		for (int side = 0; side < 2; ++side) {
			const int step = (side == 0) ? -1 : 1;
			Int3 idx{anchor[0], anchor[1], anchor[2]};
			int last = anchor[d]; // last refined cell
			bool found = false;
			for (int i = last + step; amrex::Math::abs(i - cell[d]) <= scan_radius; i += step) {
				idx[d] = i;
				if (!refined(idx[0], idx[1], idx[2])) {
					found = true;
					break;
				}
				last = i;
			}
			// Without a face the box goes on. One more cell is enough for the comparison below,
			// whose first sample can lie that far out: it stands for a coarse cell that the
			// walk has reached.
			(side == 0 ? box_lo : box_hi)[d] = found ? last : last + step;
			if (!found) {
				continue;
			}
			// With u = base + wgt + 1/2 the particle's coordinate in cells, U - 1/2 is
			// base + wgt - last at the lower face and last - base - wgt at the upper one.
			BoxFace &f = face[d][side];
			f.found = true;
			if (side == 0) {
				f.sigma = 1.0;
				f.q = base[d] - last;
				f.w = wgt[d];
			} else {
				f.sigma = -1.0;
				f.q = last - base[d] - (wgt[d] > 0.0 ? 1 : 0);
				f.w = (wgt[d] > 0.0) ? 1.0 - wgt[d] : 0.0;
			}
			near = near || (f.q >= edge_lo && f.q <= edge_hi);
		}
		n_near += near ? 1 : 0;
	}

	// Compare the refinement pattern in reach of the tables with that box. Refinement is made of
	// whole coarse cells, so on the fine side one sample per coarse cell is enough.
	const int reach = on_fine_side ? fine_edge_q_hi + 1 : -coarse_edge_q_lo;
	const int stride = on_fine_side ? 2 : 1;
	Int3 start{0, 0, 0};
	for (int d = 0; d < 3; ++d) {
		start[d] = amrex::coarsen(cell[d] - reach, stride) * stride;
	}
	for (int k = start[2]; k <= cell[2] + reach; k += stride) {
		for (int j = start[1]; j <= cell[1] + reach; j += stride) {
			for (int i = start[0]; i <= cell[0] + reach; i += stride) {
				// box_lo and box_hi are cells of the particle's level; the fine-side sample is
				// the lower cell of its coarse cell, which lies inside the box if any part does.
				const bool in_box = i >= box_lo[0] && i <= box_hi[0] && j >= box_lo[1] && j <= box_hi[1] && k >= box_lo[2] && k <= box_hi[2];
				if (in_box != refined(i, j, k)) {
					return BoxStatus::unsupported;
				}
			}
		}
	}
	if (n_near < 2) {
		return BoxStatus::planar;
	}

	// A coarse particle sees a face only if it is inside the box in the other directions, and
	// an edge only if it is inside in the third. "Inside" is decided per cloud-in-cell piece
	// (q >= 0), as in scripts/selfforce_edge_corner_gen.py: the tables depend on it. Outside in
	// direction d, only the nearer of the two opposite faces counts.
	amrex::GpuArray<bool, 3> inside{true, true, true};
	if (!on_fine_side) {
		for (int d = 0; d < 3; ++d) {
			const bool out_lo = face[d][0].found && face[d][0].q < 0;
			const bool out_hi = face[d][1].found && face[d][1].q < 0;
			inside[d] = !out_lo && !out_hi;
			if (out_lo) {
				face[d][1].found = false;
			} else if (out_hi) {
				face[d][0].found = false;
			}
		}
	}

	// Folded weight, reflection sign and parity class of each direction, for use as a
	// direction along a face or an edge.
	Real3 wt{wgt[0], wgt[1], wgt[2]};
	Real3 st{0.0, 0.0, 0.0};
	Int3 qt{0, 0, 0};
	for (int d = 0; d < 3; ++d) {
		st[d] = foldTangential(wt[d]);
		qt[d] = on_fine_side ? parity(base[d] + 1) : 0;
	}

	Real3 K{};
	Real3 La{};
	Real3 Lb{};
	Real3 Lc{};

	for (int d = 0; d < 3; ++d) {
		const int t1 = (d + 1) % 3;
		const int t2 = (d + 2) % 3;
		if (!inside[t1] || !inside[t2]) {
			continue;
		}
		for (auto const &f : face[d]) {
			if (f.found && evaluate(tab, on_fine_side, f.q, qt[t1], qt[t2], f.w, wt[t1], wt[t2], K)) {
				accel[d] += pref * f.sigma * K[0];
				accel[t1] += pref * st[t1] * K[1];
				accel[t2] += pref * st[t2] * K[2];
			}
		}
	}

	for (int k = 0; k < 3; ++k) { // direction along the edge
		if (!inside[k]) {
			continue;
		}
		for (int pair = 0; pair < 4; ++pair) {
			int a = (k + 1) % 3;
			int b = (k + 2) % 3;
			BoxFace fa = face[a][pair % 2];
			BoxFace fb = face[b][pair / 2];
			if (!fa.found || !fb.found) {
				continue;
			}
			if (fa.q > fb.q) {
				amrex::Swap(a, b);
				amrex::Swap(fa, fb);
			}
			if (fa.q < edge_lo || fb.q > edge_hi) {
				continue;
			}
			const int ia = fa.q - edge_lo;
			const int ib = fb.q - edge_lo;
			int block = (ib * (ib + 1) / 2) + ia;
			if (on_fine_side) {
				block = (2 * block) + qt[k];
			}
			lagrangeNormal(fa.w, La);
			lagrangeNormal(fb.w, Lb);
			lagrangeTangential(wt[k], Lc);
			interpolateBlock((on_fine_side ? tab.fine_edge : tab.coarse_edge) + static_cast<amrex::Long>(block) * block_size, La, Lb, Lc, K);
			accel[a] += pref * fa.sigma * K[0];
			accel[b] += pref * fb.sigma * K[1];
			accel[k] += pref * st[k] * K[2];
		}
	}

	for (int triple = 0; triple < 8; ++triple) {
		Int3 dir{0, 1, 2};
		amrex::GpuArray<BoxFace, 3> f{face[0][triple % 2], face[1][(triple / 2) % 2], face[2][triple / 4]};
		if (!f[0].found || !f[1].found || !f[2].found) {
			continue;
		}
		for (int pass = 0; pass < 3; ++pass) { // sort by q: (0,1), (1,2), (0,1)
			const int n = pass % 2;
			if (f[n].q > f[n + 1].q) {
				amrex::Swap(f[n], f[n + 1]);
				amrex::Swap(dir[n], dir[n + 1]);
			}
		}
		if (f[0].q < corner_lo || f[2].q > corner_hi) {
			continue;
		}
		const int ia = f[0].q - corner_lo;
		const int ib = f[1].q - corner_lo;
		const int ic = f[2].q - corner_lo;
		const int block = (ic * (ic + 1) * (ic + 2) / 6) + (ib * (ib + 1) / 2) + ia;
		lagrangeNormal(f[0].w, La);
		lagrangeNormal(f[1].w, Lb);
		lagrangeNormal(f[2].w, Lc);
		interpolateBlock((on_fine_side ? tab.fine_corner : tab.coarse_corner) + static_cast<amrex::Long>(block) * block_size, La, Lb, Lc, K);
		for (int n = 0; n < 3; ++n) {
			accel[dir[n]] += pref * f[n].sigma * K[n];
		}
	}
	return BoxStatus::applied;
}

// Total self-acceleration of a particle at pos, summed over every planar coarse/fine interface
// within scan_radius, with the corrections of boxAccel near an edge or corner. Zero solves:
// about a thousand integer mask lookups at most, plus one 27-node polynomial evaluation per face,
// edge and corner in range.
//
// Returns true if the refined region near the particle is not a box, so that only the sum of
// faces was used.
//
// mask_self  : 1 where the particle's own level has valid cells or where the cell is outside
//              the physical domain, 0 where a coarser level is the finest. Pass have_self =
//              false on level 0.
// mask_fine  : 1 where the next finer level covers the cell, 0 otherwise. Pass have_fine =
//              false on the finest level.
// domain     : this level's domain, grown by at least mask_ghost in the periodic directions.
//              Beyond a physical boundary the refinement pattern is continued unchanged, so
//              that the boundary is not mistaken for a face.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto selfAccel(const TableView tab, const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &pos,
							const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &plo,
							const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &dxinv, const amrex::Array4<const int> &mask_self,
							const bool have_self, const amrex::Array4<const int> &mask_fine, const bool have_fine,
							const amrex::Box &domain, const amrex::Real pref, Real3 &accel) noexcept -> bool
{
	accel[0] = 0.0;
	accel[1] = 0.0;
	accel[2] = 0.0;

	// Cell containing the particle, and the cloud-in-cell base cell / weight per direction.
	Int3 cell{0, 0, 0};
	Int3 base{0, 0, 0};
	Real3 wgt{0.0, 0.0, 0.0};
	for (int d = 0; d < 3; ++d) {
		const amrex::Real V = (pos[d] - plo[d]) * dxinv[d];
		cell[d] = static_cast<int>(amrex::Math::floor(V));
		const amrex::Real l = V - 0.5;
		base[d] = static_cast<int>(amrex::Math::floor(l));
		wgt[d] = l - static_cast<amrex::Real>(base[d]);
	}

	// Near an edge or corner of a refined box, boxAccel does all the work for that kind of
	// interface; otherwise the planar kernels below do.
	amrex::GpuArray<bool, 2> done{!have_self, !have_fine};
	bool unsupported = false;
	for (int kind = 0; kind < 2; ++kind) {
		if (done[kind]) {
			continue;
		}
		auto const &mask = (kind == 0) ? mask_self : mask_fine;
		auto const refined = [&](int i, int j, int k) noexcept -> bool {
			return mask(amrex::Clamp(i, domain.smallEnd(0), domain.bigEnd(0)), amrex::Clamp(j, domain.smallEnd(1), domain.bigEnd(1)),
				    amrex::Clamp(k, domain.smallEnd(2), domain.bigEnd(2))) == 1;
		};
		const BoxStatus status = boxAccel(tab, kind == 0, refined, cell, base, wgt, pref, accel);
		done[kind] = (status == BoxStatus::applied);
		unsupported = unsupported || (status == BoxStatus::unsupported);
	}

	// Whether the particle's own cell is inside the refined region, for each kind of interface.
	// Between the drift and the second kick of a leapfrog step the particles have not been
	// redistributed, so a particle that has just crossed an interface is still registered on
	// the level it came from and sits a fraction of a cell outside it. That is exactly the
	// moment the self-force is largest, so the lookup has to handle it: the geometry is the
	// same cloud-in-cell piece seen from the other side of the interface, and the same table
	// entry describes it, because the deposit and gather still use the registered level's
	// grid and are still linear in the sub-cell offset.
	const int here_self = have_self ? mask_self(cell[0], cell[1], cell[2]) : 0;
	const int here_fine = have_fine ? mask_fine(cell[0], cell[1], cell[2]) : 0;

	for (int d = 0; d < 3; ++d) {
		const int t1 = (d + 1) % 3;
		const int t2 = (d + 2) % 3;

		// The folded tangential offsets do not depend on which interface is found.
		amrex::Real wt1 = wgt[t1];
		amrex::Real wt2 = wgt[t2];
		const amrex::Real s1 = foldTangential(wt1);
		const amrex::Real s2 = foldTangential(wt2);

		Int3 idx{cell[0], cell[1], cell[2]};
		for (int sweep = 0; sweep < 2; ++sweep) {
			const int step = (sweep == 0) ? 1 : -1;

			// Two kinds of interface can be met walking outwards in this direction: the
			// edge of the particle's own level (the particle is then on the fine side),
			// and the edge of the next finer level (the particle is on the coarse side).
			// Both are looked for, and every one found contributes; a particle sitting
			// between two interfaces therefore gets the superposition of their kernels.
			for (int kind = 0; kind < 2; ++kind) {
				const bool on_fine_side = (kind == 0);
				if (done[kind]) {
					continue;
				}

				// Walk outwards until the "inside the refined region" indicator flips.
				// For the own-level interface that indicator is mask_self, for the finer
				// level's edge it is mask_fine; in both cases 1 means refined.
				const int here = on_fine_side ? here_self : here_fine;
				bool found = false;
				amrex::Real x_if = 0.0;
				amrex::Real sigma = 0.0;
				for (int m = 1; m <= scan_radius; ++m) {
					idx[d] = cell[d] + (m * step);
					const int there = on_fine_side ? mask_self(idx[0], idx[1], idx[2]) : mask_fine(idx[0], idx[1], idx[2]);
					if (there != here) {
						found = true;
						// The refined region is ahead of us when we started outside it
						// and behind us when we started inside it. This is what lets
						// the same table entry serve a particle that has drifted just
						// past the interface but is still registered on its old level.
						const bool refined_is_ahead = (here == 0);
						sigma = ((step > 0) == refined_is_ahead) ? 1.0 : -1.0;
						x_if = static_cast<amrex::Real>((step > 0) ? idx[d] : idx[d] + 1);
						break;
					}
				}
				idx[d] = cell[d];
				if (!found) {
					continue;
				}

				// Normal coordinate measured from the interface plane, positive into the
				// refined region, in cells of the particle's own level.
				const amrex::Real U = sigma * (((pos[d] - plo[d]) * dxinv[d]) - x_if);
				const int qn = static_cast<int>(amrex::Math::floor(U - 0.5));
				const amrex::Real wn = U - 0.5 - static_cast<amrex::Real>(qn);

				// Tangential parity classes. The reflection planes of the coarse grid
				// sit at even own-level indices (levels are aligned to the domain and
				// the refinement ratio is 2), so the class is set by the parity of the
				// base-cell index + 1.
				const int qt1 = on_fine_side ? parity(base[t1] + 1) : 0;
				const int qt2 = on_fine_side ? parity(base[t2] + 1) : 0;

				Real3 K{};
				if (!evaluate(tab, on_fine_side, qn, qt1, qt2, wn, wt1, wt2, K)) {
					continue;
				}
				accel[d] += pref * sigma * K[0];
				accel[t1] += pref * s1 * K[1];
				accel[t2] += pref * s2 * K[2];
			}
		}
	}
	return unsupported;
}

} // namespace quokka::SelfForceKernel

#endif // SELF_FORCE_KERNEL_HPP_
