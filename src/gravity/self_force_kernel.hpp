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
/// every coarse-cell edge and centre is a reflection plane. Contributions from several
/// interfaces (a refined box has faces, edges and corners) are superposed; see the note on
/// accuracy in AMRSimulation::subtractParticleSelfForceKernel.
///
/// The table is generated offline by scripts/selfforce_kernel_gen.py and lives in
/// self_force_kernel_data.hpp. Nothing here does any Poisson solve.

#include "AMReX_Array4.H"
#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_Math.H"
#include "AMReX_REAL.H"

#include "gravity/self_force_kernel_data.hpp"

namespace quokka::SelfForceKernel
{

// How far to look for a coarse/fine interface, in cells of the particle's own level. Must not
// exceed the number of ghost cells in the masks built by buildSelfForceMasks(), and caps the
// table range actually used: beyond ~10 cells the kernel is below 1e-4 of a typical physical
// particle-particle force, which is why truncating here is harmless.
constexpr int scan_radius = 12;

// Device-resident view of the two tables. Raw device pointers, so this is safe to capture by
// value in a GPU lambda.
struct TableView {
	amrex::Real const *fine = nullptr;
	amrex::Real const *coarse = nullptr;
};

// Lagrange basis on the normal nodes w_n = {0, 1/2, 1}.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void lagrangeNormal(const amrex::Real w, amrex::Real *L) noexcept
{
	L[0] = 2.0 * (w - 0.5) * (w - 1.0);
	L[1] = -4.0 * w * (w - 1.0);
	L[2] = 2.0 * w * (w - 0.5);
}

// Lagrange basis on the folded tangential nodes w_t = {0, 1/4, 1/2}.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void lagrangeTangential(const amrex::Real w, amrex::Real *L) noexcept
{
	L[0] = 8.0 * (w - 0.25) * (w - 0.5);
	L[1] = -16.0 * w * (w - 0.5);
	L[2] = 8.0 * w * (w - 0.25);
}

// Reconstruct K in the local interface frame (normal, t1, t2) for one interface.
// on_fine_side selects the table; qn is the normal base-cell index relative to the interface;
// qt1/qt2 are the tangential parity classes (ignored on the coarse side); the weights are the
// cloud-in-cell weights, with the tangential ones already folded into [0, 1/2].
// Returns false, leaving K untouched, if the geometry falls outside the table.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto evaluate(const TableView tab, const bool on_fine_side, const int qn, const int qt1, const int qt2,
						       const amrex::Real wn, const amrex::Real wt1, const amrex::Real wt2, amrex::Real *K) noexcept -> bool
{
	amrex::Real const *block = nullptr;
	if (on_fine_side) {
		if (qn < fine_qn_lo || qn > fine_qn_hi) {
			return false;
		}
		block = tab.fine + static_cast<long>((((qn - fine_qn_lo) * 2 + qt1) * 2 + qt2)) * 81;
	} else {
		if (qn < coarse_qn_lo || qn > coarse_qn_hi) {
			return false;
		}
		block = tab.coarse + static_cast<long>(qn - coarse_qn_lo) * 81;
	}

	amrex::Real Ln[3];
	amrex::Real L1[3];
	amrex::Real L2[3];
	lagrangeNormal(wn, Ln);
	lagrangeTangential(wt1, L1);
	lagrangeTangential(wt2, L2);

	K[0] = 0.0;
	K[1] = 0.0;
	K[2] = 0.0;
	for (int a = 0; a < 3; ++a) {
		for (int b = 0; b < 3; ++b) {
			const amrex::Real wab = Ln[a] * L1[b];
			for (int c = 0; c < 3; ++c) {
				const amrex::Real w = wab * L2[c];
				amrex::Real const *v = block + static_cast<long>(((a * 3) + b) * 3 + c) * 3;
				K[0] += w * v[0];
				K[1] += w * v[1];
				K[2] += w * v[2];
			}
		}
	}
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

// Total self-acceleration of a particle at pos, summed over every planar coarse/fine interface
// within scan_radius. Zero solves: two integer mask lookups per candidate cell plus one
// 27-node polynomial evaluation per interface found.
//
// mask_self  : 1 where the particle's own level has valid cells or where the cell is outside
//              the physical domain, 0 where a coarser level is the finest. Pass have_self =
//              false on level 0.
// mask_fine  : 1 where the next finer level covers the cell, 0 otherwise. Pass have_fine =
//              false on the finest level.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void selfAccel(const TableView tab, const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &pos,
							const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &plo,
							const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &dxinv, const amrex::Array4<const int> &mask_self,
							const bool have_self, const amrex::Array4<const int> &mask_fine, const bool have_fine,
							const amrex::Real pref, amrex::Real *accel) noexcept
{
	accel[0] = 0.0;
	accel[1] = 0.0;
	accel[2] = 0.0;

	// Cell containing the particle, and the cloud-in-cell base cell / weight per direction.
	int cell[3] = {0, 0, 0};
	int base[3] = {0, 0, 0};
	amrex::Real wgt[3] = {0.0, 0.0, 0.0};
	for (int d = 0; d < 3; ++d) {
		const amrex::Real V = (pos[d] - plo[d]) * dxinv[d];
		cell[d] = static_cast<int>(amrex::Math::floor(V));
		const amrex::Real l = V - 0.5;
		base[d] = static_cast<int>(amrex::Math::floor(l));
		wgt[d] = l - static_cast<amrex::Real>(base[d]);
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

		int idx[3] = {cell[0], cell[1], cell[2]};
		for (int sweep = 0; sweep < 2; ++sweep) {
			const int step = (sweep == 0) ? 1 : -1;

			// Two kinds of interface can be met walking outwards in this direction: the
			// edge of the particle's own level (the particle is then on the fine side),
			// and the edge of the next finer level (the particle is on the coarse side).
			// Both are looked for, and every one found contributes; a particle sitting
			// between two interfaces therefore gets the superposition of their kernels.
			for (int kind = 0; kind < 2; ++kind) {
				const bool on_fine_side = (kind == 0);
				if (on_fine_side && !have_self) {
					continue;
				}
				if (!on_fine_side && !have_fine) {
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
				const int qt1 = on_fine_side ? ((base[t1] + 1) & 1) : 0;
				const int qt2 = on_fine_side ? ((base[t2] + 1) & 1) : 0;

				amrex::Real K[3];
				if (!evaluate(tab, on_fine_side, qn, qt1, qt2, wn, wt1, wt2, K)) {
					continue;
				}
				accel[d] += pref * sigma * K[0];
				accel[t1] += pref * s1 * K[1];
				accel[t2] += pref * s2 * K[2];
			}
		}
	}
}

} // namespace quokka::SelfForceKernel

#endif // SELF_FORCE_KERNEL_HPP_
