// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef MF_SPECIFIC_BOUNDED_INTERP_HPP_
#define MF_SPECIFIC_BOUNDED_INTERP_HPP_
/// \file MFSpecificBoundedInterp.hpp
/// \brief Conservative linear coarse-to-fine interpolation that also bounds specific quantities.

#include <algorithm>
#include <cmath>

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

namespace quokka
{

/// \brief Shrink the limited slopes of coarse cell (i,j,k) so that no fine cell gets a ratio q = u_m / u_rho
/// outside the range of q over the coarse cell and its neighbours.
///
/// The slopes of all components are multiplied by one factor beta in [0, 1], so the interpolation stays
/// conservative and keeps the linear-combination property of the slope vector. For a fine-cell offset x, the bound
/// (m + beta dm) <= q_max (rho + beta drho) is linear in beta, so each bound gives beta directly. The fine-cell
/// values are linear in the offset, so the bounds need only be checked at the corners of the offset box.
///
/// The ratio components are those in [m0_lo, m0_lo + m0_n) and [m1_lo, m1_lo + m1_n). Nothing is done where a
/// density in the stencil is not positive, or where a component index lies outside [0, ncomp).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void bound_specific_slopes(int i, int j, int k, amrex::Array4<amrex::Real> const &slope,
								    amrex::Array4<amrex::Real const> const &u, int ncomp, amrex::IntVect const &ratio, int dens,
								    int m0_lo, int m0_n, int m1_lo, int m1_n) noexcept
{
	if (dens < 0 || dens >= ncomp) {
		return;
	}
	int const ilim = ratio[0] > 1 ? 1 : 0;
#if AMREX_SPACEDIM >= 2
	int const jlim = ratio[1] > 1 ? 1 : 0;
#else
	int const jlim = 0;
#endif
#if AMREX_SPACEDIM == 3
	int const klim = ratio[2] > 1 ? 1 : 0;
#else
	int const klim = 0;
#endif

	amrex::Real rho_min = u(i, j, k, dens);
	for (int koff = -klim; koff <= klim; ++koff) {
		for (int joff = -jlim; joff <= jlim; ++joff) {
			for (int ioff = -ilim; ioff <= ilim; ++ioff) {
				rho_min = amrex::min(rho_min, u(i + ioff, j + joff, k + koff, dens));
			}
		}
	}
	if (!(rho_min > amrex::Real(0))) {
		return;
	}

	// largest fine-cell offset from the coarse-cell centre, in units of the coarse cell width
	amrex::Real const hx = amrex::Real(ratio[0] - 1) / amrex::Real(2 * ratio[0]);
#if AMREX_SPACEDIM >= 2
	amrex::Real const hy = amrex::Real(ratio[1] - 1) / amrex::Real(2 * ratio[1]);
#else
	amrex::Real const hy = 0;
#endif
#if AMREX_SPACEDIM == 3
	amrex::Real const hz = amrex::Real(ratio[2] - 1) / amrex::Real(2 * ratio[2]);
#else
	amrex::Real const hz = 0;
#endif
	// fine-cell change of component n at offset (ox, oy, oz); the slope array holds AMREX_SPACEDIM slopes per component
	auto const change = [&](int n, amrex::Real ox, amrex::Real oy, amrex::Real oz) -> amrex::Real {
		amrex::ignore_unused(oy, oz);
		return AMREX_D_TERM(ox * slope(i, j, k, n), +oy * slope(i, j, k, n + ncomp), +oz * slope(i, j, k, n + 2 * ncomp));
	};

	amrex::Real const rho_c = u(i, j, k, dens);
	amrex::Real beta = amrex::Real(1);

	for (int range = 0; range < 2; ++range) {
		int const lo = (range == 0) ? m0_lo : m1_lo;
		int const n = (range == 0) ? m0_n : m1_n;
		for (int m = lo; m < lo + n; ++m) {
			if (m < 0 || m >= ncomp || m == dens) {
				continue;
			}
			amrex::Real const m_c = u(i, j, k, m);
			amrex::Real q_min = m_c / rho_c;
			amrex::Real q_max = q_min;
			for (int koff = -klim; koff <= klim; ++koff) {
				for (int joff = -jlim; joff <= jlim; ++joff) {
					for (int ioff = -ilim; ioff <= ilim; ++ioff) {
						amrex::Real const q = u(i + ioff, j + joff, k + koff, m) / u(i + ioff, j + joff, k + koff, dens);
						q_min = amrex::min(q_min, q);
						q_max = amrex::max(q_max, q);
					}
				}
			}
			// headroom of the coarse value; non-negative up to rounding
			amrex::Real const room_hi = amrex::max(q_max * rho_c - m_c, amrex::Real(0));
			amrex::Real const room_lo = amrex::max(m_c - q_min * rho_c, amrex::Real(0));

			for (int sz = -klim; sz <= klim; sz += 2) {
				for (int sy = -jlim; sy <= jlim; sy += 2) {
					for (int sx = -ilim; sx <= ilim; sx += 2) {
						amrex::Real const ox = sx * hx;
						amrex::Real const oy = sy * hy;
						amrex::Real const oz = sz * hz;
						amrex::Real const drho = change(dens, ox, oy, oz);
						amrex::Real const dm = change(m, ox, oy, oz);
						amrex::Real const a_hi = dm - q_max * drho; // (m + beta dm) <= q_max (rho + beta drho)
						if (a_hi * beta > room_hi) {
							beta = room_hi / a_hi;
						}
						amrex::Real const a_lo = q_min * drho - dm; // (m + beta dm) >= q_min (rho + beta drho)
						if (a_lo * beta > room_lo) {
							beta = room_lo / a_lo;
						}
					}
				}
			}
		}
	}

	if (beta < amrex::Real(1)) {
		beta = amrex::max(beta, amrex::Real(0));
		for (int ns = 0; ns < AMREX_SPACEDIM * ncomp; ++ns) {
			slope(i, j, k, ns) *= beta;
		}
	}
}

/// \brief Conservative linear interpolation with the min/max-limited slope vector of
/// amrex::MFCellConsLinMinmaxLimitInterp, further limited so that fine cells get no new extrema of specific
/// quantities (velocity, specific internal energy, mass fractions).
///
/// Limiting the conserved components one at a time does not bound their ratios: where the density slope pulls a fine
/// cell toward a low density while the momentum slope does not, the fine-cell velocity can exceed every coarse
/// velocity by orders of magnitude. This interpolater scales all slopes of a coarse cell by one factor so that every
/// ratio component divided by the density stays within its range over the coarse cell and its neighbours. The
/// interpolation stays conservative for every component.
///
/// The component indices are those of the state, counted from the first component passed to interp(), so the caller
/// must use this interpolater only for fills that start at state component 0 (AMRSimulation::getAmrInterpolaterCellCentered
/// falls back to method 1 otherwise). Fills with fewer components than the hydro state are not bounded.
class MFSpecificBoundedInterp : public amrex::MFCellConsLinMinmaxLimitInterp
{
      public:
	MFSpecificBoundedInterp(int density_index, int ratio0_first, int ratio0_count, int ratio1_first, int ratio1_count)
	    : dens_(density_index), m0_lo_(ratio0_first), m0_n_(ratio0_count), m1_lo_(ratio1_first), m1_n_(ratio1_count)
	{
	}

	void interp(amrex::MultiFab const &crsemf, int ccomp, amrex::MultiFab &finemf, int fcomp, int nc, amrex::IntVect const &ng,
		    amrex::Geometry const &cgeom, amrex::Geometry const & /*fgeom*/, amrex::Box const &dest_domain, amrex::IntVect const &ratio,
		    amrex::Vector<amrex::BCRec> const &bcs, int bcomp) override
	{
		amrex::Box const cdomain = cgeom.Domain();

		amrex::IntVect minus1;
		for (int dim = 0; dim < AMREX_SPACEDIM; dim++) {
			minus1[dim] = (ratio[dim] > 1) ? -1 : 0;
		}
		amrex::IntVect const ngtmp = crsemf.nGrowVect() + minus1;

		amrex::MultiFab crse_tmp(crsemf.boxArray(), crsemf.DistributionMap(), AMREX_SPACEDIM * nc, crsemf.nGrowVect(),
					 amrex::MFInfo().SetArena(amrex::The_Async_Arena()));
		auto const &crse = crsemf.const_arrays();
		auto const &tmp = crse_tmp.arrays();
		auto const &ctmp = crse_tmp.const_arrays();
		auto const &fine = finemf.arrays();

		amrex::Gpu::AsyncVector<amrex::BCRec> d_bc(nc);
		amrex::BCRec const *pbc = d_bc.data();
		amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, bcs.begin() + bcomp, bcs.begin() + bcomp + nc, d_bc.begin());

		// the ratio bounds use component indices relative to ccomp, and apply only to fills of the whole hydro state;
		// a fill with fewer components (e.g. a radiation-only MultiFab) gets the plain min/max-limited interpolation
		bool const bounded = nc >= std::max({dens_ + 1, m0_lo_ + m0_n_, m1_lo_ + m1_n_});
		int const dens = bounded ? dens_ : -1;
		int const m0_lo = m0_lo_;
		int const m0_n = m0_n_;
		int const m1_lo = m1_lo_;
		int const m1_n = m1_n_;

		amrex::ParallelFor(crsemf, ngtmp, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k) noexcept {
			amrex::Array4<amrex::Real const> const u(crse[box_no], ccomp);
			amrex::mf_cell_cons_lin_interp_limit_minmax_llslope(i, j, k, tmp[box_no], crse[box_no], ccomp, nc, cdomain, ratio, pbc);
			bound_specific_slopes(i, j, k, tmp[box_no], u, nc, ratio, dens, m0_lo, m0_n, m1_lo, m1_n);
		});

		amrex::ParallelFor(finemf, ng, nc, [=] AMREX_GPU_DEVICE(int box_no, int i, int j, int k, int n) noexcept {
			if (dest_domain.contains(i, j, k)) {
				amrex::mf_cell_cons_lin_interp(i, j, k, n, fine[box_no], fcomp, ctmp[box_no], crse[box_no], ccomp, nc, ratio);
			}
		});

		if (!amrex::Gpu::inNoSyncRegion()) {
			amrex::Gpu::streamSynchronize();
		}
	}

      private:
	int dens_;
	int m0_lo_;
	int m0_n_;
	int m1_lo_;
	int m1_n_;
};

} // namespace quokka

#endif // MF_SPECIFIC_BOUNDED_INTERP_HPP_
