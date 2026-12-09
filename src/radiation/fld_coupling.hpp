#ifndef FLD_COUPLING_HPP_ // NOLINT
#define FLD_COUPLING_HPP_
// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file fld_coupling.hpp
/// \brief The implicit flux-limited diffusion (FLD) radiation solver of src/radiation/fld, as used by QuokkaSimulation when
/// RadSystem_Traits<problem_t>::use_fld is true.
///
/// The solver works in units with a_r = c = 1. Quokka passes it time in units of fldTimeUnit (seconds), lengths in units
/// of c * fldTimeUnit, temperatures in K, and energy densities in units of a_r (erg cm^-3 K^-4), so that the radiation
/// energy density is (T_rad / 1 K)^4. Opacities become sigma = rho kappa c fldTimeUnit (optical depth per unit length),
/// heat capacities C = (d e_int / dT) / a_r, and velocities v / c. The solver evaluates the problem's opacities
/// (RadSystem<problem_t>::ComputePlanckOpacity and ComputeFluxMeanOpacity) at every temperature it tries, through
/// FLDOpacity.

#include <AMReX_Config.H>

#if AMREX_SPACEDIM == 3

#include <array>
#include <memory>

#include "AMReX_BoxArray.H"
#include "AMReX_DistributionMapping.H"
#include "AMReX_Geometry.H"
#include "AMReX_REAL.H"
#include "AMReX_RealBox.H"
#include "AMReX_Vector.H"

#include "AMReX_Array4.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_IntVect.H"

#include "radiation/fld/RadiationMaterialImpl.H"
#include "radiation/radiation_system.hpp"

// Gpu::StreamOrderedRegion (AMReX PR #6296) keeps the GPU loops of a region in program order without host syncs.
#if __has_include(<AMReX_GpuSequencer.H>)
#include <AMReX_GpuSequencer.H>
#define QUOKKA_HAVE_STREAM_ORDERED_REGION 1
#endif

namespace quokka
{

#ifdef QUOKKA_HAVE_STREAM_ORDERED_REGION
using FLDStreamOrderedRegion = amrex::Gpu::StreamOrderedRegion;
#else
/// Without amrex::Gpu::StreamOrderedRegion, AMReX's default stream synchronization applies; the results are the same.
struct FLDStreamOrderedRegion {};
#endif

/// The opacity model of the FLD solver: the problem's Planck- and flux-mean opacities at the cell's gas density, times
/// the fraction of the gas that carries the opacity (RadSystem::ComputeOpacityWeight, 1 by default); these are the two
/// per-cell parameters. dsigma_P/dT is a centred difference with relative step `derivative_step` (a tabulated opacity is
/// interpolated, so its derivative is piecewise constant between table points).
template <typename problem_t> struct FLDOpacity {
	static constexpr int ncomp = 2; // gas density [g cm^-3], opacity weight
	amrex::Real length_unit = 1.0;	// [cm]
	amrex::Real derivative_step = 1.0e-3;

	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto planck(amrex::Array4<amrex::Real const> const &params, amrex::IntVect const &cell,
									   amrex::Real T, amrex::Real &dsigma_dT) const noexcept -> amrex::Real
	{
		const amrex::Real rho = params(cell, 0);
		const amrex::Real scale = rho * length_unit * params(cell, 1);
		const amrex::Real h = derivative_step * T;
		const amrex::Real sigma_hi = scale * RadSystem<problem_t>::ComputePlanckOpacity(rho, T + h);
		const amrex::Real sigma_lo = scale * RadSystem<problem_t>::ComputePlanckOpacity(rho, T - h);
		dsigma_dT = (sigma_hi - sigma_lo) / (2.0 * h);
		return scale * RadSystem<problem_t>::ComputePlanckOpacity(rho, T);
	}

	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto flux(amrex::Array4<amrex::Real const> const &params, amrex::IntVect const &cell,
									 amrex::Real T) const noexcept -> amrex::Real
	{
		const amrex::Real rho = params(cell, 0);
		return rho * length_unit * params(cell, 1) * RadSystem<problem_t>::ComputeFluxMeanOpacity(rho, T);
	}
};

/// The FLD solver for the current AMR hierarchy, rebuilt when the grids change (its composite topology and AMG
/// hierarchy depend on them).
template <typename Opacity> class FLDSolverCache
{
      public:
	using Solver = quokka::fld::BasicRadiationMaterialSolver<Opacity>;

	/// The solver for these grids; `length_unit` scales the geometry to the solver's units.
	auto get(amrex::Vector<amrex::Geometry> const &geom, amrex::Vector<amrex::BoxArray> const &grids, amrex::Vector<amrex::DistributionMapping> const &dmap,
		 amrex::Vector<amrex::IntVect> const &ref_ratio, amrex::Real length_unit, quokka::fld::RadiationMaterialOptions const &options,
		 Opacity const &opacity) -> Solver &
	{
		const int nlevels = static_cast<int>(grids.size());
		bool rebuild = (solver_ == nullptr) || (static_cast<int>(hierarchy_->grids.size()) != nlevels);
		for (int lev = 0; !rebuild && lev < nlevels; ++lev) {
			rebuild = (hierarchy_->grids[lev] != grids[lev]) || (hierarchy_->dmap[lev] != dmap[lev]);
		}
		if (rebuild) {
			solver_.reset(); // it refers to the hierarchy
			hierarchy_ = std::make_unique<quokka::fld::DiffusionHierarchy>();
			for (int lev = 0; lev < nlevels; ++lev) {
				amrex::RealBox const &box = geom[lev].ProbDomain();
				std::array<amrex::Real, AMREX_SPACEDIM> lo{};
				std::array<amrex::Real, AMREX_SPACEDIM> hi{};
				for (int d = 0; d < AMREX_SPACEDIM; ++d) {
					lo[d] = box.lo(d) / length_unit;
					hi[d] = box.hi(d) / length_unit;
				}
				amrex::Array<int, AMREX_SPACEDIM> periodic{};
				for (int d = 0; d < AMREX_SPACEDIM; ++d) {
					periodic[d] = geom[lev].isPeriodic(d) ? 1 : 0;
				}
				hierarchy_->geom.emplace_back(geom[lev].Domain(), amrex::RealBox(lo, hi), geom[lev].Coord(), periodic);
				hierarchy_->grids.push_back(grids[lev]);
				hierarchy_->dmap.push_back(dmap[lev]);
				if (lev + 1 < nlevels) {
					hierarchy_->ref_ratio.push_back(ref_ratio[lev]);
				}
			}
			quokka::fld::validate_hierarchy(*hierarchy_);
			solver_ = std::make_unique<Solver>(*hierarchy_, options, opacity);
			++rebuilds_;
		}
		return *solver_;
	}

	[[nodiscard]] auto hierarchy() const -> quokka::fld::DiffusionHierarchy const & { return *hierarchy_; }
	[[nodiscard]] auto rebuilds() const -> int { return rebuilds_; }

      private:
	std::unique_ptr<quokka::fld::DiffusionHierarchy> hierarchy_;
	std::unique_ptr<Solver> solver_;
	int rebuilds_ = 0;
};

} // namespace quokka

#endif // AMREX_SPACEDIM == 3
#endif // FLD_COUPLING_HPP_
