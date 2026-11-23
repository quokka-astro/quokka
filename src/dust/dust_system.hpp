#ifndef DUST_SYSTEM_HPP_ // NOLINT
#define DUST_SYSTEM_HPP_
//==============================================================================
// TwoMomentRad - a radiation transport library for patch-based AMR codes
// Copyright 2020 Benjamin Wibking.
// Released under the MIT license. See LICENSE file included in the GitHub repo.
//==============================================================================
/// \file dust_system.hpp
/// \brief Defines a class for solving the dust Euler equations.
///

#include "AMReX_MultiFab.H"
#include "AMReX_iMultiFab.H"
#include "dust/DustState.hpp"
#include "dust/GrainSizeDistribution.hpp"
#include "dust/dustRiemannSolver.hpp"
#include "physics_info.hpp"
#include "util/ArrayView.hpp"
#include <algorithm>

template <typename problem_t> class DustSystem
{
      public:
	static constexpr int nscalars_ = Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int nHydroScalars_ = Physics_NumVars::numHydroVars + nscalars_;
	static constexpr int numDustVars_ = Physics_Indices<problem_t>::numDustVarsPerGroup; // number of dust variables for each dust group

	enum consVarIndex { // NOLINT
		density_index = Physics_Indices<problem_t>::hydroFirstIndex,
		x1Momentum_index,
		x2Momentum_index,
		x3Momentum_index,
		energy_index,
		internalEnergy_index, // auxiliary internal energy (rho * e)
		scalar0_index	      // first passive scalar (only present if nscalars > 0!)
	};

	enum primVarIndex { // NOLINT
		primDensity_index = 0,
		x1Velocity_index,
		x2Velocity_index,
		x3Velocity_index,
		pressure_index,
		primEint_index,	   // auxiliary internal energy (rho * e)
		primScalar0_index, // first passive scalar (only present if nscalars > 0!)
	};

	enum dustVarIndex { // NOLINT
		dustDensity_index = Physics_Indices<problem_t>::dustFirstIndex,
		x1DustMomentum_index,
		x2DustMomentum_index,
		x3DustMomentum_index
	};

	static constexpr int primDustFirstIndex = primScalar0_index + nscalars_;
	enum primDustVarIndex { primDustDensity_index = primDustFirstIndex, x1DustVelocity_index, x2DustVelocity_index, x3DustVelocity_index }; // NOLINT

	// Minimum and maximum grain mass for each dust group.
	using GrainMassBounds = amrex::GpuArray<amrex::Real, 2 * Physics_Traits<problem_t>::nDustGroups>;
	static void FlagInvalidGsdCells(amrex::MultiFab const &state, amrex::iMultiFab &flags, GrainMassBounds bounds);
	template <FluxDir DIR>
	static void ReconstructGsdInterfaces(amrex::MultiFab const &primitive, amrex::MultiFab &left, amrex::MultiFab &right, int nghost, int order,
					     GrainMassBounds bounds);

	// compute dust fluxes for all dust groups
	template <FluxDir DIR>
	AMREX_GPU_DEVICE static void ComputeDustFluxes(quokka::Array4View<amrex::Real, DIR> &x1Flux, quokka::Array4View<const amrex::Real, DIR> &x1LeftState,
						       quokka::Array4View<const amrex::Real, DIR> &x1RightState, int i, int j, int k);
};

template <typename problem_t> void DustSystem<problem_t>::FlagInvalidGsdCells(amrex::MultiFab const &state, amrex::iMultiFab &flags, GrainMassBounds bounds)
{
	auto const u = state.const_arrays();
	auto const flag = flags.arrays();
	amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
		for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
			int const n = Physics_Indices<problem_t>::dustFirstIndex + g * numDustVars_;
			amrex::Real const rho = u[box](i, j, k, n);
			amrex::Real const number = u[box](i, j, k, n + 4);
			bool valid = std::isfinite(rho) && std::isfinite(number) && rho >= 0 && number >= 0 && ((rho == 0) == (number == 0)) &&
				     (number == 0 || quokka::dust::gsd::detail::IsMeanMassInBounds(rho / number, bounds[2 * g], bounds[2 * g + 1]));
			for (int d = 1; d <= 3; ++d) {
				amrex::Real const momentum = u[box](i, j, k, n + d);
				valid = valid && std::isfinite(momentum) && (rho > 0 || momentum == 0);
			}
			if (!valid) {
				flag[box](i, j, k) = 1;
			}
		}
	});
}

template <typename problem_t>
template <FluxDir DIR>
void DustSystem<problem_t>::ReconstructGsdInterfaces(amrex::MultiFab const &primitive, amrex::MultiFab &left, amrex::MultiFab &right, int nghost, int order,
						     GrainMassBounds bounds)
{
	auto const qArray = primitive.const_arrays();
	auto const lArray = left.arrays();
	auto const rArray = right.arrays();
	amrex::ParallelFor(primitive, amrex::IntVect(nghost), [=] AMREX_GPU_DEVICE(int box, int i0, int j0, int k0) {
		quokka::Array4View<amrex::Real const, DIR> q(qArray[box]);
		quokka::Array4View<amrex::Real, DIR> l(lArray[box]);
		quokka::Array4View<amrex::Real, DIR> r(rArray[box]);
		auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i0, j0, k0);
		for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
			int const n = primDustFirstIndex + g * numDustVars_;
			amrex::GpuArray<amrex::Real, 5> slope{};
			if (order == 2 && q(i, j, k, n) > 0) {
				for (int v = 0; v < 5; ++v) {
					amrex::Real const dl = q(i, j, k, n + v) - q(i - 1, j, k, n + v);
					amrex::Real const dr = q(i + 1, j, k, n + v) - q(i, j, k, n + v);
					if ((dl > 0 && dr > 0) || (dl < 0 && dr < 0)) {
						slope[v] = std::copysign(std::min(std::abs(dl), std::abs(dr)), dl);
					}
				}
			}
			amrex::Real const rho = q(i, j, k, n);
			amrex::Real const number = q(i, j, k, n + 4);
			amrex::GpuArray<amrex::Real, 3> const constraintValue{number, rho - bounds[2 * g] * number, bounds[2 * g + 1] * number - rho};
			amrex::GpuArray<amrex::Real, 3> const constraintSlope{slope[4], slope[0] - bounds[2 * g] * slope[4],
									      bounds[2 * g + 1] * slope[4] - slope[0]};
			amrex::Real theta = 1;
			for (int c = 0; c < 3; ++c) {
				if (std::abs(constraintSlope[c]) > 0) {
					theta = std::min(theta, 2 * std::max(static_cast<amrex::Real>(0), constraintValue[c]) / std::abs(constraintSlope[c]));
				}
			}
			// Disable moment slopes for roundoff-level violations of the grain mass bounds.
			if (number > 0 && (rho / number < bounds[2 * g] || rho / number > bounds[2 * g + 1])) {
				theta = 0;
			}
			// Limit the two moments together; velocities retain their minmod slopes.
			for (int v = 0; v < 5; ++v) {
				amrex::Real const factor = (v == 0 || v == 4) ? theta : 1;
				amrex::Real const delta = 0.5 * factor * slope[v];
				l(i + 1, j, k, n + v) = q(i, j, k, n + v) + delta;
				r(i, j, k, n + v) = q(i, j, k, n + v) - delta;
			}
		}
	});
}

template <typename problem_t>
template <FluxDir DIR>
AMREX_GPU_DEVICE void DustSystem<problem_t>::ComputeDustFluxes(quokka::Array4View<amrex::Real, DIR> &x1Flux,
							       quokka::Array4View<const amrex::Real, DIR> &x1LeftState,
							       quokka::Array4View<const amrex::Real, DIR> &x1RightState, int i, int j, int k)
{
	for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
		// gather left- and right- density for dust
		const double dust_rho_L = x1LeftState(i, j, k, primDustDensity_index + numDustVars_ * g);
		const double dust_rho_R = x1RightState(i, j, k, primDustDensity_index + numDustVars_ * g);

		// assign normal component of velocity according to DIR
		int dust_velN_index = x1DustVelocity_index + numDustVars_ * g;
		int dust_velV_index = x2DustVelocity_index + numDustVars_ * g;
		int dust_velW_index = x3DustVelocity_index + numDustVars_ * g;

		if constexpr (DIR == FluxDir::X1) {
			dust_velN_index = x1DustVelocity_index + numDustVars_ * g;
			dust_velV_index = x2DustVelocity_index + numDustVars_ * g;
			dust_velW_index = x3DustVelocity_index + numDustVars_ * g;
		} else if constexpr (DIR == FluxDir::X2) {
#if (AMREX_SPACEDIM == 2)
			dust_velN_index = x2DustVelocity_index + numDustVars_ * g;
			dust_velV_index = x1DustVelocity_index + numDustVars_ * g;
			dust_velW_index = x3DustVelocity_index + numDustVars_ * g; // unchanged in 2D
#endif
#if (AMREX_SPACEDIM == 3)
			dust_velN_index = x2DustVelocity_index + numDustVars_ * g;
			dust_velV_index = x3DustVelocity_index + numDustVars_ * g;
			dust_velW_index = x1DustVelocity_index + numDustVars_ * g;
#endif
		} else if constexpr (DIR == FluxDir::X3) {
			dust_velN_index = x3DustVelocity_index + numDustVars_ * g;
			dust_velV_index = x1DustVelocity_index + numDustVars_ * g;
			dust_velW_index = x2DustVelocity_index + numDustVars_ * g;
		}

		quokka::DustState dust_sL{};
		dust_sL.rho = dust_rho_L;
		dust_sL.u = x1LeftState(i, j, k, dust_velN_index);
		dust_sL.v = x1LeftState(i, j, k, dust_velV_index);
		dust_sL.w = x1LeftState(i, j, k, dust_velW_index);

		quokka::DustState dust_sR{};
		dust_sR.rho = dust_rho_R;
		dust_sR.u = x1RightState(i, j, k, dust_velN_index);
		dust_sR.v = x1RightState(i, j, k, dust_velV_index);
		dust_sR.w = x1RightState(i, j, k, dust_velW_index);

		if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			dust_sL.numberDensity = x1LeftState(i, j, k, primDustFirstIndex + 4 + numDustVars_ * g);
			dust_sR.numberDensity = x1RightState(i, j, k, primDustFirstIndex + 4 + numDustVars_ * g);
		}

		// solve the dust Riemann problem in canonical form (i.e., where the x-dir is the normal direction)
		auto dust_F_canonical = quokka::Riemann::dustRiemannSolver<problem_t, numDustVars_>(dust_sL, dust_sR);

		quokka::valarray<double, numDustVars_> dust_F = dust_F_canonical;

		// permute dust momentum components according to flux direction DIR
		dust_F[dust_velN_index - numDustVars_ * g - nHydroScalars_] = dust_F_canonical[x1DustMomentum_index - nHydroScalars_];
		dust_F[dust_velV_index - numDustVars_ * g - nHydroScalars_] = dust_F_canonical[x2DustMomentum_index - nHydroScalars_];
		dust_F[dust_velW_index - numDustVars_ * g - nHydroScalars_] = dust_F_canonical[x3DustMomentum_index - nHydroScalars_];

		// copy all dust flux components to the flux array
		for (int nc = 0; nc < numDustVars_; ++nc) {
			AMREX_ASSERT(!std::isnan(dust_F[nc])); // check dust flux is valid
			x1Flux(i, j, k, Physics_Indices<problem_t>::dustFirstIndex + nc + numDustVars_ * g) = dust_F[nc];
		}
	}
}

#endif // DUST_SYSTEM_HPP_