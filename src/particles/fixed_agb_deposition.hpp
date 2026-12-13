// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef FIXED_AGB_DEPOSITION_HPP_
#define FIXED_AGB_DEPOSITION_HPP_

/// \file fixed_agb_deposition.hpp
/// \brief Deposition of the continuous (AGB) return of one fixed source onto the mesh, and the matching source debit.
///
/// The release of a source is spread with the stellar-wind kernel of the chemical feedback (Wendland C2, radius 2
/// cells): the weights come from amrex::ParticleInterpolator::WendlandC2<2> and
/// quokka::ChemicalFeedbackUtils::depositWendland, called once per source; neither the kernel nor its normalization is
/// repeated here. Every contribution weight * amount[c] is rounded to an integer number of units of quantum[c] before
/// it is added, so sums over cells, sources and ranks are exact and independent of their order as long as they stay
/// below 2^52 units (see agbQuantum). The debit of a source is the sum of the units it actually deposited, so the mass
/// recorded in integer units pairs exactly with the scratch mesh. Conversion to densities and updates of floating-
/// point fields have their own rounding error.
///
/// 3D, double precision, one level. CGS units: amounts, quanta and particle masses in g. Component 0 is the total
/// returned mass, components 1 .. ncomp - 1 are tracked isotope masses.

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "AMReX_Array.H"
#include "AMReX_Array4.H"
#include "AMReX_Dim3.H"
#include "AMReX_GpuAtomic.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"
#include "particles/fixed_disk_sources.hpp"
#include "particles/particle_deposition.hpp"

namespace quokka::fixed_disk
{

inline constexpr int agb_stencil_width = amrex::ParticleInterpolator::WendlandC2<2>::stencil_width; // 5 cells
inline constexpr int agb_stencil_cells = agb_stencil_width * agb_stencil_width * agb_stencil_width; // 125 contributions per source
// Exclusive limit of every sum of units: integers below 2^52 are exact in a double, with a spare bit.
inline constexpr double agb_units_limit = 0x1.0p+52;
// Largest accepted |sum of kernel weights - 1| (125 normalized weights; rounding only).
inline constexpr double agb_weight_sum_tol = 1.0e-12;
// Largest number of sources agbQuantum budgets for.
inline constexpr std::size_t agb_max_sources = 100000;

namespace detail
{
// Integer number of quanta (as a double) nearest to the contribution weight * amount [g]; all arguments non-negative.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto agbUnits(double weight, double amount, double quantum) -> double { return std::round((weight * amount) / quantum); }
} // namespace detail

/// Deposit the release of source `p` into `scratch` and report its debit.
///
/// amount[c] [g] is the release of component c over the step and quantum[c] [g] its unit (finite, positive; one value
/// per component for all sources, see agbQuantum). For every cell of the kernel, round(weight * amount[c] / quantum[c])
/// units are added atomically to scratch(i, j, k, c), and debit[c] receives the sum of the units this source added.
/// The caller converts units to grams (units * quantum[c]) and passes debit[0] * quantum[0] to commitAGBDebit.
///
/// Returns false, with scratch and debit untouched, if anything is invalid: arguments, a non-finite position or mass,
/// a kernel whose weights are not finite, non-negative and normalized, a stencil outside scratch, a non-finite or
/// negative amount, a sum of units of 2^52 or more, or a mass debit (grams) above the current mass of the source.
/// Otherwise only scratch and debit are written; the particle and the live state are not touched.
///
/// Requirements on the caller: `p` lies in a valid cell of the tile behind `scratch`, which has at least 2 ghost cells
/// and at least ncomp components; the integer domain origin is zero; `amount`, `quantum` and `debit` point to ncomp
/// values each that are valid where this function runs (device memory inside a GPU kernel), and `debit` is private to
/// the source.
AMREX_GPU_DEVICE inline auto depositAGB(Particles::ParticleType const &p, amrex::GpuArray<amrex::Real, 3> const &plo,
					amrex::GpuArray<amrex::Real, 3> const &dxi, amrex::Array4<amrex::Real> const &scratch, double const *amount,
					double const *quantum, int ncomp, double *debit) -> bool
{
	static_assert(AMREX_SPACEDIM == 3 && std::is_same_v<amrex::Real, double>, "The fixed AGB deposition requires 3D and double precision.");
	if (ncomp < 1 || amount == nullptr || quantum == nullptr || debit == nullptr || scratch.nComp() < ncomp) {
		return false;
	}
	const double available = p.rdata(currentMass);
	if (!std::isfinite(available) || available < 0.0) {
		return false;
	}
	for (int d = 0; d < 3; ++d) { // the interpolator converts this value to an int
		if (!(std::abs((p.pos(d) - plo[d]) * dxi[d]) < 0x1.0p+30)) {
			return false;
		}
	}

	// Kernel weights of this source: unit mass and unit inverse volume deposited into a private stencil-sized array.
	const amrex::ParticleInterpolator::WendlandC2<2> interp(p, plo, dxi);
	const int i0 = interp.index[0];
	const int j0 = interp.index[1];
	const int k0 = interp.index[2];
	const int last = agb_stencil_width - 1;
	if (!std::isfinite(interp.inv_norm) || interp.inv_norm <= 0.0 || !scratch.contains(i0, j0, k0) || !scratch.contains(i0 + last, j0 + last, k0 + last)) {
		return false;
	}
	amrex::GpuArray<amrex::Real, agb_stencil_cells> storage{};
	const amrex::Array4<amrex::Real> weights(storage.data(), amrex::Dim3{.x = i0, .y = j0, .z = k0},
						 amrex::Dim3{.x = i0 + agb_stencil_width, .y = j0 + agb_stencil_width, .z = k0 + agb_stencil_width}, 1);
	const amrex::Real unit = 1.0; // unit mass and unit inverse volume: the deposited values are the weights themselves
	quokka::ChemicalFeedbackUtils::depositWendland(weights, interp, 0, unit, unit);
	double weight_sum = 0.0;
	for (int n = 0; n < agb_stencil_cells; ++n) {
		if (!std::isfinite(storage[n]) || storage[n] < 0.0) {
			return false;
		}
		weight_sum += storage[n];
	}
	if (!(std::abs(weight_sum - 1.0) <= agb_weight_sum_tol)) {
		return false;
	}

	// First pass: validate every component before anything is written.
	for (int c = 0; c < ncomp; ++c) {
		const double a = amount[c];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		const double q = quantum[c]; // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		if (!std::isfinite(a) || a < 0.0 || !std::isfinite(q) || q <= 0.0) {
			return false;
		}
		double units = 0.0;
		for (int n = 0; n < agb_stencil_cells; ++n) {
			units += detail::agbUnits(storage[n], a, q);
		}
		if (!(units < agb_units_limit) || (c == 0 && units * q > available)) { // the first test also rejects an overflowed sum
			return false;
		}
	}

	// Second pass: the same units, added to the mesh and summed into the debit.
	for (int c = 0; c < ncomp; ++c) {
		const double a = amount[c];  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		const double q = quantum[c]; // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		double units = 0.0;
		for (int kk = 0; kk < agb_stencil_width; ++kk) {
			for (int jj = 0; jj < agb_stencil_width; ++jj) {
				for (int ii = 0; ii < agb_stencil_width; ++ii) {
					const double u = detail::agbUnits(weights(i0 + ii, j0 + jj, k0 + kk), a, q);
					if (u > 0.0) {
						amrex::Gpu::Atomic::AddNoRet(&scratch(i0 + ii, j0 + jj, k0 + kk, c), u);
						units += u;
					}
				}
			}
		}
		debit[c] = units; // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
	}
	return true;
}

/// Subtract the mass actually deposited by a source, `massGrams` = debit[0] * quantum[0] of a successful depositAGB,
/// from its current mass. Call once per source and step; the birth mass and every other field stay as they are.
AMREX_GPU_DEVICE inline void commitAGBDebit(Particles::ParticleType &p, double massGrams) { p.rdata(currentMass) -= massGrams; }

/// Common quantum [g] of one component for a step in which each of `count` sources releases at most `maxMass` [g].
///
/// Reserve 64 units per source for rounding (125 cells, at most half a unit each) and
/// leave room for the normalization error and floating-point evaluation of the weights.
/// Quantization alone adds at most 62.5 quanta of error per source and component.
/// Returns 1 if maxMass is zero (nothing is released, any quantum serves), and 0 if maxMass is negative or not
/// finite, if count is zero or above agb_max_sources, or if the quantum is not a normal double.
inline auto agbQuantum(double maxMass, std::size_t count) -> double
{
	if (!std::isfinite(maxMass) || maxMass < 0.0) {
		return 0.0;
	}
	if (maxMass == 0.0) {
		return 1.0;
	}
	if (count == 0 || count > agb_max_sources) {
		return 0.0;
	}
	const double max_units =
	    ((agb_units_limit / static_cast<double>(count)) - 64.0) / (1.0 + 2.0 * agb_weight_sum_tol); // per source, before rounding; > 4e10
	const double lower = maxMass / max_units;							// smallest admissible quantum
	if (!std::isnormal(lower)) {
		return 0.0;
	}
	int exponent = 0;
	const double mantissa = std::frexp(lower, &exponent);			       // lower = mantissa 2^exponent, mantissa in [0.5, 1)
	const double q = std::ldexp(1.0, (mantissa == 0.5) ? exponent - 1 : exponent); // smallest power of two >= lower
	return (std::isnormal(q) && (maxMass / q) <= max_units) ? q : 0.0;
}

} // namespace quokka::fixed_disk

#endif // FIXED_AGB_DEPOSITION_HPP_
