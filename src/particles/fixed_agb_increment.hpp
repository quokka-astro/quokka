// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef FIXED_AGB_INCREMENT_HPP_
#define FIXED_AGB_INCREMENT_HPP_

/// \file fixed_agb_increment.hpp
/// \brief Continuous (AGB) return of one simple stellar population over one step, from a cumulative response table.
///
/// The mass released over the age interval (age0, age1] is birthMass [F(age1, Z) - F(age0, Z)], evaluated by the table
/// as the integral of its per-segment slopes (View::massIncrement, View::isoIncrement), never as a difference of two
/// cumulative values. Nothing is extrapolated, clamped, renormalized or defaulted: an input outside the table or a
/// release above the available mass is an error. CGS units: ages [s], masses [g], metallicity as a mass fraction.

#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "particles/ssp_response_table.hpp"

namespace quokka::fixed_disk
{

// Release of one source over one step.
struct Release {
	double mass = 0.0;	      // total returned gas mass [g]
	std::vector<double> isotopes; // ejected mass of every tracked isotope of the table, in table order [g]
};

/// Release of a source of birth mass `birthMass` [g] and metallicity `metallicity` over the ages (age0, age1] [s].
/// `availableMass` [g] is the mass the source can still give, in [0, birthMass]. Returns an empty string and fills `out`
/// on success; otherwise returns the reason and leaves `out` unchanged. age0 == age1 is a valid step that releases nothing.
/// Precondition: `view` is the host view of a validated table that outlives the call.
inline auto agbIncrement(ssp_response::View const &view, double age0, double age1, double metallicity, double birthMass, double availableMass, Release &out)
    -> std::string
{
	if (!std::isfinite(age0) || !std::isfinite(age1) || !std::isfinite(metallicity) || !std::isfinite(birthMass) || !std::isfinite(availableMass)) {
		return "AGB increment: ages, metallicity, birth mass and available mass must be finite.";
	}
	if (age0 > age1) {
		return std::format("AGB increment: the age interval is reversed (age0 = {} s > age1 = {} s).", age0, age1);
	}
	if (!view.inDomain(age0, metallicity) || !view.inDomain(age1, metallicity)) {
		return std::format("AGB increment: ages [{}, {}] s at metallicity {} lie outside the response table (no extrapolation; a table with one "
				   "metallicity node requires exactly that value).",
				   age0, age1, metallicity);
	}
	if (!(birthMass > 0.0) || availableMass < 0.0 || availableMass > birthMass) {
		return std::format("AGB increment: need birth mass > 0 and available mass in [0, birth mass]; got {} g and {} g.", birthMass, availableMass);
	}

	Release r;
	r.mass = birthMass * view.massIncrement(age0, age1, metallicity);
	if (!std::isfinite(r.mass) || r.mass < 0.0 || r.mass > availableMass) {
		return std::format("AGB increment: the release of {} g is not a finite value in [0, available mass = {} g].", r.mass, availableMass);
	}
	// Isotope budget of the table (sum_i dF_i <= dF_mass within its tolerance), carried over to the release. A value above
	// the budget is reported before it is summed.
	const double budget = r.mass * (1.0 + ssp_response::isotope_budget_rtol);
	r.isotopes.resize(static_cast<std::size_t>(view.nIso));
	double iso_sum = 0.0;
	for (int i = 0; i < view.nIso; ++i) {
		const double m = birthMass * view.isoIncrement(i, age0, age1, metallicity);
		if (!std::isfinite(m) || m < 0.0 || m > budget) {
			return std::format("AGB increment: isotope {} releases {} g, not a finite value in [0, {} g] (total release within the table's "
					   "isotope budget tolerance).",
					   i, m, budget);
		}
		r.isotopes[static_cast<std::size_t>(i)] = m;
		iso_sum += m;
	}
	if (iso_sum > budget) {
		return std::format("AGB increment: the isotopes release {} g in total, above the total release of {} g beyond the table's isotope budget "
				   "tolerance.",
				   iso_sum, r.mass);
	}
	out = std::move(r);
	return {};
}

} // namespace quokka::fixed_disk

#endif // FIXED_AGB_INCREMENT_HPP_
