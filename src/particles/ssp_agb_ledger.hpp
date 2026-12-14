// SPDX-License-Identifier: MIT
#ifndef SSP_AGB_LEDGER_HPP_
#define SSP_AGB_LEDGER_HPP_

/// \file ssp_agb_ledger.hpp
/// \brief Source-side AGB yields from one or more coeval populations, before spatial deposition.
///
/// A single SSP has a common clock, metallicity and surviving fraction. Its return per gram of
/// birth mass is common to every source, including the smaller residual particle. Keep the
/// immutable initial catalogue separate from this model ledger. Realized mesh debits, wind
/// coupling and other channels require a separate transaction at the point of deposition.

#include "particles/fixed_stellar_sources.hpp"
#include "particles/ssp_agb_increment.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

#include <string>
#include <vector>

namespace quokka::fixed_disk
{
namespace detail
{
// Every rank must take the same branch, including when just one rank has a bad restart.
inline auto allValid(bool local) -> bool
{
	int valid = local ? 1 : 0;
	amrex::ParallelDescriptor::ReduceIntMin(valid);
	return valid != 0;
}

inline auto sameText(std::string const &local) -> bool
{
	auto n = static_cast<amrex::Long>(local.size());
	amrex::ParallelDescriptor::Bcast(&n, 1);
	std::string reference = local;
	reference.resize(static_cast<std::size_t>(n));
	amrex::ParallelDescriptor::Bcast(reference.data(), reference.size());
	return allValid(reference == local);
}
} // namespace detail

class AGBLedger
{
      public:
	// Collective. Caller supplies a validated table, an explicit layout and an explanation of
	// which earlier losses the initial surviving fraction already includes. The catalogue and
	// table are immutable and must outlive this ledger. Times are elapsed seconds since t=0.
	AGBLedger(std::reference_wrapper<Population const> disk, std::reference_wrapper<ssp_response::DeviceTable const> table) : disk_(disk), table_(table) {}

	// A null checkpoint denotes a fresh start. A restart must agree with the external clock.
	// Replay from the initial stellar age also validates the full saved isotope vector.
	[[nodiscard]] auto initialize(std::vector<std::string> const &layout, std::string const &survival, double elapsed,
				      YAML::Node const *checkpoint = nullptr) -> std::string
	{
		auto const &model = table_.get().table();
		auto const &disk = disk_.get();
		const auto view = table_.get().hostView();
		const auto named = [](std::string const &s) { return s.find_first_not_of(" \t\n\r") != std::string::npos; };
		const bool valid = !ready_ && !disk_.get().rows().empty() && named(survival) && named(model.model_id) && named(model.covers) &&
				   named(model.provenance) && layout == model.isotopes && std::ranges::all_of(layout, named) && std::isfinite(elapsed) &&
				   elapsed >= 0. && (checkpoint != nullptr || elapsed == 0.) && disk.groupCount() > 0;
		if (!detail::allValid(valid)) {
			return "invalid AGB source, model, isotope layout or starting time";
		}
		std::vector<ssp_response::Release> replay(disk.groupCount());
		bool covered = true;
		for (std::size_t k = 0; k < replay.size(); ++k) {
			auto const &c = disk.groupConfig(k);
			ssp_response::Release capacity;
			const double age = c.age + elapsed;
			covered = covered && (elapsed == 0. || age > c.age) &&
				  ssp_response::agbIncrement(view, c.age, model.ages.back(), c.metallicity, 1., c.survivingFraction, capacity).empty() &&
				  ssp_response::agbIncrement(view, c.age, age, c.metallicity, 1., c.survivingFraction, replay[k]).empty();
		}
		if (!detail::allValid(covered)) {
			return "AGB age outside table or insufficient surviving mass";
		}
		const auto *schema = replay.size() == 1 ? "fixed-agb-model-v1" : "fixed-agb-groups-v1";
		YAML::Node identity;
		identity["schema"] = schema;
		identity["catalogue"] = disk_.get().checksum();
		identity["table"] = ssp_response::hash(model);
		identity["isotopes"] = layout;
		identity["declared_independent"] = survival;
		const auto expected = encode(identity, elapsed, replay);
		if (!detail::sameText(YAML::Dump(expected)) || !detail::sameText(checkpoint == nullptr ? "fresh" : "restart")) {
			return "AGB configuration differs across ranks";
		}
		const bool matches = checkpoint == nullptr || YAML::Dump(*checkpoint) == YAML::Dump(expected);
		if (!detail::allValid(matches)) {
			return "incompatible or damaged AGB checkpoint";
		}
		identity_ = identity;
		elapsed_ = elapsed;
		cumulative_ = std::move(replay);
		ready_ = true;
		return {};
	}

	// Collective. Stage both results before publishing either. The interval is evaluated
	// directly from the slopes. Replaying the cumulative model from the same initial age
	// makes remaining mass independent of the number and subdivision of earlier steps.
	[[nodiscard]] auto advance(double begin, double end) -> std::string
	{
		double reference = end;
		amrex::ParallelDescriptor::Bcast(&reference, 1);
		if (!detail::allValid(ready_ && begin == elapsed_ && end == reference && std::isfinite(end) && end > begin)) {
			return "discontinuous, unresolved or inconsistent AGB clock";
		}
		const auto view = table_.get().hostView();
		std::vector<ssp_response::Release> interval(cumulative_.size());
		std::vector<ssp_response::Release> total(cumulative_.size());
		bool valid = true;
		for (std::size_t k = 0; k < cumulative_.size(); ++k) {
			auto const &c = disk_.get().groupConfig(k);
			const double age0 = c.age + begin;
			const double age1 = c.age + end;
			const double available = c.survivingFraction - cumulative_[k].mass;
			valid = valid && age1 > age0 && ssp_response::agbIncrement(view, age0, age1, c.metallicity, 1., available, interval[k]).empty() &&
				ssp_response::agbIncrement(view, c.age, age1, c.metallicity, 1., c.survivingFraction, total[k]).empty() &&
				total[k].mass >= cumulative_[k].mass;
		}
		if (!detail::allValid(valid)) {
			return "AGB step exceeds table coverage or available mass";
		}
		last_ = std::move(interval);
		cumulative_ = std::move(total);
		elapsed_ = end;
		return {};
	}

	[[nodiscard]] auto checkpoint() const -> YAML::Node
	{
		AMREX_ALWAYS_ASSERT(ready_);
		return encode(identity_, elapsed_, cumulative_);
	}

	// Return grams, in catalogue ID order. The initial catalogue is never debited in place.
	[[nodiscard]] auto remaining(std::size_t id) const -> double
	{
		AMREX_ALWAYS_ASSERT(ready_);
		auto const &row = disk_.get().rows().at(id);
		// Use the complement near exhaustion to avoid a negative residue from division roundoff.
		const auto k = disk_.get().groupIndex(id);
		const double s = disk_.get().groupConfig(k).survivingFraction;
		const double f = cumulative_[k].mass;
		return f < 0.5 * s ? row[3] - row[4] * f : row[4] * (s - f);
	}
	[[nodiscard]] auto cumulative(std::size_t group) const -> ssp_response::Release const & { return cumulative_.at(group); }
	[[nodiscard]] auto hasInterval() const -> bool { return !last_.empty(); }
	[[nodiscard]] auto lastRelease(std::size_t id) const -> ssp_response::Release
	{
		if (!hasInterval()) {
			ssp_response::fail("no AGB interval has been processed since initialization or restart");
		}
		const double birth = disk_.get().rows().at(id)[4];
		ssp_response::Release result = last_[disk_.get().groupIndex(id)];
		result.mass *= birth;
		for (auto &m : result.isotopes) {
			m *= birth;
		}
		return result;
	}

      private:
	static auto encode(YAML::Node const &identity, double elapsed, std::vector<ssp_response::Release> const &total) -> YAML::Node
	{
		YAML::Node node;
		node["identity"] = YAML::Clone(identity);
		node["elapsed_s"] = elapsed;
		for (auto const &r : total) {
			if (total.size() == 1) {
				node["mass_fraction"] = r.mass;
				node["isotope_fractions"] = r.isotopes;
			} else {
				node["mass_fractions"].push_back(r.mass);
				node["isotope_fractions"].push_back(r.isotopes);
			}
		}
		return node;
	}
	std::reference_wrapper<Population const> disk_;
	std::reference_wrapper<ssp_response::DeviceTable const> table_;
	YAML::Node identity_;
	double elapsed_ = 0.;
	std::vector<ssp_response::Release> cumulative_;
	std::vector<ssp_response::Release> last_;
	bool ready_ = false;
};
} // namespace quokka::fixed_disk
#endif
