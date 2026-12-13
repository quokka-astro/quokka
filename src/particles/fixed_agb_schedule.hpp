// SPDX-License-Identifier: MIT
#ifndef QUOKKA_FIXED_AGB_SCHEDULE_HPP_
#define QUOKKA_FIXED_AGB_SCHEDULE_HPP_

/// \file fixed_agb_schedule.hpp
/// \brief Retry unresolved fixed-source AGB returns within a caller-supplied time limit.
///
/// Reintegrate from the last successful commit at every step. Only an unresolved density increment
/// can wait. The cap measures extra time since the first rejected step ended, in seconds. A retry at
/// the cap is allowed. Zero disables deferral. Ordinary steps can be longer than the cap.
/// Errors leave the clocks and transfer unchanged. The caller must mark the last step as final and
/// check the result before writing a completed simulation.

#include "particles/fixed_agb_transfer.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

namespace quokka::fixed_disk
{
inline constexpr std::string_view agb_unresolved_error = "unresolved AGB mass increment";

class AGBSchedule
{
      public:
	/// Collective. now_s is the end of the last step taken, committed_s the AGB
	/// clock of the transfer and cap_s the largest extra wait t - r [s]. A fresh
	/// start has nothing pending, so now_s == committed_s. A restart passes the
	/// record of checkpoint(), which must match all three values.
	[[nodiscard]] auto initialize(double now_s, double committed_s, double cap_s, YAML::Node const *saved = nullptr) -> std::string
	{
		const bool deferred = now_s > committed_s;
		bool valid = !ready_ && std::isfinite(now_s) && std::isfinite(committed_s) && std::isfinite(cap_s) && committed_s >= 0. &&
			     now_s >= committed_s && cap_s >= 0.;
		double reject = 0.;
		if (saved == nullptr) {
			valid = valid && !deferred;
		} else {
			try {
				auto const &s = *saved;
				if (deferred) {
					reject = s["first_reject_s"].as<double>();
					valid =
					    valid && cap_s > 0. && std::isfinite(reject) && committed_s < reject && reject <= now_s && now_s - reject <= cap_s;
				}
				valid = valid && s.IsMap() && s.size() == (deferred ? 6U : 5U) && s["schema"].as<std::string>() == schema &&
					s["committed_s"].as<double>() == committed_s && s["last_end_s"].as<double>() == now_s &&
					s["extra_wait_cap_s"].as<double>() == cap_s &&
					s["clock_hash"].as<std::uint64_t>() == detail::massHash({cap_s, committed_s, now_s, reject});
			} catch (YAML::Exception const &) {
				valid = false;
			}
		}
		if (!detail::allValid(valid)) {
			return "invalid AGB schedule clock, cap or restart record";
		}
		if (!sameInputs(std::array{now_s, committed_s, cap_s, reject, saved != nullptr ? 1. : 0.})) {
			return "AGB schedule differs across ranks";
		}
		cap_ = cap_s;
		committed_ = committed_s;
		last_ = now_s;
		reject_ = reject;
		ready_ = true;
		return {};
	}

	/// Collective. Try (committed(), end_s] for the step (begin_s, end_s];
	/// begin_s is the end of the previous step. Returns an empty string after a
	/// commit or a permitted deferral, otherwise the reason and no change.
	template <class Problem>
	[[nodiscard]] auto advance(AGBTransfer<Problem> &tx, Particles &pc, amrex::MultiFab &gas, double begin_s, double end_s, bool final) -> std::string
	{
		// All ranks start in the same state and only a collective transaction may
		// change it.
		if (!detail::allValid(ready_ && begin_s == last_ && std::isfinite(end_s) && end_s > begin_s)) {
			return "discontinuous or uninitialized AGB schedule";
		}
		if (!sameInputs(std::array{end_s, final ? 1. : 0., cap_, committed_, last_, reject_})) {
			return "AGB schedule differs across ranks";
		}
		if (pending() && end_s - reject_ > cap_) {
			return "AGB deferral exceeds the cap";
		}
		auto error = tx.advance(pc, gas, committed_, end_s);
		if (error.empty()) {
			committed_ = end_s;
			reject_ = 0.;
		} else if (error != agb_unresolved_error || cap_ == 0.) {
			return error;
		} else if (final) {
			return "unsettled AGB return at the final step";
		} else if (!pending()) {
			reject_ = end_s;
		}
		last_ = end_s;
		return {};
	}

	[[nodiscard]] auto pending() const -> bool { return reject_ > 0.; }

	[[nodiscard]] auto committed() const -> double { return committed_; }

	/// Keep this record alongside the transfer checkpoint. Validate it before restoring the transfer.
	[[nodiscard]] auto checkpoint() const -> YAML::Node
	{
		YAML::Node node;
		if (ready_) {
			node["schema"] = schema;
			node["clock_hash"] = detail::massHash({cap_, committed_, last_, reject_});
			node["extra_wait_cap_s"] = cap_;
			node["committed_s"] = committed_;
			node["last_end_s"] = last_;
			if (pending()) {
				node["first_reject_s"] = reject_;
			}
		}
		return node;
	}

      private:
	template <std::size_t N> static auto sameInputs(std::array<double, N> const &local) -> bool
	{
		auto reference = local;
		amrex::ParallelDescriptor::Bcast(reference.data(), N);
		return detail::allValid(local == reference);
	}

	static constexpr auto schema = "fixed-agb-schedule-v1";
	double cap_ = std::numeric_limits<double>::quiet_NaN();
	double committed_ = std::numeric_limits<double>::quiet_NaN();
	double last_ = std::numeric_limits<double>::quiet_NaN();
	double reject_ = 0.;
	bool ready_ = false;
};
} // namespace quokka::fixed_disk
#endif
