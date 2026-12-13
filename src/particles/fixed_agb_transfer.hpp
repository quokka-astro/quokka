// SPDX-License-Identifier: MIT
#ifndef QUOKKA_FIXED_AGB_TRANSFER_HPP_
#define QUOKKA_FIXED_AGB_TRANSFER_HPP_

/// \file fixed_agb_transfer.hpp
/// \brief A fixed-source AGB transaction with periodic xy and periodic or open z. The input catalogue is immutable.
/// The particles hold the actual remaining mass. The SSP ledger tracks the unrounded model.

#include "AMReX_ParReduce.H"
#include "particles/fixed_agb_deposition.hpp"
#include "particles/fixed_agb_return.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <memory>

namespace quokka::fixed_disk
{
namespace detail
{
// For the compact replicated catalogue, validate IDs and fields before using any source ID
// as an index on device. Require one owner globally, including on a restart with new boxes.
inline auto validParticles(Particles &pc, Population const &pop, std::vector<double> const &remaining) -> bool
{
	const auto &rows = pop.rows();
	std::vector<int> count(rows.size());
	bool valid = true;
	for (Particles::ParIterType it(pc, 0); it.isValid(); ++it) {
		auto const &aos = it.GetArrayOfStructs();
		amrex::Gpu::HostVector<Particles::ParticleType> host(aos.numParticles());
		amrex::Gpu::copy(amrex::Gpu::deviceToHost, aos().begin(), aos().end(), host.begin());
		for (auto const &p : host) {
			if (p.id() <= 0 || static_cast<std::size_t>(p.id()) > rows.size()) {
				valid = false;
				continue;
			}
			const auto id = static_cast<std::size_t>(p.id() - 1);
			++count[id];
			auto const &group = pop.groupConfig(pop.groupIndex(id));
			valid = valid && p.cpu() == 0 && p.rdata(currentMass) == remaining[id] && p.rdata(birthMass) == rows[id][4] &&
				p.rdata(initialAge) == group.age && p.rdata(metallicity) == group.metallicity;
			for (int d = 0; d < 3; ++d) {
				valid = valid && p.pos(d) == rows[id][d];
			}
		}
	}
	amrex::ParallelDescriptor::ReduceIntSum(count.data(), static_cast<int>(count.size()));
	return allValid(valid) && std::ranges::all_of(count, [](int n) { return n == 1; });
}

inline auto massHash(std::vector<double> const &masses) -> std::uint64_t
{
	std::uint64_t h = 0xcbf29ce484222325ULL;
	for (const double m : masses) {
		h = (h ^ std::bit_cast<std::uint64_t>(m)) * 0x100000001b3ULL;
	}
	return h;
}

// Count exterior stencil weights before SumBoundary exchanges any copies. Each
// source has contributed only to its own FAB, including the xy corner ghosts.
inline auto exteriorUnits(amrex::MultiFab const &scratch, int zhi) -> std::array<double, 2>
{
	const auto data = scratch.const_arrays();
	const auto [lo, hi] =
	    amrex::ParReduce(amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{}, amrex::TypeList<double, double>{}, scratch, scratch.nGrowVect(),
			     [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept -> amrex::GpuTuple<double, double> {
				     return {k < 0 ? data[box](i, j, k) : 0., k > zhi ? data[box](i, j, k) : 0.};
			     });
	std::array<double, 2> units{lo, hi};
	amrex::ParallelDescriptor::ReduceRealSum(units.data(), 2);
	return units;
}

// Exterior ledger [lower total, lower isotopes, upper total, upper isotopes]: finite, non-negative,
// and on each side the selected isotopes sum to no more than that side's total.
inline auto validExterior(std::vector<double> const &outside, int nIso) -> bool
{
	if (outside.size() != 2 * static_cast<std::size_t>(1 + nIso) || !std::ranges::all_of(outside, [](double x) { return std::isfinite(x) && x >= 0.; })) {
		return false;
	}
	for (int side = 0; side < 2; ++side) {
		const auto base = static_cast<std::size_t>(side) * (1 + nIso);
		double isotopes = 0.;
		for (int c = 0; c < nIso; ++c) {
			isotopes += outside[base + 1 + c];
		}
		if (!(isotopes <= outside[base] * (1. + ssp_response::isotope_budget_rtol))) {
			return false;
		}
	}
	return true;
}

// NVCC requires the enclosing functions of extended device lambdas to be publicly accessible.
template <class Problem> struct AGBKernels {
	using Hydro = HydroSystem<Problem>;
	static constexpr int first = Hydro::scalar0_index;
	static constexpr int nIso = (Physics_Traits<Problem>::numPassiveScalars - 1) / 5;
	static constexpr int tracer = first + 5 * nIso;
	static_assert(AMREX_SPACEDIM == 3 && !Physics_Traits<Problem>::is_mhd_enabled && nIso > 0 && tracer + 1 == Hydro::nvar_);

	static void updateParticles(Particles &pc, std::vector<double> const &mass, bool restore)
	{
		amrex::Gpu::DeviceVector<double> buffer(mass.size());
		amrex::Gpu::copy(amrex::Gpu::hostToDevice, mass.begin(), mass.end(), buffer.begin());
		const auto *data = buffer.data();
		for (Particles::ParIterType it(pc, 0); it.isValid(); ++it) {
			auto *particles = it.GetArrayOfStructs()().data();
			amrex::ParallelFor(it.numParticles(), [=] AMREX_GPU_DEVICE(int i) {
				auto &p = particles[i];
				const double m = data[p.id() - 1];
				if (restore) {
					p.rdata(currentMass) = m;
				} else {
					commitAGBDebit(p, m);
				}
			});
		}
		amrex::Gpu::streamSynchronize();
	}

	static void addWind(amrex::MultiFab &state, amrex::MultiFab &scratch, amrex::GpuArray<double, nIso> single, double invVol, int *bad,
			    amrex::GpuArray<double, 4> wind, bool grouped)
	{
		// Preserve the original order of floating-point operations for one SSP.
		for (amrex::MFIter it(state); it.isValid(); ++it) {
			const auto u = state.array(it);
			const auto s = scratch.array(it);
			amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
				const double mass = s(i, j, k, 0);
				const double dm = mass * invVol;
				if (mass > 0. && !(dm > 0.)) {
					amrex::Gpu::Atomic::Exch(bad, 1);
					return;
				}
				if (dm == 0.) {
					return;
				}
				const double rho = u(i, j, k, Hydro::density_index);
				if (!(rho > 0.) || !(u(i, j, k, Hydro::internalEnergy_index) > 0.)) {
					amrex::Gpu::Atomic::Exch(bad, 1);
					return;
				}
				double e = wind[3];
				double mix = wind[3];
				for (int d = 0; d < 3; ++d) {
					auto &momentum = u(i, j, k, Hydro::x1Momentum_index + d);
					const double dv = momentum / rho - wind[d];
					e += 0.5 * wind[d] * wind[d];
					mix += 0.5 * (rho / (rho + dm)) * dv * dv;
					momentum += dm * wind[d];
				}
				u(i, j, k, Hydro::density_index) += dm;
				s(i, j, k, 0) = std::abs((u(i, j, k, Hydro::density_index) - rho) - dm);
				u(i, j, k, Hydro::energy_index) += dm * e;
				u(i, j, k, Hydro::internalEnergy_index) += dm * mix;
				u(i, j, k, tracer) += dm;
				for (int c = 0; c < nIso; ++c) {
					const double di = grouped ? s(i, j, k, c + 1) * invVol : dm * single[c];
					u(i, j, k, first + c) += di;
					u(i, j, k, first + 3 * nIso + c) += di;
					u(i, j, k, first + 4 * nIso + c) += di;
				}
				for (int c = 0; c <= tracer; ++c) {
					if (!amrex::Math::isfinite(u(i, j, k, c))) {
						amrex::Gpu::Atomic::Exch(bad, 1);
					}
				}
			});
		}
	}
};
} // namespace detail

// Opt-in test layout. First four blocks match the total, SNII, WR and AGB ordering
// of particle_deposition.hpp. A fifth block and one mass tracer isolate old AGB.
// Wind components are lab velocity [cm/s] and specific internal energy [erg/g].
template <class Problem> class AGBTransfer
{
	using Kernels = detail::AGBKernels<Problem>;
	static constexpr int nIso = Kernels::nIso;

      public:
	AGBTransfer(std::reference_wrapper<Population const> pop, std::reference_wrapper<ssp_response::DeviceTable const> table)
	    : pop_(pop), model_(std::make_unique<AGBLedger>(pop, table))
	{
	}

	[[nodiscard]] auto initialize(Particles &pc, std::vector<std::string> const &layout, std::string const &survival, std::array<double, 4> const &wind,
				      double elapsed, YAML::Node const *saved = nullptr) -> std::string
	{
		auto const &g = pc.Geom(0);
		const auto dx = g.CellSizeArray();
		const auto domain = g.Domain();
		const bool valid = balance_.empty() && layout.size() == nIso && wind[3] >= 0. &&
				   std::ranges::all_of(wind, [](double x) { return std::isfinite(x); }) && g.isPeriodic(0) && g.isPeriodic(1) &&
				   domain.smallEnd() == amrex::IntVect(0) && domain.length().min() >= 5 && dx[0] == dx[1] && dx[0] == dx[2];
		if (!detail::allValid(valid)) {
			return "AGB requires periodic xy, cubic cells, compatible layout and explicit wind";
		}
		YAML::Node policy;
		const bool openZ = !g.isPeriodic(2);
		policy["schema"] = openZ ? "fixed-agb-open-z-w2-v1" : "fixed-agb-periodic-w2-v2";
		std::vector<double> outside(openZ ? 2 * (1 + nIso) : 0, 0.);
		policy["wind_cgs"] = wind;
		policy["cells"] = std::array<int, 3>{domain.length(0), domain.length(1), domain.length(2)};
		if (!detail::sameText(YAML::Dump(policy)) || !detail::sameText(saved == nullptr ? "new" : "restart")) {
			return "inconsistent AGB transfer policy";
		}
		YAML::Node previous;
		const auto initialInventory = initialMass();
		auto mass = initialInventory;
		bool ok = true;
		if (saved != nullptr) {
			try {
				previous = (*saved)["model"];
				mass = (*saved)["remaining_g"].as<std::vector<double>>();
				ok = YAML::Dump((*saved)["policy"]) == YAML::Dump(policy) && mass.size() == pop_.get().rows().size() &&
				     (*saved)["balance_hash"].as<std::uint64_t>() == detail::massHash(mass) && (*saved)["outside_g"].IsDefined() == openZ &&
				     (*saved)["outside_hash"].IsDefined() == openZ;
				if (openZ) {
					outside = (*saved)["outside_g"].as<std::vector<double>>();
					ok = ok && (*saved)["outside_hash"].as<std::uint64_t>() == detail::massHash(outside);
				}
			} catch (YAML::Exception const &) {
				ok = false;
			}
		}
		if (!detail::allValid(ok) || !detail::sameText(std::to_string(detail::massHash(mass))) ||
		    !detail::sameText(std::to_string(detail::massHash(outside)))) {
			return "damaged AGB inventory or changed policy";
		}
		auto next = std::make_unique<AGBLedger>(*model_);
		auto error = next->initialize(layout, survival, elapsed, saved != nullptr ? &previous : nullptr);
		if (!error.empty()) {
			return error;
		}
		ok = ok && compatible(mass, *next);
		if (openZ && saved != nullptr) {
			std::array<double, nIso + 1> expected{};
			auto const &pop = pop_.get();
			for (std::size_t i = 0; i < pop.rows().size(); ++i) {
				auto const &r = next->cumulative(pop.groupIndex(i));
				const double birth = pop.rows()[i][4];
				expected[0] += birth * r.mass;
				for (int c = 0; c < nIso; ++c) {
					expected[c + 1] += birth * r.isotopes[c];
				}
			}
			ok = ok && detail::validExterior(outside, nIso);
			for (int c = 0; c <= nIso; ++c) {
				ok = ok && outside[c] + outside[c + nIso + 1] <= (1. + 1.e-9) * expected[c];
			}
		}
		if (!detail::allValid(ok) || !detail::validParticles(pc, pop_.get(), initialInventory)) {
			return "incompatible AGB inventory";
		}
		if (saved != nullptr) {
			Kernels::updateParticles(pc, mass, true);
		}
		policy_ = policy;
		outside_ = std::move(outside);
		wind_ = {wind[0], wind[1], wind[2], wind[3]};
		balance_ = std::move(mass);
		model_ = std::move(next);
		return {};
	}

	[[nodiscard]] auto checkpoint() const -> YAML::Node
	{
		YAML::Node node;
		node["model"] = model_->checkpoint();
		node["policy"] = YAML::Clone(policy_);
		node["remaining_g"] = balance_;
		node["balance_hash"] = detail::massHash(balance_);
		if (!outside_.empty()) {
			node["outside_g"] = outside_;
			node["outside_hash"] = detail::massHash(outside_);
		}
		return node;
	}

	[[nodiscard]] auto advance(Particles &pc, amrex::MultiFab &gas, double begin, double end) -> std::string
	{
		auto next = std::make_unique<AGBLedger>(*model_);
		auto error = next->advance(begin, end);
		if (!error.empty()) {
			return error;
		}
		if (!detail::allValid(pc.Geom(0).isPeriodic(2) == outside_.empty() && gas.nComp() == HydroSystem<Problem>::nvar_ &&
				      gas.boxArray() == pc.ParticleBoxArray(0) && gas.DistributionMap() == pc.ParticleDistributionMap(0)) ||
		    !detail::validParticles(pc, pop_.get(), balance_) || !detail::allValid(pc.OK())) {
			return "inconsistent AGB particle or grid state";
		}
		const auto count = balance_.size();
		// Each contiguous cohort has a single composition. Sum its integer stencil
		// across ranks before applying the composition. Add all groups in catalogue
		// order to a common buffer in grams, then mix the combined wind just once.
		auto const &pop = pop_.get();
		auto outside = outside_;
		std::vector<double> debits(count);
		auto remaining = balance_;
		amrex::MultiFab combined(gas.boxArray(), gas.DistributionMap(), 1 + nIso, 0);
		combined.setVal(0.);
		double insideMass = 0.;
		auto const &geom = pc.Geom(0);
		const auto lo = geom.ProbLoArray();
		const auto inv = geom.InvCellSizeArray();
		amrex::MultiFab scratch(gas.boxArray(), gas.DistributionMap(), 1, 2);
		amrex::Gpu::DeviceScalar<int> failure(0);
		auto *bad = failure.dataPtr();
		amrex::GpuArray<double, nIso> single{};
		std::size_t last = 0;
		while (last < count) {
			const auto firstID = last;
			const auto k = pop.groupIndex(firstID);
			while (last < count && pop.groupIndex(last) == k) {
				++last;
			}
			const auto step = next->lastRelease(firstID);
			if (step.mass == 0.) {
				continue;
			}
			amrex::GpuArray<double, nIso> fractions{};
			for (int c = 0; c < nIso; ++c) {
				fractions[c] = step.isotopes[c] / step.mass;
			}
			if (pop.groupCount() == 1) {
				single = fractions;
			}
			const auto n = last - firstID;
			std::vector<double> amount(n);
			for (std::size_t i = 0; i < n; ++i) {
				amount[i] = next->lastRelease(firstID + i).mass;
			}
			const double q = agbQuantum(amount.front(), n);
			if (!(q > 0.)) {
				return "invalid AGB mass quantum";
			}
			scratch.setVal(0.);
			amrex::Gpu::DeviceVector<double> values(n);
			amrex::Gpu::DeviceVector<double> units(n, 0.);
			amrex::Gpu::copy(amrex::Gpu::hostToDevice, amount.begin(), amount.end(), values.begin());
			const auto *src = values.data();
			auto *out = units.data();
			for (Particles::ParIterType it(pc, 0); it.isValid(); ++it) {
				const auto *particles = it.GetArrayOfStructs()().data();
				const auto buffer = scratch.array(it);
				amrex::ParallelFor(it.numParticles(), [=] AMREX_GPU_DEVICE(int i) {
					auto const &p = particles[i];
					const auto id = static_cast<std::size_t>(p.id() - 1);
					if (id < firstID || id >= last) {
						return;
					}
					const auto offset = id - firstID;
					if (!depositAGB(p, lo, inv, buffer, src + offset, &q, 1, out + offset)) {
						amrex::Gpu::Atomic::Exch(bad, 1);
					}
				});
			}
			amrex::Gpu::streamSynchronize();
			if (!detail::allValid(failure.dataValue() == 0)) {
				return "invalid AGB stencil or debit";
			}
			const auto edge = outside_.empty() ? std::array<double, 2>{} : detail::exteriorUnits(scratch, geom.Domain().bigEnd(2));
			scratch.SumBoundary(geom.periodicity());
			amrex::Gpu::copy(amrex::Gpu::deviceToHost, units.begin(), units.end(), amount.begin());
			amrex::ParallelDescriptor::ReduceRealSum(amount.data(), static_cast<int>(amount.size()));
			double sum = 0.;
			for (std::size_t i = 0; i < n; ++i) {
				const auto id = firstID + i;
				sum += amount[i];
				debits[id] = q * amount[i];
				remaining[id] -= debits[id];
				if (debits[id] > 0. && remaining[id] == balance_[id]) {
					return "AGB debit inconsistent with the source model";
				}
			}
			const double inside = scratch.sum(0);
			if (!(sum < agb_units_limit) || inside + edge[0] + edge[1] != sum || sum == 0.) {
				return "AGB mesh and source sums differ";
			}
			insideMass += inside * q;
			for (amrex::MFIter it(combined); it.isValid(); ++it) {
				const auto s = scratch.const_array(it);
				const auto buffer = combined.array(it);
				amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int z) {
					const double dm = s(i, j, z, 0) * q;
					buffer(i, j, z, 0) += dm;
					for (int c = 0; c < nIso; ++c) {
						buffer(i, j, z, c + 1) += dm * fractions[c];
					}
				});
			}
			if (!outside.empty()) {
				for (int side = 0; side < 2; ++side) {
					const int base = side * (1 + nIso);
					const double ejected = edge[side] * q;
					outside[base] += ejected;
					for (int c = 0; c < nIso; ++c) {
						outside[base + c + 1] += ejected * fractions[c];
					}
				}
			}
		}
		if (!compatible(remaining, *next)) {
			return "AGB debit inconsistent with the source model";
		}
		if (!outside.empty() && !detail::validExterior(outside, nIso)) {
			return "invalid exterior AGB mass";
		}
		amrex::MultiFab candidate(gas.boxArray(), gas.DistributionMap(), gas.nComp(), 0);
		amrex::MultiFab::Copy(candidate, gas, 0, 0, gas.nComp(), 0);
		const double invVol = inv[0] * inv[1] * inv[2];
		Kernels::addWind(candidate, combined, single, invVol, bad, wind_, pop_.get().groupCount() > 1);
		amrex::Gpu::streamSynchronize();
		if (!detail::allValid(failure.dataValue() == 0)) {
			return "invalid gas after AGB return";
		}
		// A tiny edge contribution can be below one ulp of the background density.
		// Bound the sum of absolute rounding errors against this step's release.
		if (!(combined.sum(0) <= 1.e-9 * (insideMass * invVol))) {
			return "unresolved AGB mass increment";
		}
		// No state changes until the last collective validation has passed.
		outside_ = std::move(outside);
		Kernels::updateParticles(pc, debits, false);
		amrex::MultiFab::Copy(gas, candidate, 0, 0, gas.nComp(), 0);
		balance_.swap(remaining);
		model_ = std::move(next);
		return {};
	}

      private:
	[[nodiscard]] auto initialMass() const -> std::vector<double>
	{
		std::vector<double> masses;
		for (auto const &row : pop_.get().rows()) {
			masses.push_back(row[3]);
		}
		return masses;
	}

	// A small remainder source shares the full sources' quantum. Rounding 125 weights costs
	// at most 62.5 quanta per step. For a fixed catalogue the unrounded quantum scales
	// linearly with release. Rounding it up to a power of two costs less than a factor
	// of two, so 128 cumulative quanta cover the sum without storing a step history.
	[[nodiscard]] auto compatible(std::vector<double> const &mass, AGBLedger const &model) const -> bool
	{
		auto const &rows = pop_.get().rows();
		if (mass.size() != rows.size()) {
			return false;
		}
		std::size_t last = 0;
		double heaviest = 0.;
		double allowance = 0.;
		for (std::size_t id = 0; id < rows.size(); ++id) {
			if (id == last) {
				const auto k = pop_.get().groupIndex(id);
				while (last < rows.size() && pop_.get().groupIndex(last) == k) {
					++last;
				}
				heaviest = rows[id][4];
				const double cumulative = model.cumulative(k).mass * heaviest;
				allowance = cumulative > 0. ? 128. * agbQuantum(cumulative, last - id) : 0.;
			}
			const double initial = rows[id][3];
			const double limit = 1.e-10 * initial + (rows[id][4] < heaviest ? allowance : 0.);
			const bool consistent = mass[id] >= 0. && mass[id] <= initial && std::abs(mass[id] - model.remaining(id)) <= limit;
			if (!consistent) {
				return false;
			}
		}
		return true;
	}

	std::reference_wrapper<Population const> pop_;
	std::unique_ptr<AGBLedger> model_;
	amrex::GpuArray<double, 4> wind_{};
	YAML::Node policy_;
	std::vector<double> balance_;
	// Cumulative grams outside the grid at injection, lower then upper (total, isotopes).
	std::vector<double> outside_;
};
} // namespace quokka::fixed_disk
#endif
