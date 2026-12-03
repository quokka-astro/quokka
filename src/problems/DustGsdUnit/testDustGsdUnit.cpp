// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>

#include "AMReX_GpuContainers.H"
#include "AMReX_GpuLaunch.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_Print.H"
#include "dust/DustRuntimeParams.hpp"
#include "physics_info.hpp"

namespace gsd = quokka::dust::gsd;
using Real = amrex::Real;

struct MaterialProblem {};
template <> struct Physics_Traits<MaterialProblem> : DefaultPhysicsTraits {
	static constexpr int nDustGroups = 5;
};
template <> struct DustGsdTraits<MaterialProblem> {
	static constexpr int nMaterials = 2;
	static constexpr std::array<int, 2> binsPerMaterial{3, 2};
};

namespace
{
// Independent analytic reference for power-law moments.
auto ReferenceMoment(Real lower, Real upper, Real beta, int order) -> long double
{
	long double const q = static_cast<long double>(order) + 1 - beta;
	long double const lo = lower;
	long double const hi = upper;
	if (q == 0) {
		return std::log(hi / lo);
	}
	return std::pow(lo, q) * std::expm1(q * std::log(hi / lo)) / q;
}

AMREX_GPU_HOST_DEVICE auto Near(Real a, Real b, Real tolerance = 2.e-10) -> bool
{
	return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance * std::max(std::abs(a), std::abs(b));
}

// Enable collisions only for the selected bin pair.
struct SelectedPairCrossSection {
	int i;
	int j;
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto Evaluate(gsd::CollisionPair const &pair, gsd::BinMoments const &a, gsd::BinMoments const &b, Real speed,
							  gsd::CollisionEnvironment const &environment) const -> Real
	{
		return pair.i_ == i && pair.j_ == j ? gsd::MomentAveragedCrossSection::Evaluate(pair, a, b, speed, environment) : 0;
	}
};

AMREX_GPU_HOST_DEVICE auto EventChecks() -> int
{
	gsd::GrainGrid<3> const grid{.edges_ = {1, 2, 4, 8}, .grainDensity_ = 3 / (4 * gsd::pi)}; // m=a^3.
	amrex::GpuArray<gsd::BinState, 3> state{
	    {{.number_ = 2, .density_ = 8, .momentum_ = {16, 0, 0}}, {.number_ = 3, .density_ = 48, .momentum_ = {96, 0, 0}}, {}}};
	gsd::ShatteringFragments const fragments{0.25};
	int errors = 0;
	for (Real const speed : {static_cast<Real>(0), static_cast<Real>(0.5), static_cast<Real>(1), static_cast<Real>(2), static_cast<Real>(3)}) {
		auto const source = gsd::ComputeCollisionSource<3>(state, grid, {}, gsd::RelativeVelocity{speed}, SelectedPairCrossSection{.i = 0, .j = 1},
								   gsd::CollisionThreshold{.coagulationSpeed_ = 1, .shatteringSpeed_ = 2}, fragments);
		errors += static_cast<int>(source.status_ != gsd::Status::success);
		bool const coagulates = speed > 0 && speed < 1;
		bool const shatters = speed > 2;
		errors += static_cast<int>(!std::isfinite(source.coagulationRate_) || !std::isfinite(source.shatteringRate_));
		errors += static_cast<int>(coagulates ? !(source.coagulationRate_ > 0) : source.coagulationRate_ != 0);
		errors += static_cast<int>(shatters ? !(source.shatteringRate_ > 0) : source.shatteringRate_ != 0);
		Real number = source.below_.number_ + source.above_.number_;
		Real mass = source.below_.density_ + source.above_.density_;
		Real momentum = source.below_.momentum_[0] + source.above_.momentum_[0];
		for (auto const &bin : source.bins_) {
			number += bin.number_;
			mass += bin.density_;
			momentum += bin.momentum_[0];
		}
		Real const rate = source.coagulationRate_ + source.shatteringRate_;
		Real const tolerance = 1.e-10 * std::max(rate, static_cast<Real>(1));
		errors += static_cast<int>(!std::isfinite(number) || !(std::abs(mass) <= tolerance) || !(std::abs(momentum) <= tolerance));
		if (coagulates) {
			errors += static_cast<int>(!Near(number, -rate));
		}
		if (shatters) {
			errors += static_cast<int>(!(source.below_.density_ > 0));
		}
	}

	// A same-bin event removes two parents, with the event rate containing 1/2.
	auto const same = gsd::ComputeCollisionSource<3>(state, grid, {}, gsd::RelativeVelocity{1}, SelectedPairCrossSection{.i = 0, .j = 0},
							 gsd::CollisionThreshold{.coagulationSpeed_ = 2, .shatteringSpeed_ = 3}, fragments);
	if (same.status_ != gsd::Status::success || same.coagulationRate_ <= 0 || !Near(same.bins_[0].number_, -2 * same.coagulationRate_) ||
	    !Near(same.bins_[1].number_, same.coagulationRate_)) {
		++errors; // Product mass 8 belongs to the bin on the right of the edge.
	}
	amrex::GpuArray<gsd::BinState, 3> const mono{{{.number_ = 2, .density_ = 2, .momentum_ = {}}, {}, {}}};
	auto const monodisperse = gsd::ComputeCollisionSource<3>(mono, grid, {}, gsd::RelativeVelocity{1}, gsd::MomentAveragedCrossSection{},
								 gsd::CollisionThreshold{.coagulationSpeed_ = 2, .shatteringSpeed_ = 3}, fragments);
	if (monodisperse.status_ != gsd::Status::success || !Near(monodisperse.coagulationRate_, 8 * gsd::pi, 1.e-12)) {
		++errors;
	}
	state[1].momentum_[0] = -48;
	auto const drift = gsd::ComputeCollisionSource<3>(state, grid, {}, gsd::RelativeVelocity{}, gsd::MomentAveragedCrossSection{},
							  gsd::CollisionThreshold{.coagulationSpeed_ = 4, .shatteringSpeed_ = 5}, fragments);
	Real driftMomentum = drift.below_.momentum_[0] + drift.above_.momentum_[0];
	for (auto const &bin : drift.bins_) {
		driftMomentum += bin.momentum_[0];
	}
	if (drift.status_ != gsd::Status::success || !(drift.coagulationRate_ > 0) || !std::isfinite(drift.coagulationRate_) ||
	    !(std::abs(driftMomentum) <= 1.e-10)) {
		++errors;
	}
	gsd::CollisionThreshold const capped{.coagulationSpeed_ = 4, .shatteringSpeed_ = 2};
	if (capped.Evaluate({}, 1, {}) != gsd::CollisionOutcome::coagulation || capped.Evaluate({}, 2, {}) != gsd::CollisionOutcome::none ||
	    capped.Evaluate({}, 3, {}) != gsd::CollisionOutcome::shattering ||
	    gsd::CollisionThreshold{.coagulationSpeed_ = 1, .shatteringSpeed_ = 2}.Evaluate({}, 1, {}) != gsd::CollisionOutcome::none) {
		++errors;
	}
	gsd::CollisionPair pair;
	pair.velocityI_ = {2, 0, 0};
	pair.velocityJ_ = {-1, 4, 0};
	if (gsd::RelativeVelocity{}.Evaluate(pair, {}) != 5 || !Near(gsd::RelativeVelocity{1}.Evaluate(pair, {}), std::sqrt(static_cast<Real>(26))) ||
	    !std::isnan(gsd::RelativeVelocity{-1}.Evaluate(pair, {}))) {
		++errors;
	}
	// Interior edges belong to the bin on the right; the final edge stays in the last bin.
	auto const edges = gsd::detail::MassEdges(grid);
	for (int k = 0; k <= 3; ++k) {
		gsd::CollisionSource<3> deposited;
		auto const status = gsd::detail::DepositPoint<3>(edges, edges[k], 1, {2, 0, 0}, deposited);
		if (status != gsd::Status::success || deposited.bins_[k == 3 ? 2 : k].number_ != 1) {
			++errors;
		}
	}
	gsd::CollisionSource<3> outside;
	errors += static_cast<int>(gsd::detail::DepositPoint<3>(edges, static_cast<Real>(0.5), 1, {}, outside) != gsd::Status::success);
	errors += static_cast<int>(gsd::detail::DepositPoint<3>(edges, static_cast<Real>(600), 1, {2, 0, 0}, outside) != gsd::Status::success);
	if (outside.below_.density_ != 0.5 || outside.above_.density_ != 600 || outside.above_.momentum_[0] != 1200) {
		++errors;
	}
	// Opposing escaped streams have zero net momentum but retain kinetic energy.
	errors += static_cast<int>(gsd::detail::DepositPoint<3>(edges, static_cast<Real>(600), 1, {-2, 0, 0}, outside) != gsd::Status::success);
	if (outside.above_.momentum_[0] != 0 || outside.escapedKineticEnergy_ != 2400) {
		++errors;
	}
	return errors;
}
// Independent integrals check each deposited bin and both tails, including unequal parent masses.
auto FragmentChecks() -> int
{
	gsd::GrainGrid<4> const grid{.edges_ = {0.01, 0.04, 0.1, 0.2, 0.5}, .grainDensity_ = 3 / (4 * gsd::pi)};
	auto const edges = gsd::detail::MassEdges(grid);
	Real const coefficient = gsd::MassCoefficient(grid.grainDensity_);
	gsd::CollisionPair pair;
	pair.massI_ = 4;
	pair.massJ_ = 16;
	int errors = 0;
	// Analytic masses for m1=4, m2=16, v=4 and specific disruption energy 1.
	std::array<Real, 2> const ejectedMass{128. / 37., 128. / 13.};
	std::array<Real, 2> const remnantMass{20. / 37., 80. / 13.};
	for (int parent = 0; parent < 2; ++parent) {
		Real const ejected = ejectedMass[parent];
		Real const remnant = remnantMass[parent];
		auto const products = gsd::ShatteringFragments{1}.Evaluate(pair, parent, 4, grid);
		gsd::CollisionSource<4> deposited;
		auto const status = gsd::detail::DepositFragments<4>(products, static_cast<Real>(3.3), {2, -1, 3}, 1, grid, edges, deposited);
		if (products.status_ != gsd::Status::success || status != gsd::Status::success || !Near(products.remnantMass_, remnant) ||
		    !Near(products.ejectedMass_, ejected)) {
			++errors;
			continue;
		}
		if (!Near(deposited.escapedKineticEnergy_, 7 * (deposited.below_.density_ + deposited.above_.density_))) {
			++errors;
		}
		Real const upper = std::cbrt(static_cast<Real>(0.02) * ejected / coefficient);
		Real const lower = static_cast<Real>(0.01) * upper;
		for (int k = -1; k <= 4; ++k) {
			Real n = 0;
			Real m = 0;
			Real const lo = k == -1 ? lower : std::max(lower, grid.edges_[k]);
			Real const hi = k == 4 ? upper : std::min(upper, grid.edges_[k + 1]);
			if (hi > lo) {
				long double const norm = ejected / ReferenceMoment(lower, upper, 3.3, 3);
				n = static_cast<Real>(norm * ReferenceMoment(lo, hi, 3.3, 0) / coefficient);
				m = static_cast<Real>(norm * ReferenceMoment(lo, hi, 3.3, 3));
			}
			// Both remnants lie above the largest grain mass, 0.5^3.
			if (k == 4) {
				n += 1;
				m += remnant;
			}
			// NOLINTNEXTLINE(readability-avoid-nested-conditional-operator): select the bin or either out-of-grid tail.
			auto const &value = k == -1 ? deposited.below_ : (k == 4 ? deposited.above_ : deposited.bins_[k]);
			if (!Near(value.number_, n) || !Near(value.density_, m) || !Near(value.momentum_[0], 2 * m) || !Near(value.momentum_[1], -m) ||
			    !Near(value.momentum_[2], 3 * m)) {
				++errors;
			}
		}
	}
	return errors;
}

// Unit area and unit speed give the constant coagulation kernel K=1.
struct UnitArea {
	AMREX_GPU_HOST_DEVICE static auto Evaluate([[maybe_unused]] gsd::CollisionPair const &pair, [[maybe_unused]] gsd::BinMoments const &a,
						   [[maybe_unused]] gsd::BinMoments const &b, [[maybe_unused]] Real speed,
						   [[maybe_unused]] gsd::CollisionEnvironment const &environment) -> Real
	{
		return 1;
	}
};

AMREX_GPU_HOST_DEVICE auto RollbackCheck() -> int
{
	gsd::GrainGrid<1> const grid{.edges_ = {1, 100}, .grainDensity_ = 3 / (4 * gsd::pi)};
	amrex::GpuArray<gsd::BinState, 1> state{{{.number_ = 1, .density_ = 2, .momentum_ = {0.5, 0, 0}}}};
	auto const initial = state;
	gsd::EvolutionOptions options;
	options.maxStep_ = 0.01;
	options.maxSubsteps_ = 1;
	auto const result = gsd::AdvanceCollisions<1>(state, grid, 1, {}, options, gsd::RelativeVelocity{1}, UnitArea{},
						      gsd::CollisionThreshold{.coagulationSpeed_ = 2, .shatteringSpeed_ = 3}, gsd::ShatteringFragments{0.25});
	int errors = static_cast<int>(result.status_ == gsd::Status::success || result.failure_ != gsd::EvolutionFailure::substepLimit);
	errors += static_cast<int>(state[0].number_ != initial[0].number_ || state[0].density_ != initial[0].density_);
	for (int d = 0; d < 3; ++d) {
		errors += static_cast<int>(state[0].momentum_[d] != initial[0].momentum_[d]);
	}
	return errors;
}

AMREX_GPU_HOST_DEVICE auto MaterialChecks(gsd::MaterialConfiguration<MaterialProblem> const &config) -> int
{
	auto const grid0 = config.Grid<0>();
	auto const grid1 = config.Grid<1>();
	amrex::GpuArray<gsd::BinState, 5> initial{};
	Real const mass0 = gsd::MassCoefficient(grid0.grainDensity_) * std::pow((grid0.edges_[0] + grid0.edges_[1]) / 2, 3);
	Real const mass1 = gsd::MassCoefficient(grid1.grainDensity_) * std::pow((grid1.edges_[0] + grid1.edges_[1]) / 2, 3);
	initial[0] = {.number_ = 1, .density_ = mass0, .momentum_ = {mass0 / 4, 0, 0}};
	initial[3] = {.number_ = 1, .density_ = mass1, .momentum_ = {mass1 / 4, 0, 0}};
	auto state = initial;
	gsd::EvolutionOptions const options;
	Real const dt = 1.e-4;
	auto const result = gsd::AdvanceMaterialCollisions<MaterialProblem>(state, config, dt, {}, options);
	int errors = static_cast<int>(result.status_ != gsd::Status::success);
	if (result.materials_[0].shatteringEvents_ != 0 || result.materials_[0].coagulationEvents_ != 0 || !(result.materials_[1].shatteringEvents_ > 0) ||
	    result.materials_[1].coagulationEvents_ != 0) {
		++errors;
	}
	for (int g = 0; g < 3; ++g) {
		errors += static_cast<int>(state[g].number_ != initial[g].number_ || state[g].density_ != initial[g].density_);
		for (int d = 0; d < 3; ++d) {
			errors += static_cast<int>(state[g].momentum_[d] != initial[g].momentum_[d]);
		}
	}
	for (int s = 0; s < 2; ++s) {
		auto const &diagnostic = result.materials_[s];
		Real mass = diagnostic.below_.density_ + diagnostic.above_.density_;
		Real momentum = diagnostic.below_.momentum_[0] + diagnostic.above_.momentum_[0];
		int const begin = s == 0 ? 0 : 3;
		int const end = s == 0 ? 3 : 5;
		for (int g = begin; g < end; ++g) {
			mass += state[g].density_;
			momentum += state[g].momentum_[0];
		}
		Real const initialMass = s == 0 ? mass0 : mass1;
		if (!Near(mass, initialMass, 1.e-10) || !Near(momentum, initialMass / 4, 1.e-10)) {
			++errors;
		}
	}
	return errors;
}

auto TimeConvergence() -> int
{
	std::ofstream out("time_convergence.csv");
	out << "integrator,dt,error\n" << std::setprecision(17);
	int failures = 0;
	for (auto const method : {gsd::Integrator::euler, gsd::Integrator::ssprk2}) {
		Real previous = 0;
		for (Real const dt : {static_cast<Real>(0.1), static_cast<Real>(0.05)}) {
			gsd::GrainGrid<1> const grid{.edges_ = {1, 100}, .grainDensity_ = 3 / (4 * gsd::pi)};
			amrex::GpuArray<gsd::BinState, 1> state{{{.number_ = 1, .density_ = 2, .momentum_ = {0.5, 0, 0}}}};
			gsd::EvolutionOptions options;
			options.integrator_ = method;
			options.maxStep_ = dt;
			options.safetyFactor_ = 0.5;
			auto const result =
			    gsd::AdvanceCollisions<1>(state, grid, 1, {}, options, gsd::RelativeVelocity{1}, UnitArea{},
						      gsd::CollisionThreshold{.coagulationSpeed_ = 2, .shatteringSpeed_ = 3}, gsd::ShatteringFragments{0.25});
			Real const error = std::abs(state[0].number_ - static_cast<Real>(2) / 3);
			if (result.status_ != gsd::Status::success || !std::isfinite(error) || error <= 0 || !Near(state[0].density_, 2) ||
			    !Near(state[0].momentum_[0], 0.5) || !Near(state[0].number_ + result.coagulationEvents_, 1) ||
			    (previous > 0 && previous / error < (method == gsd::Integrator::euler ? 1.8 : 3.5))) {
				++failures;
			}
			out << (method == gsd::Integrator::euler ? "euler" : "ssprk2") << ',' << dt << ',' << error << '\n';
			amrex::Print() << "Constant kernel: method=" << (method == gsd::Integrator::euler ? "Euler" : "SSPRK2") << " dt=" << dt
				       << " error=" << error << " ratio=" << (previous > 0 ? previous / error : 0) << '\n';
			previous = error;
		}
	}
	out.close();
	return failures + (!out.good() ? 1 : 0);
}

} // namespace

auto problem_main() -> int
{
	int failures = 0;
	gsd::BinGeometry const bin{.lower_ = 1, .upper_ = 2, .grainDensity_ = 3 / (4 * gsd::pi)};
	for (Real const beta : {static_cast<Real>(0), static_cast<Real>(1), static_cast<Real>(3.5), static_cast<Real>(4)}) {
		long double const norm = ReferenceMoment(1, 2, beta, 0);
		Real const meanCube = static_cast<Real>(ReferenceMoment(1, 2, beta, 3) / norm);
		auto const rebuilt = gsd::ReconstructBin({.number_ = 2, .density_ = 2 * meanCube, .momentum_ = {}}, bin);
		if (rebuilt.status_ != gsd::Status::success) {
			++failures;
			continue;
		}
		for (int order = 0; order <= 3; ++order) {
			Real const expected = static_cast<Real>(2 * ReferenceMoment(1, 2, beta, order) / norm);
			Real const expectedLeft = static_cast<Real>(2 * ReferenceMoment(1, 1.5, beta, order) / norm);
			auto const full = gsd::IntegrateMoment(rebuilt.spectrum_, order, 1, 2);
			auto const left = gsd::IntegrateMoment(rebuilt.spectrum_, order, 1, 1.5);
			auto const right = gsd::IntegrateMoment(rebuilt.spectrum_, order, 1.5, 2);
			failures += static_cast<int>(full.status_ != gsd::Status::success || left.status_ != gsd::Status::success ||
						     right.status_ != gsd::Status::success || !Near(full.value_, expected) ||
						     !Near(left.value_, expectedLeft, 2.e-8) || !Near(left.value_ + right.value_, full.value_));
		}
	}
	auto const endpoint = gsd::ReconstructBin({.number_ = 2, .density_ = 16, .momentum_ = {}}, bin);
	auto const open = gsd::IntegrateMoment(endpoint.spectrum_, 0, 1, 2);
	auto const closed = gsd::IntegrateMoment(endpoint.spectrum_, 0, 1, 2, true);
	failures +=
	    static_cast<int>(endpoint.status_ != gsd::Status::success || endpoint.spectrum_.kind_ != gsd::SpectrumKind::point ||
			     open.status_ != gsd::Status::success || closed.status_ != gsd::Status::success || open.value_ != 0 || !Near(closed.value_, 2));
	failures += static_cast<int>(gsd::ReconstructBin({.number_ = 1, .density_ = 9, .momentum_ = {}}, bin).status_ == gsd::Status::success ||
				     gsd::ReconstructBin({}, bin).status_ != gsd::Status::success);
	// Uniform number spectrum on [1,2]: <a>=3/2 and <a^2>=7/3.
	gsd::BinMoments const uniform{.number_ = 1, .first_ = 1.5, .second_ = 7. / 3., .third_ = 15. / 4.};
	failures += static_cast<int>(!Near(gsd::MomentAveragedCrossSection::Evaluate({}, uniform, uniform, 1, {}), gsd::pi * (14. / 3. + 4.5)));
	gsd::MaterialConfiguration<MaterialProblem> config;
	std::array<std::string, 2> labels;
	quokka::dust::readGsdMaterialParams(config, labels);
	amrex::Gpu::DeviceVector<int> deviceErrors(1);
	int *result = deviceErrors.data();
	amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int /*unused*/) { result[0] = EventChecks() + RollbackCheck() + MaterialChecks(config); });
	int deviceFailures = 0;
	amrex::Gpu::copy(amrex::Gpu::deviceToHost, deviceErrors.begin(), deviceErrors.end(), &deviceFailures);
	failures += deviceFailures + FragmentChecks();
	if (amrex::ParallelDescriptor::IOProcessor()) {
		failures += TimeConvergence();
	}
	amrex::ParallelDescriptor::ReduceIntMax(failures);
	amrex::Print() << "DustGsdUnit failures=" << failures << '\n';
	return failures == 0 ? 0 : 1;
}
