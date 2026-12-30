// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testDustDampedGyromotion.cpp
/// \brief Damped dust-gas gyromotion test from Moseley et al. (2023).
///

#include "QuokkaSimulation.hpp"
#include "dust/DustRuntimeParams.hpp"
#include "util/fextract.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <string_view>
#include <type_traits>
#include <vector>

namespace
{
constexpr double rho_gas = 1.0;
constexpr double epsilon = 1.0;
constexpr double rho_dust = epsilon * rho_gas;
constexpr double sound_speed = 1.0;
constexpr double initial_drift = 10.0 * sound_speed;
constexpr double gamma_iso = 1.0;
constexpr double eta = 9.0 * std::numbers::pi * gamma_iso / 128.0;
constexpr double default_grain_density = 1.0;
constexpr double default_grain_radius = 1.5957691216057308; // sqrt(8 / pi) gives alpha0 = 1 for gamma = rho_g = c_s = rho_gr = 1.
constexpr double dimensionless_charge_to_mass_ratio = 1.0;
constexpr double dynamic_charge_offset = 0.95;
constexpr double default_coefficient_tolerance = 1.0e-6;
constexpr double convergence_coefficient_tolerance = 1.0e-12;

AMREX_GPU_MANAGED amrex::GpuArray<amrex::Real, 1> g_dust_grain_radius = {default_grain_radius};	  // NOLINT
AMREX_GPU_MANAGED amrex::GpuArray<amrex::Real, 1> g_dust_grain_density = {default_grain_density}; // NOLINT

constexpr double gas_velocity_x0 = -epsilon * initial_drift / (1.0 + epsilon);
constexpr double dust_velocity_x0 = initial_drift / (1.0 + epsilon);

struct DriftState {
	double wx;
	double wy;
};

struct DustGyroHistory {
	bool finite = true;
	std::vector<double> t_vec_;
	std::vector<double> wx_vec_;
	std::vector<double> wy_vec_;
	double conservation_error = 0.0;
};

auto computeInitialReciprocalStoppingTime() -> double
{
	return (2.0 * std::numbers::sqrt2 * rho_gas * sound_speed) /
	       (std::sqrt(std::numbers::pi * gamma_iso) * g_dust_grain_radius[0] * g_dust_grain_density[0]);
}

AMREX_GPU_HOST_DEVICE auto dynamicChargeFromDrift(amrex::Real drift) -> amrex::Real
{
	amrex::Real const normalized_drift = drift / initial_drift;
	return normalized_drift - dynamic_charge_offset;
}
} // namespace

struct DustGyroEpsteinNoB {};

struct DustGyroNoDrag {};

struct DustGyroEpsteinWithB {};

struct DustGyroDynamicCharge {};
struct DustGyroForced {};

namespace
{
constexpr double gyro_stop_time = 2.0;
template <typename problem_t> struct GyroCaseParams;

template <> struct GyroCaseParams<DustGyroEpsteinNoB> {
	static constexpr bool enable_epstein_drag = true;
	static constexpr double magnetic_field_z = 0.0;
	static constexpr double omega_L = 0.0;
	static constexpr double constant_dt = 0.1;
};

template <> struct GyroCaseParams<DustGyroNoDrag> {
	static constexpr bool enable_epstein_drag = false;
	static constexpr double magnetic_field_z = 5.0;
	static constexpr double omega_L = dimensionless_charge_to_mass_ratio * magnetic_field_z;
	static constexpr double constant_dt = 0.1;
};

template <> struct GyroCaseParams<DustGyroEpsteinWithB> {
	static constexpr bool enable_epstein_drag = true;
	static constexpr double magnetic_field_z = 5.0;
	static constexpr double omega_L = dimensionless_charge_to_mass_ratio * magnetic_field_z;
	static constexpr double constant_dt = 0.1;
};

template <> struct GyroCaseParams<DustGyroDynamicCharge> {
	static constexpr bool enable_epstein_drag = true;
	static constexpr double magnetic_field_z = 5.0;
};

struct DustGyroEOSTraits {
	static constexpr double mean_molecular_weight = 1.0;
	static constexpr double gamma = gamma_iso;
	static constexpr double cs_isothermal = sound_speed;
};

struct DustGyroPhysicsTraits : DefaultPhysicsTraits {
	static constexpr bool is_self_gravity_enabled = false;
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numMassScalars = 0;
	static constexpr int numPassiveScalars = numMassScalars;
	static constexpr bool is_radiation_enabled = false;
	static constexpr bool is_dust_enabled = true;
	static constexpr int nDustGroups = 1;
	static constexpr bool is_mhd_enabled = true;
	static constexpr int nGroups = 1;
	static constexpr bool is_cosmology_enabled = false;
	static constexpr amrex::Real cosmology_dt_limit = 0.01;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1.0;
	static constexpr double gravitational_constant = 1.0;
	static constexpr double c_light = 1.0;
	static constexpr double radiation_constant = 1.0;
	static constexpr ResistivityModel resistivity_model = ResistivityModel::none;
	static constexpr ViscosityModel viscosity_model = ViscosityModel::none;
};

using GirkScheme = quokka::dust::GirkScheme;

template <> struct GyroCaseParams<DustGyroForced> : GyroCaseParams<DustGyroEpsteinWithB> {
	static constexpr double constant_dt = 0.25;
	static constexpr double acceleration = 5.0;
};

} // namespace

template <> struct SimulationData<DustGyroEpsteinNoB> : DustGyroHistory {};

template <> struct SimulationData<DustGyroNoDrag> : DustGyroHistory {};

template <> struct SimulationData<DustGyroEpsteinWithB> : DustGyroHistory {};

template <> struct SimulationData<DustGyroForced> : DustGyroHistory {};

template <> struct SimulationData<DustGyroDynamicCharge> : DustGyroHistory {};

template <> struct quokka::EOS_Traits<DustGyroEpsteinNoB> : DustGyroEOSTraits {};

template <> struct quokka::EOS_Traits<DustGyroNoDrag> : DustGyroEOSTraits {};

template <> struct quokka::EOS_Traits<DustGyroEpsteinWithB> : DustGyroEOSTraits {};

template <> struct quokka::EOS_Traits<DustGyroForced> : DustGyroEOSTraits {};

template <> struct quokka::EOS_Traits<DustGyroDynamicCharge> : DustGyroEOSTraits {};

template <> struct Physics_Traits<DustGyroEpsteinNoB> : DustGyroPhysicsTraits {};

template <> struct Physics_Traits<DustGyroNoDrag> : DustGyroPhysicsTraits {};

template <> struct Physics_Traits<DustGyroEpsteinWithB> : DustGyroPhysicsTraits {};

template <> struct Physics_Traits<DustGyroForced> : DustGyroPhysicsTraits {};

template <> struct Physics_Traits<DustGyroDynamicCharge> : DustGyroPhysicsTraits {};

template <typename problem_t>
AMREX_GPU_HOST_DEVICE auto computeDustGyroReciprocalStoppingTime(typename DustSources<problem_t>::DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, 1>
{
	if constexpr (GyroCaseParams<problem_t>::enable_epstein_drag) {
		return DustSources<problem_t>::ComputeReciprocalStoppingTimeKwok(state.rhoGas, state.rhoDust, state.relativeVelocityMagnitude, state.soundSpeed,
										 g_dust_grain_radius, g_dust_grain_density, true);
	} else {
		amrex::GpuArray<amrex::Real, 1> alpha{};
		alpha.fill(0.0);
		return alpha;
	}
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroEpsteinNoB>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return computeDustGyroReciprocalStoppingTime<DustGyroEpsteinNoB>(state);
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroNoDrag>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return computeDustGyroReciprocalStoppingTime<DustGyroNoDrag>(state);
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroEpsteinWithB>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return computeDustGyroReciprocalStoppingTime<DustGyroEpsteinWithB>(state);
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroForced>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return computeDustGyroReciprocalStoppingTime<DustGyroForced>(state);
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroDynamicCharge>::ComputeReciprocalStoppingTime(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return computeDustGyroReciprocalStoppingTime<DustGyroDynamicCharge>(state);
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroEpsteinNoB>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {dimensionless_charge_to_mass_ratio};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroNoDrag>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {dimensionless_charge_to_mass_ratio};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroEpsteinWithB>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {dimensionless_charge_to_mass_ratio};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroForced>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {dimensionless_charge_to_mass_ratio};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyroDynamicCharge>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const &state)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {dynamicChargeFromDrift(state.relativeVelocityMagnitude[0])};
}

template <typename problem_t> void setDustGyroInitialConditions(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const int ncomp_cc = Physics_Indices<problem_t>::nvarTotal_cc;
	const double magnetic_energy = 0.5 * GyroCaseParams<problem_t>::magnetic_field_z * GyroCaseParams<problem_t>::magnetic_field_z;
	const double gas_energy = 0.5 * rho_gas * gas_velocity_x0 * gas_velocity_x0 + magnetic_energy;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_cc; ++n) {
			state_cc(i, j, k, n) = 0.0;
		}

		state_cc(i, j, k, HydroSystem<problem_t>::density_index) = rho_gas;
		state_cc(i, j, k, HydroSystem<problem_t>::energy_index) = gas_energy;
		state_cc(i, j, k, HydroSystem<problem_t>::x1Momentum_index) = rho_gas * gas_velocity_x0;

		state_cc(i, j, k, HydroSystem<problem_t>::dustDensity_index) = rho_dust;
		state_cc(i, j, k, HydroSystem<problem_t>::x1DustMomentum_index) = rho_dust * dust_velocity_x0;
	});
}

template <typename problem_t> void setDustGyroFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const int ncomp_fc = Physics_Indices<problem_t>::nvarPerDim_fc;
	double bfield = 0.0;
	if (grid_elem.dir_ == quokka::direction::z) {
		bfield = GyroCaseParams<problem_t>::magnetic_field_z;
	}

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_fc; ++n) {
			state_fc(i, j, k, n) = 0.0;
		}
		state_fc(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) = bfield;
	});
}

template <> void QuokkaSimulation<DustGyroEpsteinNoB>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	setDustGyroInitialConditions<DustGyroEpsteinNoB>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroNoDrag>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	setDustGyroInitialConditions<DustGyroNoDrag>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroEpsteinWithB>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	setDustGyroInitialConditions<DustGyroEpsteinWithB>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroForced>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	setDustGyroInitialConditions<DustGyroForced>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroDynamicCharge>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	setDustGyroInitialConditions<DustGyroDynamicCharge>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroEpsteinNoB>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	setDustGyroFaceVars<DustGyroEpsteinNoB>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroNoDrag>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	setDustGyroFaceVars<DustGyroNoDrag>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroEpsteinWithB>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	setDustGyroFaceVars<DustGyroEpsteinWithB>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroForced>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	setDustGyroFaceVars<DustGyroForced>(grid_elem);
}

template <> void QuokkaSimulation<DustGyroDynamicCharge>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	setDustGyroFaceVars<DustGyroDynamicCharge>(grid_elem);
}

template <typename problem_t> void appendDustGyroHistory(QuokkaSimulation<problem_t> &sim)
{
	auto [_, values] = fextract(sim.state_new_cc_[0], sim.Geom(0), 0, 0.5);

	if (amrex::ParallelDescriptor::IOProcessor()) {
		auto &data = sim.userData_;
		data.t_vec_.push_back(sim.tNew_[0]);

		const double density = values.at(HydroSystem<problem_t>::density_index)[0];
		const double gas_momentum_x = values.at(HydroSystem<problem_t>::x1Momentum_index)[0];
		const double gas_momentum_y = values.at(HydroSystem<problem_t>::x2Momentum_index)[0];
		const double gas_momentum_z = values.at(HydroSystem<problem_t>::x3Momentum_index)[0];
		const double gas_vx = gas_momentum_x / density;
		const double gas_vy = gas_momentum_y / density;
		const double gas_vz = gas_momentum_z / density;
		const double dust_density = values.at(HydroSystem<problem_t>::dustDensity_index)[0];
		const double dust_momentum_x = values.at(HydroSystem<problem_t>::x1DustMomentum_index)[0];
		const double dust_momentum_y = values.at(HydroSystem<problem_t>::x2DustMomentum_index)[0];
		const double dust_momentum_z = values.at(HydroSystem<problem_t>::x3DustMomentum_index)[0];
		const double dust_vx = dust_momentum_x / dust_density;
		const double dust_vy = dust_momentum_y / dust_density;
		const double dust_vz = dust_momentum_z / dust_density;

		data.finite = data.finite && std::isfinite(gas_vx) && std::isfinite(gas_vy) && std::isfinite(gas_vz) && std::isfinite(dust_vx) &&
			      std::isfinite(dust_vy) && std::isfinite(dust_vz);
		data.wx_vec_.push_back(dust_vx - gas_vx);
		data.wy_vec_.push_back(dust_vy - gas_vy);
		data.conservation_error = std::max({data.conservation_error, std::abs(dust_vz - gas_vz), std::abs(gas_momentum_x + dust_momentum_x),
						    std::abs(gas_momentum_y + dust_momentum_y), std::abs(gas_momentum_z + dust_momentum_z)});
	}
}

template <> void QuokkaSimulation<DustGyroEpsteinNoB>::computeAfterTimestep() { appendDustGyroHistory(*this); }

template <> void QuokkaSimulation<DustGyroNoDrag>::computeAfterTimestep() { appendDustGyroHistory(*this); }

template <> void QuokkaSimulation<DustGyroEpsteinWithB>::computeAfterTimestep() { appendDustGyroHistory(*this); }

template <> void QuokkaSimulation<DustGyroForced>::computeAfterTimestep() { appendDustGyroHistory(*this); }

template <> void QuokkaSimulation<DustGyroDynamicCharge>::computeAfterTimestep() { appendDustGyroHistory(*this); }

template <> void QuokkaSimulation<DustGyroForced>::addStrangSplitSources(amrex::MultiFab &state, int lev, amrex::Real time, amrex::Real dt)
{
	amrex::ignore_unused(lev, time);
	using H = HydroSystem<DustGyroForced>;
	const double kick = GyroCaseParams<DustGyroForced>::acceleration * dt;
	auto const arrays = state.arrays();
	amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) {
		auto const cell = arrays[b];
		const double rho = cell(i, j, k, H::density_index);
		cell(i, j, k, H::energy_index) += -kick * cell(i, j, k, H::x1Momentum_index) + 0.5 * rho * kick * kick;
		cell(i, j, k, H::x1Momentum_index) -= rho * kick;
		cell(i, j, k, H::x1DustMomentum_index) += cell(i, j, k, H::dustDensity_index) * kick;
	});
}

template <typename problem_t>
auto runDustGyroSimulation(GirkScheme scheme, double constant_dt, double stop_time, bool enable_coefficient_iteration, double coefficient_tolerance)
    -> SimulationData<problem_t>
{
	auto BCs_cc = quokka::BC<problem_t>(quokka::BCType::int_dir, quokka::BCType::int_dir, quokka::BCType::int_dir);
	using quokka::BCType::mathematicalBndryTypes;
	auto BCs_fc = quokka::BC_fc<problem_t>(mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic);
	QuokkaSimulation<problem_t> sim(BCs_cc, BCs_fc);

	sim.reconstructionOrder_ = 3;
	sim.radiationReconstructionOrder_ = 3;
	sim.plotfileInterval_ = -1;
	sim.cflNumber_ = 1000000.0; // large CFL number to avoid CFL violation
	sim.constantDt_ = constant_dt;
	sim.stopTime_ = stop_time;
	sim.maxTimesteps_ = 10000000;
	sim.dustCoefficientIteration_.enabled = GyroCaseParams<problem_t>::enable_epstein_drag && enable_coefficient_iteration;
	sim.dustCoefficientIteration_.alphaRelativeTolerance = coefficient_tolerance;
	sim.dustCoefficientIteration_.chargeRelativeTolerance = coefficient_tolerance;
	sim.dustGirkScheme_ = scheme;

	sim.setInitialConditions();
	appendDustGyroHistory(sim);
	sim.evolve();

	return sim.userData_;
}

auto analyticEpsteinDriftAmplitude(double t) -> double
{
	const double x = (1.0 + epsilon) * computeInitialReciprocalStoppingTime() * t;
	return initial_drift / (std::cosh(x) + std::sqrt(1.0 + eta * initial_drift * initial_drift) * std::sinh(x));
}

auto analyticEpsteinDrift(double t, double omega_L) -> DriftState
{
	const double amplitude = analyticEpsteinDriftAmplitude(t);
	const double phase = (1.0 + epsilon) * omega_L * t;
	return {.wx = amplitude * std::cos(phase), .wy = -amplitude * std::sin(phase)};
}

auto analyticDynamicChargeDrift(double t) -> DriftState
{
	const double amplitude = analyticEpsteinDriftAmplitude(t);
	const double alpha0 = computeInitialReciprocalStoppingTime();
	const double inverse_speed_scale = std::sqrt(eta) / sound_speed;
	const double magnetic_field = GyroCaseParams<DustGyroDynamicCharge>::magnetic_field_z;
	const double phase = magnetic_field / (alpha0 * initial_drift * inverse_speed_scale) *
				 (std::asinh(inverse_speed_scale * initial_drift) - std::asinh(inverse_speed_scale * amplitude)) -
			     (1.0 + epsilon) * magnetic_field * dynamic_charge_offset * t;
	return {.wx = amplitude * std::cos(phase), .wy = -amplitude * std::sin(phase)};
}

auto analyticGyroDrift(double t, double omega_L) -> DriftState
{
	const double phase = (1.0 + epsilon) * omega_L * t;
	return {.wx = initial_drift * std::cos(phase), .wy = -initial_drift * std::sin(phase)};
}

template <typename AnalyticFn> auto relativeDriftL2Error(const DustGyroHistory &data, AnalyticFn analytic) -> double
{
	double err_sq = 0.0;
	double ref_sq = 0.0;
	for (size_t i = 0; i < data.t_vec_.size(); ++i) {
		DriftState const exact = analytic(data.t_vec_[i]);
		const double dx = data.wx_vec_[i] - exact.wx;
		const double dy = data.wy_vec_[i] - exact.wy;
		err_sq += dx * dx + dy * dy;
		ref_sq += exact.wx * exact.wx + exact.wy * exact.wy;
	}
	return std::sqrt(err_sq / ref_sq);
}

template <typename AnalyticFn> auto meanRelativeDriftError(const DustGyroHistory &data, AnalyticFn analytic) -> double
{
	double error_sum = 0.0;
	for (size_t i = 1; i < data.t_vec_.size(); ++i) {
		DriftState const exact = analytic(data.t_vec_[i]);
		error_sum += std::hypot(data.wx_vec_[i] - exact.wx, data.wy_vec_[i] - exact.wy);
	}
	return error_sum / (static_cast<double>(data.t_vec_.size() - 1) * initial_drift);
}

auto observedOrder(double coarse_error, double fine_error) -> double { return std::log2(coarse_error / fine_error); }

auto maxRelativeAmplitudeError(const DustGyroHistory &data) -> double
{
	double max_err = 0.0;
	for (size_t i = 0; i < data.t_vec_.size(); ++i) {
		const double amplitude = std::sqrt(data.wx_vec_[i] * data.wx_vec_[i] + data.wy_vec_[i] * data.wy_vec_[i]);
		max_err = std::max(max_err, std::abs(amplitude - initial_drift) / initial_drift);
	}
	return max_err;
}

auto andersonRestartPasses() -> bool
{
	using Source = DustSources<DustGyroEpsteinWithB>;
	// The first case gives a finite extrapolated rate that can overflow the stage solve.
	// The other two would overflow or underflow the rate itself.
	constexpr double finite_case = std::is_same_v<amrex::Real, float> ? 3.96 : 3.99;
	for (amrex::Real const rate : {finite_case, 3.999, 4.001}) {
		Source::AndersonHistory history{};
		Source::DustCoefficients const initial{.alpha = {1.0}};
		Source::StageCoefficients guess{initial, initial};
		auto const update = [&](amrex::Real alpha) {
			Source::DustCoefficients const evaluated{.alpha = {alpha}};
			Source::accelerateCoefficients(guess, {evaluated, evaluated}, history, 1.0, 0.0, {1.0});
		};
		update(2.0);
		update(rate);
		if (history.valid || guess[0].alpha[0] != rate || guess[1].alpha[0] != rate) {
			return false;
		}
		// The next pair of evaluations should accelerate again.
		update(rate);
		update(2.0);
		if (!history.valid) {
			return false;
		}
		auto const tolerance = 4 * std::numeric_limits<amrex::Real>::epsilon() * rate;
		for (auto const &stage : guess) {
			auto const alpha = stage.alpha[0];
			if (!std::isfinite(alpha) || std::abs(alpha - rate) > tolerance) {
				return false;
			}
		}
	}
	return true;
}

auto stronglyUnresolvedGyromotionOperatorPasses() -> bool
{
	using DustSystem = DustSources<DustGyroNoDrag>;
	constexpr double omega_dt = 1.0e8;
	auto const c = DustSystem::SelectGirkCoefficients(GirkScheme::T1A2);
	auto const ops = DustSystem::ComputeDustStageAffineOperators(0.0, omega_dt, 0.0, omega_dt, epsilon, 1.0, c.gamma1, c.gamma2, c.beta1, c.beta2);
	amrex::GpuArray<DustSystem::DustStageAffineOperators, 1> const group_ops{ops};
	amrex::GpuArray<DustSystem::Vec3, 1> q_n{};
	q_n[0][0] = 1.0;
	q_n[0][1] = -2.0;
	q_n[0][2] = 3.0;
	DustSystem::Vec3 const b_hat{0.0, 0.0, 1.0};
	auto const gas_stage = DustSystem::SolveGasStageRates(group_ops, q_n, b_hat);
	auto const dust_stage1 = ops.P1.apply(q_n[0], b_hat) + ops.X1.apply(gas_stage.k1, b_hat) + ops.Y1.apply(gas_stage.k2, b_hat);
	auto const dust_stage2 = ops.P2.apply(q_n[0], b_hat) + ops.X2.apply(gas_stage.k1, b_hat) + ops.Y2.apply(gas_stage.k2, b_hat);

	auto const finite_operator = [](DustSystem::ReducedOperator const &op) {
		return std::isfinite(op.coeffPerpendicular) && std::isfinite(op.coeffCross) && std::isfinite(op.coeffParallel);
	};
	auto const finite_vector = [](DustSystem::Vec3 const &vec) { return std::isfinite(vec[0]) && std::isfinite(vec[1]) && std::isfinite(vec[2]); };
	bool const finite = finite_operator(ops.P1) && finite_operator(ops.P2) && finite_operator(ops.X1) && finite_operator(ops.X2) &&
			    finite_operator(ops.Y1) && finite_operator(ops.Y2) && finite_vector(gas_stage.k1) && finite_vector(gas_stage.k2) &&
			    finite_vector(dust_stage1) && finite_vector(dust_stage2);
	double const parallel_rate = std::max({std::abs(gas_stage.k1[2]), std::abs(gas_stage.k2[2]), std::abs(dust_stage1[2]), std::abs(dust_stage2[2])});
	return finite && (parallel_rate < 1.0e-14);
}

namespace
{
void writeDrift(std::ostream &out, double t, double scale, DriftState w, bool variable_charge)
{
	out << t << ',' << scale * t << ',' << w.wx / initial_drift << ',' << w.wy / initial_drift << ','
	    << (variable_charge ? dynamicChargeFromDrift(std::hypot(w.wx, w.wy)) : 1.0) << '\n';
}

void writeHistory(std::ofstream &out, std::string_view name, GirkScheme scheme, std::string_view treatment, DustGyroHistory const &data, double scale)
{
	if (!out.is_open()) {
		return;
	}
	for (size_t i = 0; i < data.t_vec_.size(); ++i) {
		out << name << ',' << quokka::dust::girkSchemeName(scheme) << ',' << treatment << ',';
		writeDrift(out, data.t_vec_[i], scale, {.wx = data.wx_vec_[i], .wy = data.wy_vec_[i]}, name == "dynamic_charge");
	}
}

template <typename AnalyticFn> void writeReference(std::ofstream &out, std::string_view name, double scale, AnalyticFn analytic)
{
	if (!out.is_open()) {
		return;
	}
	for (int i = 0; i <= 1000; ++i) {
		const double t = gyro_stop_time * i / 1000;
		out << name << ",analytic,";
		writeDrift(out, t, scale, analytic(t), name == "dynamic_charge");
	}
}

template <typename Problem>
auto runCase(std::ofstream &history, GirkScheme scheme, std::string_view name, auto analytic, double scale, double tolerance) -> bool
{
	bool passed = true;
	using Params = GyroCaseParams<Problem>;
	const auto data = runDustGyroSimulation<Problem>(scheme, Params::constant_dt, gyro_stop_time, true, default_coefficient_tolerance);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		const double error = relativeDriftL2Error(data, analytic);
		const double conservation = data.conservation_error;
		amrex::Print() << name << " " << quokka::dust::girkSchemeName(scheme) << " L2 drift error = " << error
			       << ", conservation error = " << conservation << "\n";
		passed = data.finite && std::isfinite(error) && conservation < 1.e-10 && error < tolerance;
		if constexpr (!Params::enable_epstein_drag) {
			passed = passed && maxRelativeAmplitudeError(data) < 0.1;
		}
		writeHistory(history, name, scheme, Params::enable_epstein_drag ? "iterated" : "constant", data, scale);
	}
	return passed;
}

auto stiffDrift(std::ofstream &history, std::ofstream &reference, std::ofstream &convergence, bool generate_plot_data) -> bool
{
	using Params = GyroCaseParams<DustGyroForced>;
	using Complex = std::complex<double>;
	constexpr double dt = Params::constant_dt;
	constexpr double omega = Params::omega_L;
	constexpr double acceleration = Params::acceleration;
	static_assert(dt * omega > 1.0); // Fully stiff even at zero drag.
	const double alpha0 = computeInitialReciprocalStoppingTime();
	// Positive root of (alpha(w)^2 + Omega^2) |w|^2 = acceleration^2.
	const double b = alpha0 * alpha0 + omega * omega;
	const double w2 = 2 * acceleration * acceleration / (b + std::sqrt(b * b + 4 * eta * alpha0 * alpha0 * acceleration * acceleration));
	const Complex equilibrium = acceleration / Complex(alpha0 * std::sqrt(1 + eta * w2), omega);
	// Independent continuous ODE, including gas back-reaction and both external forces.
	auto rhs = [=](Complex w) { return 2.0 * (acceleration - Complex(alpha0 * std::sqrt(1 + eta * std::norm(w)), omega) * w); };
	constexpr int substeps = 5000;
	constexpr double h = dt / substeps;
	std::vector<Complex> exact{initial_drift};
	Complex w = initial_drift;
	if (reference.is_open()) {
		reference << "stiff,ODE,";
		writeDrift(reference, 0.0, alpha0, {.wx = initial_drift, .wy = 0.0}, false);
	}
	for (int i = 1; i <= static_cast<int>(gyro_stop_time / dt) * substeps; ++i) {
		const auto k1 = rhs(w);
		const auto k2 = rhs(w + 0.5 * h * k1);
		const auto k3 = rhs(w + 0.5 * h * k2);
		const auto k4 = rhs(w + h * k3);
		w += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
		if (i % substeps == 0) {
			exact.push_back(w);
		}
		if (reference.is_open() && i % 20 == 0) {
			reference << "stiff,ODE,";
			writeDrift(reference, h * i, alpha0, {.wx = w.real(), .wy = w.imag()}, false);
		}
	}
	bool passed = std::abs(exact.back() - equilibrium) < 1.e-10;
	for (bool const iterate : {false, true}) {
		const auto data = runDustGyroSimulation<DustGyroForced>(GirkScheme::T1A2, dt, gyro_stop_time, iterate, convergence_coefficient_tolerance);
		if (!amrex::ParallelDescriptor::IOProcessor()) {
			continue;
		}
		const auto *const treatment = iterate ? "iterated" : "frozen";
		writeHistory(history, "stiff", GirkScheme::T1A2, treatment, data, alpha0);
		if (data.t_vec_.size() != exact.size()) {
			passed = false;
			continue;
		}
		double error = 0;
		for (size_t i = 0; i < exact.size(); ++i) {
			const double diff = std::abs(Complex(data.wx_vec_[i], data.wy_vec_[i]) - exact[i]) / initial_drift;
			passed = passed && std::isfinite(diff) && std::abs(data.t_vec_[i] - static_cast<double>(i) * dt) < 1.e-12;
			error = std::max(error, diff);
		}
		const double final_error = std::abs(Complex(data.wx_vec_.back(), data.wy_vec_.back()) - equilibrium) / std::abs(equilibrium);
		amrex::Print() << "Stiff T1A2 " << treatment << " max drift error/w0 = " << error << ", relative terminal drift error = " << final_error
			       << "\n";
		passed = passed && error < 0.01 && data.finite && data.conservation_error < 1.e-10 && (!iterate || final_error < 0.01);
	}
	if (generate_plot_data) {
		// Check the last two CHC increments for stationarity. The relative terminal drift error
		// e_{w,terminal} = |w_final - w_*| / |w_*| compares the simulated final drift with the physical equilibrium.
		constexpr int steps = 12;
		constexpr double largest_step = 32 * dt;
		for (double const step : {dt, 2 * dt, 4 * dt, 8 * dt, 16 * dt, largest_step}) {
			const double tolerance = step == largest_step ? 1.e-4 : 0.01;
			for (bool const iterate : {false, true}) {
				const auto data =
				    runDustGyroSimulation<DustGyroForced>(GirkScheme::T1A2, step, steps * step, iterate, convergence_coefficient_tolerance);
				if (!amrex::ParallelDescriptor::IOProcessor()) {
					continue;
				}
				if (data.t_vec_.size() != steps + 1 || data.t_vec_.back() != steps * step || !data.finite || data.conservation_error > 1.e-10) {
					passed = false;
					continue;
				}
				auto drift = [&](int n) { return Complex(data.wx_vec_[n], data.wy_vec_[n]); };
				const double residual =
				    std::max(std::abs(drift(steps) - drift(steps - 1)), std::abs(drift(steps - 1) - drift(steps - 2))) / std::abs(equilibrium);
				const double error = std::abs(drift(steps) - equilibrium) / std::abs(equilibrium);
				const auto *const treatment = iterate ? "iterated" : "frozen";
				amrex::Print() << "T1A2 " << treatment << " dt = " << step << ", map residual = " << residual
					       << ", relative terminal drift error = " << error << "\n";
				if (residual > 1.e-10) {
					passed = false;
					continue;
				}
				passed = passed && (!iterate || error < tolerance);
				convergence << "stiff,T1A2," << treatment << ',' << steps << ',' << step << ',' << step * alpha0 << ',' << error << '\n';
			}
		}
	}
	return passed;
}

template <typename Problem, typename AnalyticFn> auto checkConvergence(std::ofstream &out, GirkScheme scheme, AnalyticFn analytic) -> bool
{
	constexpr bool dynamic = std::is_same_v<Problem, DustGyroDynamicCharge>;

	const auto *const name = quokka::dust::girkSchemeName(scheme);
	double minimum_order = 0.8;
	if (scheme == GirkScheme::GL4) {
		minimum_order = 3.8;
	} else if (scheme == GirkScheme::T2A1) {
		minimum_order = 1.8;
	}
	bool passed = true;
	double frozen_error = 0;
	for (bool const iterate : {false, true}) {
		if (!iterate && scheme != GirkScheme::GL4) {
			continue;
		}
		double previous = 0;
		for (int const steps : {40, 80, 160, 320}) {
			const double dt = gyro_stop_time / steps;
			const auto data = runDustGyroSimulation<Problem>(scheme, dt, gyro_stop_time, iterate, convergence_coefficient_tolerance);
			if (!amrex::ParallelDescriptor::IOProcessor()) {
				continue;
			}
			const double error = meanRelativeDriftError(data, analytic);
			const double order = previous > 0 ? observedOrder(previous, error) : 0;
			const auto *const treatment = iterate ? "iterated" : "frozen";
			passed = passed && std::isfinite(error) && data.finite && data.conservation_error < 1.e-10 &&
				 data.t_vec_.size() == static_cast<size_t>(steps) + 1;
			if (steps == 320) {
				amrex::Print() << (dynamic ? "variable" : "constant") << " " << name << " " << treatment << " error = " << error
					       << ", order = " << order << "\n";
				if (iterate) {
					passed = passed && order > minimum_order && error < 0.01 && (scheme != GirkScheme::GL4 || error < frozen_error);
				} else {
					frozen_error = error;
				}
			}
			if (scheme == GirkScheme::GL4 && out.is_open()) {
				out << (dynamic ? "dynamic_charge" : "damped_gyromotion") << ",GL4," << treatment << ',' << steps << ',' << dt << ','
				    << dt * computeInitialReciprocalStoppingTime() << ',' << error << '\n';
			}
			previous = error;
		}
	}
	return passed;
}
} // namespace

auto problem_main() -> int
{
	bool generate_plot_data = false;
	amrex::ParmParse("problem").query("generate_plot_data", generate_plot_data);
	quokka::dust::readDustGrainParams(g_dust_grain_radius, g_dust_grain_density);
	std::ofstream history;
	std::ofstream reference;
	std::ofstream convergence;
	if (generate_plot_data && amrex::ParallelDescriptor::IOProcessor()) {
		history.open("dust_damped_gyromotion_history.csv");
		reference.open("dust_damped_gyromotion_reference.csv");
		convergence.open("dust_damped_gyromotion_convergence.csv");
		history << std::setprecision(17) << "case,scheme,treatment,t,x_plot,wx_norm,wy_norm,xi\n";
		reference << std::setprecision(17) << "case,reference_kind,t,x_plot,wx_norm,wy_norm,xi\n";
		convergence << std::setprecision(17) << "case,scheme,treatment,steps,dt,dt_over_ts0,error\n";
	}
	bool passed = andersonRestartPasses() && stronglyUnresolvedGyromotionOperatorPasses();
	// With the default grain parameters, the two C substeps select T1A2 and T2A1, respectively.
	// Reselecting during iteration previously caused cycling in the first substep.
	// Independent nonlinear solves with each tableau held fixed give the reference velocities.
	constexpr double boundary_dt = 0.173;
	auto const boundary =
	    runDustGyroSimulation<DustGyroEpsteinWithB>(GirkScheme::Automatic, boundary_dt, boundary_dt, true, convergence_coefficient_tolerance);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		passed = passed && boundary.finite && boundary.t_vec_.size() == 2 &&
			 std::hypot(boundary.wx_vec_.back() - 0.09008864939365, boundary.wy_vec_.back() + 3.03091138058923) < 1.e-10;
	}
	const double alpha0 = computeInitialReciprocalStoppingTime();
	constexpr double omega = GyroCaseParams<DustGyroNoDrag>::omega_L;
	auto damping = [](double t) { return analyticEpsteinDrift(t, GyroCaseParams<DustGyroEpsteinNoB>::omega_L); };
	auto gyro = [](double t) { return analyticGyroDrift(t, omega); };
	auto damped = [](double t) { return analyticEpsteinDrift(t, GyroCaseParams<DustGyroEpsteinWithB>::omega_L); };
	writeReference(reference, "pure_damping", alpha0, damping);
	writeReference(reference, "undamped_gyromotion", omega, gyro);
	writeReference(reference, "damped_gyromotion", alpha0, damped);
	writeReference(reference, "dynamic_charge", alpha0, analyticDynamicChargeDrift);

	for (auto scheme : {GirkScheme::GL4, GirkScheme::TP25Resolved, GirkScheme::Midpoint}) {
		const double gyro_tolerance = scheme == GirkScheme::Midpoint ? 0.25 : 0.08;
		passed = runCase<DustGyroEpsteinNoB>(history, scheme, "pure_damping", damping, alpha0, 0.05) && passed;
		passed = runCase<DustGyroNoDrag>(history, scheme, "undamped_gyromotion", gyro, omega, gyro_tolerance) && passed;
		passed = runCase<DustGyroEpsteinWithB>(history, scheme, "damped_gyromotion", damped, alpha0, 0.08) && passed;
	}
	constexpr double trajectory_dt = 0.07;
	constexpr double trajectory_stop_time = 28 * trajectory_dt;
	for (bool const iterate : {false, true}) {
		const auto *const treatment = iterate ? "iterated" : "frozen";
		const auto constant =
		    runDustGyroSimulation<DustGyroEpsteinWithB>(GirkScheme::GL4, trajectory_dt, trajectory_stop_time, iterate, default_coefficient_tolerance);
		if (amrex::ParallelDescriptor::IOProcessor()) {
			writeHistory(history, "constant_charge", GirkScheme::GL4, treatment, constant, alpha0);
			const double error = relativeDriftL2Error(constant, damped);
			amrex::Print() << "Constant charge " << treatment << " L2 drift error = " << error << "\n";
			passed = passed && constant.finite && constant.conservation_error < 1.e-10 && std::isfinite(error) && (!iterate || error < 0.08);
		}
		const auto data =
		    runDustGyroSimulation<DustGyroDynamicCharge>(GirkScheme::GL4, trajectory_dt, trajectory_stop_time, iterate, default_coefficient_tolerance);
		if (amrex::ParallelDescriptor::IOProcessor()) {
			writeHistory(history, "dynamic_charge", GirkScheme::GL4, treatment, data, alpha0);
			const double error = relativeDriftL2Error(data, analyticDynamicChargeDrift);
			const double final_charge = dynamicChargeFromDrift(std::hypot(data.wx_vec_.back(), data.wy_vec_.back()));
			amrex::Print() << "Dynamic charge " << treatment << " L2 drift error = " << error << ", final charge = " << final_charge << "\n";
			passed = passed && std::isfinite(error) && data.finite && data.conservation_error < 1.e-10 &&
				 (!iterate || (error < 1.e-3 && dynamicChargeFromDrift(initial_drift) * final_charge < 0));
		}
	}
	const double radius = g_dust_grain_radius[0];
	g_dust_grain_radius[0] = radius / 20.0;
	passed = stiffDrift(history, reference, convergence, generate_plot_data) && passed;
	g_dust_grain_radius[0] = radius;
	for (auto scheme : {GirkScheme::GL4, GirkScheme::T2A1, GirkScheme::T1A2}) {
		passed = checkConvergence<DustGyroEpsteinWithB>(convergence, scheme, damped) && passed;
	}
	passed = checkConvergence<DustGyroDynamicCharge>(convergence, GirkScheme::GL4, analyticDynamicChargeDrift) && passed;
	if (generate_plot_data && amrex::ParallelDescriptor::IOProcessor()) {
		history.close();
		reference.close();
		convergence.close();
		if (!history || !reference || !convergence) {
			amrex::Print() << "Failed to write dust gyromotion plot data.\n";
			passed = false;
		}
	}
	int status = passed ? 0 : 1;
	amrex::ParallelDescriptor::ReduceIntMax(status);
	amrex::Print() << (status == 0 ? "Dust gyromotion test passed.\n" : "Dust gyromotion test failed.\n");
	return status;
}
