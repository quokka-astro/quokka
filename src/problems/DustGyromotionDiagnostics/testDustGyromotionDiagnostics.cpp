/// \file testDustGyromotionDiagnostics.cpp
/// \brief Pure gyromotion amplitude, phase, and energy diagnostics for charged dust.
///

#include "QuokkaSimulation.hpp"
#include "util/fextract.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

struct DustGyromotionDiagnostics {};

using DustPureGyromotion = DustGyromotionDiagnostics;

namespace
{
constexpr double rho_gas = 1.0;
constexpr double epsilon = 1.0;
constexpr double rho_dust = epsilon * rho_gas;
// An adiabatic gas is required to compare the two energy weights.
constexpr double initial_internal_energy = 2.5;
constexpr double dimensionless_charge_to_mass_ratio = 1.0;
constexpr double magnetic_field_z = 5.0;
constexpr double initial_relative_drift = 10.0;

constexpr double omega_L = dimensionless_charge_to_mass_ratio * magnetic_field_z;
constexpr double omega_rel = (1.0 + epsilon) * omega_L;
constexpr double gas_velocity_x0 = -epsilon * initial_relative_drift / (1.0 + epsilon);
constexpr double dust_velocity_x0 = initial_relative_drift / (1.0 + epsilon);
constexpr double analytic_total_energy = initial_internal_energy + 0.5 * magnetic_field_z * magnetic_field_z +
					 0.5 * rho_gas * gas_velocity_x0 * gas_velocity_x0 + 0.5 * rho_dust * dust_velocity_x0 * dust_velocity_x0;
using quokka::dust::GirkScheme;

constexpr double third_decade_factor = 2.154434690031884;
constexpr double two_thirds_decade_factor = 4.641588833612778;
// Keep the timestep sweep fixed in units of the inverse gyrofrequency.
constexpr double gyro_time = 1.0 / omega_L;
constexpr std::array<double, 17> requested_dt_values = [] {
	std::array<double, 17> timesteps = {
	    1.0e-2 / third_decade_factor,      1.0e-2, third_decade_factor * 1.0e-2, two_thirds_decade_factor * 1.0e-2, 1.0e-1, third_decade_factor * 1.0e-1,
	    two_thirds_decade_factor * 1.0e-1, 1.0,    third_decade_factor,	     two_thirds_decade_factor,		1.0e1,	third_decade_factor * 1.0e1,
	    two_thirds_decade_factor * 1.0e1,  1.0e2,  third_decade_factor * 1.0e2,  two_thirds_decade_factor * 1.0e2,	1.0e3};
	for (double &dt : timesteps) {
		dt *= gyro_time;
	}
	return timesteps;
}();
constexpr std::array<GirkScheme, 3> resolved_rk_schemes = {GirkScheme::TP25Resolved, GirkScheme::GL4, GirkScheme::Midpoint};
constexpr int energy_diagnostic_steps = 20;
constexpr int theory_sample_count = 401;
constexpr double theory_dt_max = third_decade_factor * 1.0e1 * gyro_time;
constexpr double stiff_phase_step = std::numbers::pi / 4.0;
constexpr double stiff_phase_zero_offset = std::numbers::pi / 64.0;
constexpr double stiff_numerical_phase_step = std::numbers::pi;
constexpr double stiff_numerical_dense_dt_max = 10.0 * gyro_time;
constexpr int stiff_numerical_sparse_phase_stride = 3;
constexpr double conservative_dt_factor = 1.333521432163324; // 10^(1/8)
constexpr double plot_floor = std::numeric_limits<double>::epsilon();

struct GyroSample {
	double requested_dt;
	double conservative_requested_dt;
	double effective_dt;
	double theta;
	double amplitude_ratio;
	double delta_log_amplitude;
	double delta_phase;
	double abs_delta_log_amplitude;
	double abs_delta_phase;
	double mean_absolute_relative_energy_error;
	double conservative_mean_absolute_relative_energy_error;
	double momentum_conservation_error;
	bool used_resolved_branch;
};

struct SchemeSweepResult {
	GirkScheme scheme;
	std::vector<GyroSample> samples;
};

struct GyroPhaseSample {
	double requested_dt;
	double abs_delta_phase;
	bool used_resolved_branch;
};

struct SchemePhaseSweepResult {
	GirkScheme scheme;
	std::vector<GyroPhaseSample> samples;
};

} // namespace

template <> struct SimulationData<DustPureGyromotion> {
	std::vector<double> t_vec_;
	std::vector<double> wx_vec_;
	std::vector<double> wy_vec_;
	std::vector<double> wz_vec_;
	std::vector<double> center_momentum_x_vec_;
	std::vector<double> center_momentum_y_vec_;
	std::vector<double> center_momentum_z_vec_;
	std::vector<double> total_energy_vec_;
};

template <> struct quokka::EOS_Traits<DustPureGyromotion> {
	static constexpr double mean_molecular_weight = 1.0;
	static constexpr double gamma = 1.4;
};

template <> struct Physics_Traits<DustPureGyromotion> : DefaultPhysicsTraits {
	static constexpr bool is_self_gravity_enabled = false;
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numMassScalars = 0;
	static constexpr int numPassiveScalars = numMassScalars + 0;
	static constexpr bool is_radiation_enabled = false;
	static constexpr bool is_dust_enabled = true;
	static constexpr int nDustGroups = 1;
	static constexpr bool is_mhd_enabled = true;
	static constexpr int nGroups = 1;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1.0;
	static constexpr double gravitational_constant = 1.0;
	static constexpr double c_light = 1.0;
	static constexpr double radiation_constant = 1.0;
	static constexpr ResistivityModel resistivity_model = ResistivityModel::none;
	static constexpr ViscosityModel viscosity_model = ViscosityModel::none;
};

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustPureGyromotion>::ComputeReciprocalStoppingTime(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, 1> alpha{};
	alpha[0] = 0.0;
	return alpha;
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustPureGyromotion>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	amrex::GpuArray<amrex::Real, 1> dimensionless_charge_to_mass_ratio_array{};
	dimensionless_charge_to_mass_ratio_array[0] = dimensionless_charge_to_mass_ratio;
	return dimensionless_charge_to_mass_ratio_array;
}

template <> void QuokkaSimulation<DustPureGyromotion>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const int ncomp_cc = Physics_Indices<DustPureGyromotion>::nvarTotal_cc;
	const double magnetic_energy = 0.5 * magnetic_field_z * magnetic_field_z;
	const double gas_kinetic_energy = 0.5 * rho_gas * gas_velocity_x0 * gas_velocity_x0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_cc; ++n) {
			state_cc(i, j, k, n) = 0.0;
		}

		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::density_index) = rho_gas;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::energy_index) = initial_internal_energy + magnetic_energy + gas_kinetic_energy;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::internalEnergy_index) = initial_internal_energy;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x1Momentum_index) = rho_gas * gas_velocity_x0;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x2Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x3Momentum_index) = 0.0;

		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::dustDensity_index) = rho_dust;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x1DustMomentum_index) = rho_dust * dust_velocity_x0;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x2DustMomentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<DustPureGyromotion>::x3DustMomentum_index) = 0.0;
	});
}

template <> void QuokkaSimulation<DustPureGyromotion>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const int ncomp_fc = Physics_Indices<DustPureGyromotion>::nvarPerDim_fc;
	const double bfield = (grid_elem.dir_ == quokka::direction::z) ? magnetic_field_z : 0.0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_fc; ++n) {
			state_fc(i, j, k, n) = 0.0;
		}
		state_fc(i, j, k, Physics_Indices<DustPureGyromotion>::mhdFirstIndex) = bfield;
	});
}

void recordHistory(QuokkaSimulation<DustPureGyromotion> &sim)
{
	auto [_, values] = fextract(sim.state_new_cc_[0], sim.Geom(0), 0, 0.5);

	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return;
	}

	auto &data = sim.userData_;
	data.t_vec_.push_back(sim.tNew_[0]);

	const double gas_density = values.at(HydroSystem<DustPureGyromotion>::density_index)[0];
	const double gas_momentum_x = values.at(HydroSystem<DustPureGyromotion>::x1Momentum_index)[0];
	const double gas_momentum_y = values.at(HydroSystem<DustPureGyromotion>::x2Momentum_index)[0];
	const double gas_momentum_z = values.at(HydroSystem<DustPureGyromotion>::x3Momentum_index)[0];
	const double gas_vx = gas_momentum_x / gas_density;
	const double gas_vy = gas_momentum_y / gas_density;
	const double gas_vz = gas_momentum_z / gas_density;

	const double dust_density = values.at(HydroSystem<DustPureGyromotion>::dustDensity_index)[0];
	const double dust_momentum_x = values.at(HydroSystem<DustPureGyromotion>::x1DustMomentum_index)[0];
	const double dust_momentum_y = values.at(HydroSystem<DustPureGyromotion>::x2DustMomentum_index)[0];
	const double dust_momentum_z = values.at(HydroSystem<DustPureGyromotion>::x3DustMomentum_index)[0];
	const double dust_vx = dust_momentum_x / dust_density;
	const double dust_vy = dust_momentum_y / dust_density;
	const double dust_vz = dust_momentum_z / dust_density;
	const double gas_total_energy = values.at(HydroSystem<DustPureGyromotion>::energy_index)[0];
	const double dust_kinetic_energy = 0.5 * dust_density * (dust_vx * dust_vx + dust_vy * dust_vy + dust_vz * dust_vz);

	data.wx_vec_.push_back(dust_vx - gas_vx);
	data.wy_vec_.push_back(dust_vy - gas_vy);
	data.wz_vec_.push_back(dust_vz - gas_vz);
	data.center_momentum_x_vec_.push_back(gas_momentum_x + dust_momentum_x);
	data.center_momentum_y_vec_.push_back(gas_momentum_y + dust_momentum_y);
	data.center_momentum_z_vec_.push_back(gas_momentum_z + dust_momentum_z);
	data.total_energy_vec_.push_back(gas_total_energy + dust_kinetic_energy);
}

template <> void QuokkaSimulation<DustPureGyromotion>::computeAfterTimestep() { recordHistory(*this); }

auto resolvedBranchThresholdDt() -> double { return 1.0 / std::abs(omega_L); }

auto usesResolvedBranch(double effective_dt) -> bool { return effective_dt < resolvedBranchThresholdDt(); }

auto runGyroSimulation(GirkScheme scheme, double constant_dt, double omega_Omega, int steps) -> SimulationData<DustPureGyromotion>
{
	amrex::ParmParse pp;
	pp.add("constant_dt", constant_dt);
	pp.add("stop_time", steps * constant_dt);
	pp.add("max_timesteps", steps);
	pp.add("suppress_output", 1);
	pp.add("show_performance_hints", 0);

	using quokka::BCType::mathematicalBndryTypes;
	auto BCs_cc = quokka::BC<DustPureGyromotion>(quokka::BCType::int_dir);
	auto BCs_fc = quokka::BC_fc<DustPureGyromotion>(mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic);
	QuokkaSimulation<DustPureGyromotion> sim(BCs_cc, BCs_fc);

	sim.reconstructionOrder_ = 3;
	sim.radiationReconstructionOrder_ = 3;
	sim.plotfileInterval_ = -1;
	sim.cflNumber_ = 1000000.0;
	sim.constantDt_ = constant_dt;
	sim.stopTime_ = steps * constant_dt;
	sim.maxTimesteps_ = steps;
	// Reproduce the original two-branch comparison used by the analytic curves.
	sim.dustGirkScheme_ = usesResolvedBranch(constant_dt) ? scheme : GirkScheme::T1A2;
	sim.dustEnergyWeights_.Omega = omega_Omega;
	sim.print_dust_counter_ = false;

	sim.setInitialConditions();
	recordHistory(sim);
	sim.evolve();

	return sim.userData_;
}

auto phaseFromRelativeState(double wx, double wy) -> double { return std::atan2(-wy, wx); }

auto phaseError(double wx, double wy, double theta) -> double { return std::remainder(phaseFromRelativeState(wx, wy) - theta, 2.0 * std::numbers::pi); }

auto maxMomentumConservationError(SimulationData<DustPureGyromotion> const &data) -> double
{
	double max_err = 0.0;
	for (size_t i = 0; i < data.t_vec_.size(); ++i) {
		max_err = std::max(max_err, std::abs(data.center_momentum_x_vec_[i]));
		max_err = std::max(max_err, std::abs(data.center_momentum_y_vec_[i]));
		max_err = std::max(max_err, std::abs(data.center_momentum_z_vec_[i]));
		max_err = std::max(max_err, std::abs(data.wz_vec_[i]));
	}
	return max_err;
}

auto meanAbsoluteRelativeEnergyError(SimulationData<DustPureGyromotion> const &data) -> double
{
	double error_sum = 0.0;
	for (size_t i = 1; i < data.total_energy_vec_.size(); ++i) {
		error_sum += std::abs((data.total_energy_vec_[i] - analytic_total_energy) / analytic_total_energy);
	}
	return error_sum / static_cast<double>(data.total_energy_vec_.size() - 1);
}

auto theoryResolvedDeltaLogAmplitude(GirkScheme scheme, double theta) -> double
{
	switch (scheme) {
		case GirkScheme::GL4:
		case GirkScheme::Midpoint:
			return 0.0;
		case GirkScheme::TP25Resolved:
			return -std::pow(theta, 4) / 192.0;
		default:
			amrex::Abort("Unexpected resolved scheme");
			return {};
	}
}

auto theoryResolvedDeltaPhase(GirkScheme scheme, double theta) -> double
{
	switch (scheme) {
		case GirkScheme::GL4:
			return -std::pow(theta, 5) / 11520.0;
		case GirkScheme::Midpoint:
			return -std::pow(theta, 3) / 48.0;
		case GirkScheme::TP25Resolved:
			return -std::pow(theta, 5) / 720.0;
		default:
			amrex::Abort("Unexpected resolved scheme");
			return {};
	}
}

auto unwrappedTheoryStiffDeltaPhase(double theta) -> double
{
	const double arg_g = 2.0 * (std::atan2(theta, 1.0 - theta * theta / 2.0) - std::atan(theta / 2.0));
	return arg_g - theta;
}

auto theoryStiffDeltaPhase(double theta) -> double { return std::remainder(unwrappedTheoryStiffDeltaPhase(theta), 2.0 * std::numbers::pi); }

auto theoryStiffDeltaLogAmplitude(double theta) -> double { return std::log((1.0 + theta * theta / 4.0) / (1.0 + theta * theta * theta * theta / 4.0)); }

auto timestepAtStiffPhase(double target_phase) -> double
{
	double dt_lower = resolvedBranchThresholdDt();
	double dt_upper = theory_dt_max;
	for (int i = 0; i < 60; ++i) {
		const double dt_midpoint = 0.5 * (dt_lower + dt_upper);
		if (unwrappedTheoryStiffDeltaPhase(omega_rel * dt_midpoint) > target_phase) {
			dt_lower = dt_midpoint;
		} else {
			dt_upper = dt_midpoint;
		}
	}
	return 0.5 * (dt_lower + dt_upper);
}

auto stiffTheoryTimesteps() -> std::vector<double>
{
	const double dt_min = resolvedBranchThresholdDt();
	const double phase_max = unwrappedTheoryStiffDeltaPhase(omega_rel * dt_min);
	const double phase_min = unwrappedTheoryStiffDeltaPhase(omega_rel * theory_dt_max);
	const int first_phase_index = static_cast<int>(std::ceil(phase_min / stiff_phase_step));
	const int last_phase_index = static_cast<int>(std::floor(phase_max / stiff_phase_step));

	std::vector<double> timesteps = {dt_min};
	for (int index = last_phase_index; index >= first_phase_index; --index) {
		const double target_phase = static_cast<double>(index) * stiff_phase_step;
		if (index % 8 == 0) {
			for (double const offset : {stiff_phase_zero_offset, -stiff_phase_zero_offset}) {
				const double offset_phase = target_phase + offset;
				if (offset_phase < phase_max && offset_phase > phase_min) {
					timesteps.push_back(timestepAtStiffPhase(offset_phase));
				}
			}
		} else {
			timesteps.push_back(timestepAtStiffPhase(target_phase));
		}
	}
	timesteps.push_back(theory_dt_max);
	return timesteps;
}

auto stiffNumericalTimesteps() -> std::vector<double>
{
	const double dt_min = resolvedBranchThresholdDt();
	const double phase_max = unwrappedTheoryStiffDeltaPhase(omega_rel * dt_min);
	const double phase_min = unwrappedTheoryStiffDeltaPhase(omega_rel * theory_dt_max);
	const int first_phase_index = static_cast<int>(std::ceil(phase_min / stiff_numerical_phase_step));
	const int last_phase_index = static_cast<int>(std::floor(phase_max / stiff_numerical_phase_step));

	std::vector<double> timesteps = {dt_min};
	for (int index = last_phase_index; index >= first_phase_index; --index) {
		double target_phase = static_cast<double>(index) * stiff_numerical_phase_step;
		if (index % 2 == 0) {
			target_phase += stiff_phase_zero_offset;
		}
		if (target_phase < phase_max && target_phase > phase_min) {
			const double timestep = timestepAtStiffPhase(target_phase);
			if (timestep <= stiff_numerical_dense_dt_max || index % stiff_numerical_sparse_phase_stride == 0) {
				timesteps.push_back(timestep);
			}
		}
	}
	timesteps.push_back(theory_dt_max);
	return timesteps;
}

auto computeGyroSample(GirkScheme scheme, double requested_dt) -> GyroSample
{
	SimulationData<DustPureGyromotion> const data = runGyroSimulation(scheme, requested_dt, 0.0, energy_diagnostic_steps);
	const double conservative_requested_dt = conservative_dt_factor * requested_dt;
	SimulationData<DustPureGyromotion> const conservative_data = runGyroSimulation(scheme, conservative_requested_dt, 1.0, energy_diagnostic_steps);
	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return {};
	}
	const double effective_dt = data.t_vec_[1] - data.t_vec_[0];
	const double wx = data.wx_vec_[1];
	const double wy = data.wy_vec_[1];
	const double amplitude_ratio = std::sqrt(wx * wx + wy * wy) / initial_relative_drift;
	const double delta_log_amplitude = std::log(amplitude_ratio);
	const double theta = omega_rel * effective_dt;
	const double delta_phase = phaseError(wx, wy, theta);
	return GyroSample{
	    .requested_dt = requested_dt,
	    .conservative_requested_dt = conservative_requested_dt,
	    .effective_dt = effective_dt,
	    .theta = theta,
	    .amplitude_ratio = amplitude_ratio,
	    .delta_log_amplitude = delta_log_amplitude,
	    .delta_phase = delta_phase,
	    .abs_delta_log_amplitude = std::max(std::abs(delta_log_amplitude), plot_floor),
	    .abs_delta_phase = std::max(std::abs(delta_phase), plot_floor),
	    .mean_absolute_relative_energy_error = meanAbsoluteRelativeEnergyError(data),
	    .conservative_mean_absolute_relative_energy_error = meanAbsoluteRelativeEnergyError(conservative_data),
	    .momentum_conservation_error = maxMomentumConservationError(data),
	    .used_resolved_branch = usesResolvedBranch(effective_dt),
	};
}

auto computeGyroPhaseSample(GirkScheme scheme, double requested_dt) -> GyroPhaseSample
{
	SimulationData<DustPureGyromotion> const data = runGyroSimulation(scheme, requested_dt, 0.0, 1);
	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return {};
	}
	const double effective_dt = data.t_vec_[1] - data.t_vec_[0];
	const double delta_phase = phaseError(data.wx_vec_[1], data.wy_vec_[1], omega_rel * effective_dt);
	return {
	    .requested_dt = requested_dt,
	    .abs_delta_phase = std::max(std::abs(delta_phase), plot_floor),
	    .used_resolved_branch = usesResolvedBranch(effective_dt),
	};
}

auto runSchemeSweep(GirkScheme scheme) -> SchemeSweepResult
{
	SchemeSweepResult result{.scheme = scheme, .samples = {}};
	result.samples.reserve(requested_dt_values.size());
	for (double const requested_dt : requested_dt_values) {
		result.samples.push_back(computeGyroSample(scheme, requested_dt));
	}
	return result;
}

auto runPhaseSweep(SchemeSweepResult const &base_run) -> SchemePhaseSweepResult
{
	SchemePhaseSweepResult result{.scheme = base_run.scheme, .samples = {}};
	for (GyroSample const &sample : base_run.samples) {
		if (sample.used_resolved_branch) {
			result.samples.push_back({
			    .requested_dt = sample.requested_dt,
			    .abs_delta_phase = sample.abs_delta_phase,
			    .used_resolved_branch = true,
			});
		}
	}
	for (double const requested_dt : stiffNumericalTimesteps()) {
		result.samples.push_back(computeGyroPhaseSample(base_run.scheme, requested_dt));
	}
	return result;
}

void writeSweepCsv(std::vector<SchemeSweepResult> const &runs)
{
	std::ofstream file("dust_gyromotion_diagnostics.csv");
	file << std::setprecision(17);
	file << "scheme,requested_dt,conservative_requested_dt,effective_dt,theta,amplitude_ratio,delta_log_amplitude,delta_phase,"
		"abs_delta_log_amplitude,abs_delta_phase,mean_absolute_relative_energy_error,conservative_mean_absolute_relative_energy_error,"
		"momentum_conservation_error,used_resolved_branch,resolved_stiff_boundary_dt,plot_floor\n";
	for (auto const &run : runs) {
		for (auto const &sample : run.samples) {
			file << quokka::dust::girkSchemeName(run.scheme) << "," << sample.requested_dt << "," << sample.conservative_requested_dt << ","
			     << sample.effective_dt << "," << sample.theta << "," << sample.amplitude_ratio << "," << sample.delta_log_amplitude << ","
			     << sample.delta_phase << "," << sample.abs_delta_log_amplitude << "," << sample.abs_delta_phase << ","
			     << sample.mean_absolute_relative_energy_error << "," << sample.conservative_mean_absolute_relative_energy_error << ","
			     << sample.momentum_conservation_error << "," << (sample.used_resolved_branch ? 1 : 0) << "," << resolvedBranchThresholdDt() << ","
			     << plot_floor << "\n";
		}
	}
}

void writePhaseSweepCsv(std::vector<SchemePhaseSweepResult> const &runs)
{
	std::ofstream file("dust_gyromotion_phase_diagnostics.csv");
	file << std::setprecision(17);
	file << "scheme,requested_dt,abs_delta_phase,used_resolved_branch,resolved_stiff_boundary_dt,plot_floor\n";
	for (auto const &run : runs) {
		for (auto const &sample : run.samples) {
			file << quokka::dust::girkSchemeName(run.scheme) << "," << sample.requested_dt << "," << sample.abs_delta_phase << ","
			     << (sample.used_resolved_branch ? 1 : 0) << "," << resolvedBranchThresholdDt() << "," << plot_floor << "\n";
		}
	}
}

void writeTheoryRow(std::ofstream &file, GirkScheme scheme, double requested_dt)
{
	const double theta = omega_rel * requested_dt;
	const bool used_resolved_branch = usesResolvedBranch(requested_dt);
	const double delta_log_amplitude = used_resolved_branch ? theoryResolvedDeltaLogAmplitude(scheme, theta) : theoryStiffDeltaLogAmplitude(theta);
	const double delta_phase = used_resolved_branch ? theoryResolvedDeltaPhase(scheme, theta) : theoryStiffDeltaPhase(theta);
	file << quokka::dust::girkSchemeName(scheme) << "," << requested_dt << "," << delta_log_amplitude << "," << delta_phase << ","
	     << (used_resolved_branch ? 1 : 0) << "\n";
}

void writeTheoryCsv()
{
	std::ofstream file("dust_gyromotion_diagnostics_theory.csv");
	file << std::setprecision(17);
	file << "scheme,requested_dt,theory_delta_log_amplitude,theory_delta_phase,used_resolved_branch\n";
	const double log_dt_min = std::log(requested_dt_values.front());
	const double log_dt_max = std::log(requested_dt_values.back());
	const std::vector<double> stiff_timesteps = stiffTheoryTimesteps();
	for (GirkScheme const scheme : resolved_rk_schemes) {
		for (int i = 0; i < theory_sample_count; ++i) {
			const double fraction = static_cast<double>(i) / static_cast<double>(theory_sample_count - 1);
			const double requested_dt = std::exp(log_dt_min + fraction * (log_dt_max - log_dt_min));
			if (usesResolvedBranch(requested_dt)) {
				writeTheoryRow(file, scheme, requested_dt);
			}
		}
		for (double const requested_dt : stiff_timesteps) {
			writeTheoryRow(file, scheme, requested_dt);
		}
	}
}

auto problem_main() -> int
{
	bool write_csv = true;
	amrex::ParmParse const pp("problem");
	pp.query("write_csv", write_csv);

	std::vector<SchemeSweepResult> runs;
	runs.reserve(resolved_rk_schemes.size());
	for (GirkScheme const scheme : resolved_rk_schemes) {
		runs.push_back(runSchemeSweep(scheme));
	}
	std::vector<SchemePhaseSweepResult> phase_runs;
	phase_runs.reserve(runs.size());
	for (SchemeSweepResult const &run : runs) {
		phase_runs.push_back(runPhaseSweep(run));
	}

	int status = 0;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		const double conservation_tol = 1.0e-12;
		bool passed = true;

		amrex::Print() << "\nPure gyromotion diagnostic parameters:\n";
		amrex::Print() << "  omega_L = " << omega_L << "\n";
		amrex::Print() << "  omega_rel = " << omega_rel << "\n";
		amrex::Print() << "  initial relative drift = " << initial_relative_drift << "\n";
		amrex::Print() << "  analytic total energy = " << analytic_total_energy << "\n";
		amrex::Print() << "  energy diagnostic steps = " << energy_diagnostic_steps << "\n";
		amrex::Print() << "  resolved/stiff threshold dt = " << resolvedBranchThresholdDt() << "\n";
		amrex::Print() << "\nPure gyromotion diagnostics:\n";

		for (auto const &run : runs) {
			for (auto const &sample : run.samples) {
				amrex::Print() << "[" << quokka::dust::girkSchemeName(run.scheme) << "] requested dt = " << sample.requested_dt
					       << ", conservative requested dt = " << sample.conservative_requested_dt
					       << ", effective dt = " << sample.effective_dt << ", theta = " << sample.theta
					       << ", branch = " << (sample.used_resolved_branch ? "resolved" : "stiff")
					       << ", amplitude ratio = " << sample.amplitude_ratio << ", delta log amplitude = " << sample.delta_log_amplitude
					       << ", delta phase = " << sample.delta_phase
					       << ", mean absolute relative energy error = " << sample.mean_absolute_relative_energy_error
					       << ", conservative mean absolute relative energy error = "
					       << sample.conservative_mean_absolute_relative_energy_error
					       << ", momentum conservation error = " << sample.momentum_conservation_error << "\n";

				if (!std::isfinite(sample.delta_log_amplitude) || !std::isfinite(sample.delta_phase) ||
				    !std::isfinite(sample.mean_absolute_relative_energy_error) ||
				    !std::isfinite(sample.conservative_mean_absolute_relative_energy_error) ||
				    !std::isfinite(sample.momentum_conservation_error) ||
				    (sample.conservative_mean_absolute_relative_energy_error > conservation_tol) ||
				    (sample.momentum_conservation_error > conservation_tol)) {
					passed = false;
				}
			}
		}
		for (auto const &run : phase_runs) {
			for (auto const &sample : run.samples) {
				if (!std::isfinite(sample.abs_delta_phase)) {
					passed = false;
				}
			}
		}

		if (!passed) {
			status = 1;
			amrex::Print() << "\nTest FAILED: pure gyromotion diagnostics violated a tolerance.\n";
		} else {
			amrex::Print() << "\nTest PASSED: pure gyromotion diagnostics completed successfully.\n";
		}
		if (write_csv) {
			writeSweepCsv(runs);
			writePhaseSweepCsv(phase_runs);
			writeTheoryCsv();
		}
	}

	amrex::ParallelDescriptor::ReduceIntMax(status);
	return status;
}
