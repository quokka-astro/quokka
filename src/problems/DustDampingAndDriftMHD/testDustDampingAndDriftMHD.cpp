// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#include "QuokkaSimulation.hpp"
#include "util/fextract.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <string>
#include <vector>

// Uniform multispecies damping and differential-force drift.
namespace uniform_dust
{
// Changed between the forced and unforced runs.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
double gas_acceleration_y = 0.0;
constexpr double gamma = 1.4;
constexpr double pressure = 1.0;
constexpr double magnetic_field = 1.0;
// Updated for each regime and read by device-side source callbacks.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED amrex::GpuArray<double, 2> stopping_times = {0.2, 2.0e-6};
constexpr amrex::GpuArray<double, 3> initial_velocity = {1.0, 2.0, 0.5};
const double initial_momentum = initial_velocity[0] + initial_velocity[1] + initial_velocity[2];
const double initial_total_energy =
    pressure / (gamma - 1.0) + 0.5 * magnetic_field * magnetic_field +
    0.5 * (initial_velocity[0] * initial_velocity[0] + initial_velocity[1] * initial_velocity[1] + initial_velocity[2] * initial_velocity[2]);
using Complex = std::complex<double>;
using Pair = std::array<Complex, 2>;
using Velocities = std::array<std::array<double, 3>, 3>;

struct Sample {
	double time;
	Velocities velocity;
	double gas_energy;
	double external_work;
};

// Spectral projectors of the full coupled relative operator, not isolated species.
auto evolveModes(Pair const &initial, Complex factor, double time, bool integral = false) -> Pair
{
	const double a1 = 1.0 / stopping_times[0];
	const double a2 = 1.0 / stopping_times[1];
	const double fast_rate = a1 + a2 + std::sqrt(a1 * a1 - a1 * a2 + a2 * a2);
	const double slow_rate = 3.0 * a1 * a2 / fast_rate;
	const Complex fast = factor * fast_rate;
	const Complex slow = factor * slow_rate;
	// M = factor * [[2 a1, a2], [a1, 2 a2]] for equal fluid densities.
	const Pair applied = {factor * (2.0 * a1 * initial[0] + a2 * initial[1]), factor * (a1 * initial[0] + 2.0 * a2 * initial[1])};
	const Complex fast_multiplier = integral ? (std::exp(fast * time) - 1.0) / fast : std::exp(fast * time);
	const Complex slow_multiplier = integral ? (std::exp(slow * time) - 1.0) / slow : std::exp(slow * time);
	Pair result{};
	for (int g = 0; g < 2; ++g) {
		const Complex fast_mode = (applied[g] - slow * initial[g]) / (fast - slow);
		result[g] = fast_multiplier * fast_mode + slow_multiplier * (initial[g] - fast_mode);
	}
	return result;
}

auto exactState(double time) -> Sample
{
	const Pair parallel = evolveModes(Pair{initial_velocity[1] - initial_velocity[0], initial_velocity[2] - initial_velocity[0]}, -1.0, time);
	Pair steady{};
	Pair offset{};
	for (int g = 0; g < 2; ++g) {
		// w_y + i w_z: w cross B_x has eigenvalue -i B_x.
		steady[g] = -gas_acceleration_y * stopping_times[g] / Complex(3.0, 3.0);
		offset[g] = -steady[g];
	}
	const Pair transverse = evolveModes(offset, {-1.0, -1.0}, time);
	const Pair integrated = evolveModes(offset, {-1.0, -1.0}, time, true);
	Sample result{.time = time, .velocity = {}, .gas_energy = 0.0, .external_work = 0.0};
	result.velocity[0] = {initial_momentum / 3.0, gas_acceleration_y * time / 3.0, 0.0};
	for (int g = 0; g < 2; ++g) {
		const std::array<double, 3> drift = {parallel[g].real(), (steady[g] + transverse[g]).real(), (steady[g] + transverse[g]).imag()};
		for (int d = 0; d < 3; ++d) {
			result.velocity[g + 1][d] = drift[d]; // Add the gas velocity below after reconstructing it.
			result.velocity[0][d] -= drift[d] / 3.0;
		}
	}
	result.external_work = gas_acceleration_y * gas_acceleration_y * time * time / 6.0;
	for (int g = 0; g < 2; ++g) {
		result.external_work -= gas_acceleration_y * (steady[g] * time + integrated[g]).real() / 3.0;
	}
	result.gas_energy = initial_total_energy + result.external_work;
	for (int g = 1; g < 3; ++g) {
		for (int d = 0; d < 3; ++d) {
			result.velocity[g][d] += result.velocity[0][d];
			result.gas_energy -= 0.5 * result.velocity[g][d] * result.velocity[g][d];
		}
	}
	return result;
}
} // namespace uniform_dust

struct DustDampingAndDriftMHD {};

template <> struct SimulationData<DustDampingAndDriftMHD> {
	std::vector<uniform_dust::Sample> history;
	double external_work = 0.0;
};

template <> struct quokka::EOS_Traits<DustDampingAndDriftMHD> {
	static constexpr double mean_molecular_weight = 1.0;
	static constexpr double gamma = uniform_dust::gamma;
};

template <> struct Physics_Traits<DustDampingAndDriftMHD> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_dust_enabled = true;
	static constexpr bool is_mhd_enabled = true;
	static constexpr int nDustGroups = 2;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double boltzmann_constant = 1.0;
	static constexpr double gravitational_constant = 1.0;
	static constexpr double c_light = 1.0;
	static constexpr double radiation_constant = 1.0;
};

using UniformHydro = HydroSystem<DustDampingAndDriftMHD>;
constexpr int dust_stride = Physics_Indices<DustDampingAndDriftMHD>::numDustVarsPerGroup;

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustDampingAndDriftMHD>::ComputeReciprocalStoppingTime(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {1.0 / uniform_dust::stopping_times[0], 1.0 / uniform_dust::stopping_times[1]};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustDampingAndDriftMHD>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	// B_x = 1 and code units give Omega_i = xi_i = alpha_i.
	return {1.0 / uniform_dust::stopping_times[0], 1.0 / uniform_dust::stopping_times[1]};
}

template <> void QuokkaSimulation<DustDampingAndDriftMHD>::setInitialConditionsOnGrid(quokka::grid const &grid)
{
	auto const state = grid.array_;
	auto const initial_velocity = uniform_dust::initial_velocity;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < Physics_Indices<DustDampingAndDriftMHD>::nvarTotal_cc; ++n) {
			state(i, j, k, n) = 0.0;
		}
		state(i, j, k, UniformHydro::density_index) = 1.0;
		state(i, j, k, UniformHydro::x1Momentum_index) = initial_velocity[0];
		state(i, j, k, UniformHydro::internalEnergy_index) = uniform_dust::pressure / (uniform_dust::gamma - 1.0);
		state(i, j, k, UniformHydro::energy_index) =
		    uniform_dust::pressure / (uniform_dust::gamma - 1.0) +
		    0.5 * (initial_velocity[0] * initial_velocity[0] + uniform_dust::magnetic_field * uniform_dust::magnetic_field);
		for (int g = 0; g < 2; ++g) {
			state(i, j, k, UniformHydro::dustDensity_index + g * dust_stride) = 1.0;
			state(i, j, k, UniformHydro::x1DustMomentum_index + g * dust_stride) = initial_velocity[g + 1];
		}
	});
}

template <> void QuokkaSimulation<DustDampingAndDriftMHD>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid)
{
	auto const state = grid.array_;
	const double field = grid.dir_ == quokka::direction::x ? uniform_dust::magnetic_field : 0.0;
	amrex::ParallelFor(grid.indexRange_, [=] AMREX_GPU_DEVICE(int i, int j, int k) { state(i, j, k, 0) = field; });
}

void recordUniformHistory(QuokkaSimulation<DustDampingAndDriftMHD> &sim)
{
	auto [positions, values] = fextract(sim.state_new_cc_[0], sim.Geom(0), 0, 0.5);
	amrex::ignore_unused(positions);
	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return;
	}
	uniform_dust::Sample sample{
	    .time = sim.tNew_[0], .velocity = {}, .gas_energy = values.at(UniformHydro::energy_index)[0], .external_work = sim.userData_.external_work};
	for (int fluid = 0; fluid < 3; ++fluid) {
		const int density = fluid == 0 ? UniformHydro::density_index : UniformHydro::dustDensity_index + (fluid - 1) * dust_stride;
		const int momentum = fluid == 0 ? UniformHydro::x1Momentum_index : UniformHydro::x1DustMomentum_index + (fluid - 1) * dust_stride;
		for (int d = 0; d < 3; ++d) {
			sample.velocity[fluid][d] = values.at(momentum + d)[0] / values.at(density)[0];
		}
	}
	sim.userData_.history.push_back(sample);
}

template <> void QuokkaSimulation<DustDampingAndDriftMHD>::computeAfterTimestep() { recordUniformHistory(*this); }

template <> void QuokkaSimulation<DustDampingAndDriftMHD>::addStrangSplitSources(amrex::MultiFab &state, int lev, amrex::Real time, amrex::Real dt)
{
	amrex::ignore_unused(time);
	if (uniform_dust::gas_acceleration_y != 0.0) {
		const double kick = dt * uniform_dust::gas_acceleration_y;
		const double mean_momentum = state.sum(UniformHydro::x2Momentum_index) / static_cast<double>(Geom(lev).Domain().numPts());
		// The work density below assumes spatially uniform gas with unit density.
		userData_.external_work += kick * mean_momentum + 0.5 * kick * kick;
		auto const arrays = state.arrays();
		amrex::ParallelFor(state, [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) {
			auto const cell = arrays[box];
			const double rho = cell(i, j, k, UniformHydro::density_index);
			const double momentum = cell(i, j, k, UniformHydro::x2Momentum_index);
			cell(i, j, k, UniformHydro::energy_index) += kick * momentum + 0.5 * rho * kick * kick;
			cell(i, j, k, UniformHydro::x2Momentum_index) += rho * kick;
		});
	}
}

auto checkSourceTimescales() -> bool
{
	using Source = DustSources<DustDampingAndDriftMHD>;
	using Scheme = quokka::dust::GirkScheme;
	const amrex::GpuArray<amrex::Real, 2> density = {1.0, 1.0};
	const amrex::GpuArray<amrex::Real, 2> rates = {5.0, 5.0e5};
	const amrex::GpuArray<amrex::Real, 2> zero = {0.0, 0.0};
	auto const scales = Source::ComputeSourceTimescales(1.0, density, rates, rates, rates, rates);
	bool passed = std::abs(scales.fast * std::numbers::sqrt2 * (1.0e6 + 5.0) - 1.0) < 1.0e-14;
	passed = passed && std::abs(scales.slow * std::numbers::sqrt2 * 5.0 - 1.0) < 1.0e-14;
	passed = passed && Source::SelectGirkScheme(scales.fast * 0.5, scales) == Scheme::GL4;
	passed = passed && Source::SelectGirkScheme(scales.fast, scales) == Scheme::T2A1;
	passed = passed && Source::SelectGirkScheme(scales.slow, scales) == Scheme::T1A2;
	auto const empty = Source::ComputeSourceTimescales(1.0, zero, rates, rates, rates, rates);
	auto const uncoupled = Source::ComputeSourceTimescales(1.0, density, zero, zero, zero, zero);
	passed = passed && std::isinf(empty.fast) && std::isinf(empty.slow) && std::isinf(uncoupled.fast) && std::isinf(uncoupled.slow);
	const amrex::GpuArray<amrex::Real, 2> one_active = {1.0, 0.0};
	auto const excluded = Source::ComputeSourceTimescales(1.0, one_active, rates, zero, rates, zero);
	passed = passed && excluded.fast == 0.1 && excluded.slow == 0.2;
	const amrex::GpuArray<amrex::Real, 2> one_rate = {5.0, 0.0};
	auto const free_species = Source::ComputeSourceTimescales(1.0, density, one_rate, zero, one_rate, zero);
	passed = passed && free_species.fast == 0.1 && free_species.slow == 0.2 && Source::SelectGirkScheme(1.0, free_species) == Scheme::T1A2;
	auto const one_stage_free = Source::ComputeSourceTimescales(1.0, density, one_rate, zero, rates, zero);
	return passed && std::isinf(one_stage_free.slow) && Source::SelectGirkScheme(1.0, one_stage_free) == Scheme::T2A1;
}

auto runDampingAndDrift(std::string const &case_name, double timestep, quokka::dust::GirkScheme expected_branch, quokka::dust::GirkScheme scheme,
			std::ofstream &csv, std::ofstream &reference, double stop_time = 4.0) -> int
{
	using uniform_dust::exactState;
	using uniform_dust::gas_acceleration_y;
	using uniform_dust::initial_momentum;
	using uniform_dust::initial_total_energy;
	using uniform_dust::stopping_times;
	auto BCs = quokka::BC<DustDampingAndDriftMHD>(quokka::BCType::int_dir);
	using quokka::BCType::mathematicalBndryTypes;
	auto face_BCs =
	    quokka::BC_fc<DustDampingAndDriftMHD>(mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic);
	QuokkaSimulation<DustDampingAndDriftMHD> sim(BCs, face_BCs);
	sim.cflNumber_ = 1.0e6;
	sim.dustGirkScheme_ = scheme;
	sim.constantDt_ = timestep;
	sim.stopTime_ = stop_time;
	sim.plotfileInterval_ = -1;
	sim.setInitialConditions();
	recordUniformHistory(sim);
	sim.evolve();
	const amrex::GpuArray<amrex::Real, 2> density = {1.0, 1.0};
	const amrex::GpuArray<amrex::Real, 2> rates = {1.0 / stopping_times[0], 1.0 / stopping_times[1]};
	auto const scales = DustSources<DustDampingAndDriftMHD>::ComputeSourceTimescales(1.0, density, rates, rates, rates, rates);
	auto const selected = DustSources<DustDampingAndDriftMHD>::SelectGirkScheme(timestep, scales);
	bool passed = selected == expected_branch;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		if (reference.is_open() && scheme == quokka::dust::GirkScheme::Automatic) {
			std::vector<double> times;
			for (int n = 0; n <= 1000; ++n) {
				times.push_back(stop_time * n / 1000.0);
			}
			// Resolve the initial fast transient in the analytic curve only.
			for (int n = 0; n < 200; ++n) {
				times.push_back(std::pow(10.0, -9.0 + 9.0 * n / 200.0));
			}
			std::sort(times.begin(), times.end());
			for (double const time : times) {
				auto const exact = exactState(time);
				reference << case_name << "," << time;
				for (auto const &velocity : exact.velocity) {
					reference << "," << std::sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
				}
				for (int g = 1; g < 3; ++g) {
					for (int d = 1; d < 3; ++d) {
						reference << "," << exact.velocity[g][d] - exact.velocity[0][d];
					}
				}
				reference << "," << exact.gas_energy << "\n";
			}
		}
		double velocity_error = 0.0;
		double energy_error = 0.0;
		double momentum_error = 0.0;
		double energy_conservation_error = 0.0;
		for (auto const &sample : sim.userData_.history) {
			auto const exact = exactState(sample.time);
			if (csv.is_open()) {
				csv << case_name << "," << quokka::dust::girkSchemeName(scheme) << "," << sample.time;
			}
			double total_energy = sample.gas_energy;
			std::array<double, 3> momentum{};
			for (int fluid = 0; fluid < 3; ++fluid) {
				for (int d = 0; d < 3; ++d) {
					const double v = sample.velocity[fluid][d];
					passed = passed && std::isfinite(v);
					velocity_error = std::max(velocity_error, std::abs(v - exact.velocity[fluid][d]));
					momentum[d] += v;
					if (fluid > 0) {
						total_energy += 0.5 * v * v;
					}
					if (csv.is_open()) {
						csv << "," << v << "," << exact.velocity[fluid][d];
					}
				}
			}
			passed = passed && std::isfinite(sample.gas_energy) && std::isfinite(sample.external_work);
			energy_conservation_error =
			    std::max(energy_conservation_error, std::abs(total_energy - initial_total_energy - sample.external_work) / initial_total_energy);
			momentum_error = std::max(momentum_error, std::abs(momentum[0] - initial_momentum));
			momentum_error = std::max(momentum_error, std::abs(momentum[1] - gas_acceleration_y * sample.time));
			momentum_error = std::max(momentum_error, std::abs(momentum[2]));
			energy_error = std::max(energy_error, std::abs(sample.gas_energy - exact.gas_energy) / initial_total_energy);
			if (csv.is_open()) {
				csv << "," << sample.gas_energy << "," << exact.gas_energy << "," << sample.external_work << "," << exact.external_work << ","
				    << stopping_times[0] << "," << stopping_times[1] << "," << timestep << "\n";
			}
		}
		double final_drift_error = 0.0;
		if (gas_acceleration_y != 0.0) {
			auto const &last = sim.userData_.history.back();
			for (int g = 0; g < 2; ++g) {
				const double scale = gas_acceleration_y * stopping_times[g] / 3.0;
				const double wy = last.velocity[g + 1][1] - last.velocity[0][1];
				const double wz = last.velocity[g + 1][2] - last.velocity[0][2];
				final_drift_error =
				    std::max(final_drift_error, std::hypot(wy + 0.5 * scale, wz - 0.5 * scale) / (std::abs(scale) / std::numbers::sqrt2));
			}
		}
		// Check the actual step spacing, including the final step, rather than only the requested dt.
		passed = passed && std::abs(sim.userData_.history.back().time - stop_time) < 1.0e-12;
		for (std::size_t n = 1; n < sim.userData_.history.size(); ++n) {
			passed = passed && std::abs(sim.userData_.history[n].time - sim.userData_.history[n - 1].time - timestep) < 1.0e-12;
		}
		amrex::Print() << "Automatic selector result = " << quokka::dust::girkSchemeName(selected) << ", dt = " << timestep
			       << ", tau_fast = " << scales.fast << ", tau_slow = " << scales.slow << "\n";
		amrex::Print() << case_name << " [" << quokka::dust::girkSchemeName(scheme) << "]\nMaximum velocity error = " << velocity_error
			       << "\nNormalized energy error = " << energy_error << "\nMomentum error = " << momentum_error
			       << "\nEnergy conservation error = " << energy_conservation_error << "\nRelative final drift error = " << final_drift_error
			       << "\n";
		passed = passed && momentum_error < 1.0e-9 && energy_conservation_error < 1.0e-9;
		if (scheme == quokka::dust::GirkScheme::Automatic) {
			// The stiff case deliberately resolves neither source timescale; use separate accuracy budgets.
			const double velocity_tolerance = expected_branch == quokka::dust::GirkScheme::GL4 ? 1.0e-4 : 0.05;
			// Empirical budget for CHC forced-heating error, not a rigorous error bound.
			const double energy_tolerance = 0.01 + gas_acceleration_y * gas_acceleration_y * sim.stopTime_ * timestep / initial_total_energy;
			passed = passed && velocity_error < velocity_tolerance && energy_error < energy_tolerance && final_drift_error < 0.1;
		}
	}
	int failed = passed ? 0 : 1;
	amrex::ParallelDescriptor::ReduceIntMax(failed);
	return failed;
}

auto problem_main() -> int
{
	using uniform_dust::gas_acceleration_y;
	using uniform_dust::stopping_times;
	using Scheme = quokka::dust::GirkScheme;
	bool generate_plot_data = false;
	bool convergence = false;
	amrex::ParmParse const pp("problem");
	pp.query("generate_plot_data", generate_plot_data);
	pp.query("generate_convergence_data", convergence);
	std::ofstream csv;
	std::ofstream reference;
	if ((generate_plot_data || convergence) && amrex::ParallelDescriptor::IOProcessor()) {
		if (convergence) {
			csv.open("dust_damping_and_drift_mhd_convergence.csv");
		} else {
			csv.open("dust_damping_and_drift_mhd_history.csv");
			reference.open("dust_damping_and_drift_mhd_reference.csv");
			reference << std::setprecision(17) << "case,t,vg,vd1,vd2,w1_y,w1_z,w2_y,w2_z,gas_energy\n";
		}
		csv << std::setprecision(17) << "case,scheme,t";
		for (int fluid = 0; fluid < 3; ++fluid) {
			for (int d = 0; d < 3; ++d) {
				csv << ",v" << fluid << "_" << d << ",exact_v" << fluid << "_" << d;
			}
		}
		csv << ",gas_energy,exact_gas_energy,external_work,exact_external_work,ts1,ts2,dt\n";
	}
	int status = checkSourceTimescales() ? 0 : 1;
	amrex::ParallelDescriptor::ReduceIntMax(status);
	constexpr std::array schemes = {Scheme::GL4, Scheme::TP25Resolved, Scheme::T2A1, Scheme::T1A2};
	constexpr amrex::GpuArray<double, 2> resolved = {0.2, 0.02};
	constexpr amrex::GpuArray<double, 2> separated = {0.2, 2.0e-6};
	if (convergence) {
		stopping_times = resolved;
		gas_acceleration_y = 0.0;
		for (int const steps : {40, 86, 186, 400, 862}) {
			for (auto const scheme : schemes) {
				status = std::max(status, runDampingAndDrift("damping_resolved", 0.2 / steps, Scheme::GL4, scheme, csv, reference, 0.2));
			}
		}
		stopping_times = separated;
		gas_acceleration_y = 1.0;
		// Compare the settled transverse drift at each dt, not transients at a common end time.
		for (int n = -2; n <= 5; ++n) {
			const double dt = std::pow(10.0, n / 3.0);
			const int steps = dt < 10.0 ? 16 : 2;
			for (auto const scheme : {Scheme::T2A1, Scheme::T1A2}) {
				status = std::max(status, runDampingAndDrift("drift_stiff", dt, Scheme::T1A2, scheme, csv, reference, steps * dt));
			}
		}
		if (amrex::ParallelDescriptor::IOProcessor()) {
			csv.close();
			if (!csv) {
				amrex::Print() << "Failed to write convergence history.\n";
				status = 1;
			}
		}
		amrex::ParallelDescriptor::ReduceIntMax(status);
		return status;
	}
	const std::array<char const *, 3> regimes = {"resolved", "mixed", "stiff"};
	const std::array<double, 3> timesteps = {0.005, 0.1, 0.5};
	const std::array<Scheme, 3> branches = {Scheme::GL4, Scheme::T2A1, Scheme::T1A2};
	for (int regime = 0; regime < 3; ++regime) {
		stopping_times = regime == 0 ? resolved : separated;
		for (bool const forced : {false, true}) {
			gas_acceleration_y = forced ? 1.0 : 0.0;
			const std::string case_name = std::string(forced ? "drift_" : "damping_") + regimes[regime];
			status = std::max(status, runDampingAndDrift(case_name, timesteps[regime], branches[regime], Scheme::Automatic, csv, reference));
			if (generate_plot_data) {
				for (auto const scheme : schemes) {
					status = std::max(status, runDampingAndDrift(case_name, timesteps[regime], branches[regime], scheme, csv, reference));
				}
			}
		}
	}
	return status;
}
