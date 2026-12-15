/// \file testDustGyromotionDiagnostics.cpp
/// \brief Gyromotion and drag heating diagnostics for charged dust.
///

#include "QuokkaSimulation.hpp"
#include "util/fextract.hpp"
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numbers>

struct DustGyromotionDiagnostics {};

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
constexpr double gas_velocity_x0 = -epsilon * initial_relative_drift / (1.0 + epsilon);
constexpr double dust_velocity_x0 = initial_relative_drift / (1.0 + epsilon);
constexpr double analytic_total_energy = initial_internal_energy + 0.5 * magnetic_field_z * magnetic_field_z +
					 0.5 * rho_gas * gas_velocity_x0 * gas_velocity_x0 + 0.5 * rho_dust * dust_velocity_x0 * dust_velocity_x0;
using quokka::dust::GirkScheme;

// Set once per run before the device-side coefficient callbacks.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double drag_rate = 0.0;
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables)
AMREX_GPU_MANAGED double charge = 1.0;
} // namespace

template <> struct quokka::EOS_Traits<DustGyromotionDiagnostics> {
	static constexpr double mean_molecular_weight = 1.0;
	static constexpr double gamma = 1.4;
};

template <> struct Physics_Traits<DustGyromotionDiagnostics> : DefaultPhysicsTraits {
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
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyromotionDiagnostics>::ComputeReciprocalStoppingTime(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {drag_rate};
}

template <>
AMREX_GPU_HOST_DEVICE auto DustSources<DustGyromotionDiagnostics>::ComputeDustDimensionlessChargeToMassRatio(DustCoefficientState const & /*state*/)
    -> amrex::GpuArray<amrex::Real, nDustGroups_>
{
	return {charge};
}

template <> void QuokkaSimulation<DustGyromotionDiagnostics>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	using Hydro = HydroSystem<DustGyromotionDiagnostics>;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const int ncomp_cc = Physics_Indices<DustGyromotionDiagnostics>::nvarTotal_cc;
	const double magnetic_energy = 0.5 * magnetic_field_z * magnetic_field_z;
	const double gas_kinetic_energy = 0.5 * rho_gas * gas_velocity_x0 * gas_velocity_x0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_cc; ++n) {
			state_cc(i, j, k, n) = 0.0;
		}

		state_cc(i, j, k, Hydro::density_index) = rho_gas;
		state_cc(i, j, k, Hydro::energy_index) = initial_internal_energy + magnetic_energy + gas_kinetic_energy;
		state_cc(i, j, k, Hydro::internalEnergy_index) = initial_internal_energy;
		state_cc(i, j, k, Hydro::x1Momentum_index) = rho_gas * gas_velocity_x0;

		state_cc(i, j, k, Hydro::dustDensity_index) = rho_dust;
		state_cc(i, j, k, Hydro::x1DustMomentum_index) = rho_dust * dust_velocity_x0;
	});
}

template <> void QuokkaSimulation<DustGyromotionDiagnostics>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const int ncomp_fc = Physics_Indices<DustGyromotionDiagnostics>::nvarPerDim_fc;
	const double bfield = (grid_elem.dir_ == quokka::direction::z) ? magnetic_field_z : 0.0;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		for (int n = 0; n < ncomp_fc; ++n) {
			state_fc(i, j, k, n) = 0.0;
		}
		state_fc(i, j, k, Physics_Indices<DustGyromotionDiagnostics>::mhdFirstIndex) = bfield;
	});
}

// One-step runs probe the stability function. Multi-step runs compare heating at a fixed time.
auto runDiagnostic(std::ofstream &csv, char const *series, GirkScheme scheme, double dt, int steps, double weight) -> bool
{
	using quokka::BCType::mathematicalBndryTypes;
	auto BCs_cc = quokka::BC<DustGyromotionDiagnostics>(quokka::BCType::int_dir);
	auto BCs_fc =
	    quokka::BC_fc<DustGyromotionDiagnostics>(mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic, mathematicalBndryTypes::periodic);
	QuokkaSimulation<DustGyromotionDiagnostics> sim(BCs_cc, BCs_fc);

	sim.plotfileInterval_ = -1;
	sim.cflNumber_ = 1000000.0;
	sim.constantDt_ = dt;
	sim.stopTime_ = steps * dt;
	sim.maxTimesteps_ = steps;
	sim.dustGirkScheme_ = scheme;
	sim.dustEnergyWeights_.Omega = weight;
	sim.print_dust_counter_ = false;
	sim.setInitialConditions();
	sim.evolve();

	auto [positions, values] = fextract(sim.state_new_cc_[0], sim.Geom(0), 0, 0.5);
	amrex::ignore_unused(positions);
	if (!amrex::ParallelDescriptor::IOProcessor()) {
		return true;
	}

	using Hydro = HydroSystem<DustGyromotionDiagnostics>;
	std::array<double, 3> w{};
	double total = values.at(Hydro::energy_index)[0];
	double internal = total - 0.5 * magnetic_field_z * magnetic_field_z;
	bool passed = sim.istep[0] == steps && std::abs(sim.tNew_[0] - steps * dt) < 1.e-12;
	for (int d = 0; d < 3; ++d) {
		const double pg = values.at(Hydro::x1Momentum_index + d)[0];
		const double pd = values.at(Hydro::x1DustMomentum_index + d)[0];
		w[d] = pd / rho_dust - pg / rho_gas;
		total += 0.5 * pd * pd / rho_dust;
		internal -= 0.5 * pg * pg / rho_gas;
		passed = passed && std::abs(pg + pd) < 1.e-10;
	}
	const double delta_energy = total - analytic_total_energy;
	const double heat = internal - initial_internal_energy;
	const double auxiliary = values.at(Hydro::internalEnergy_index)[0];
	passed = passed && std::abs(w[2]) < 1.e-10 && std::abs(auxiliary - internal) < 1.e-9 && std::isfinite(delta_energy);
	if (weight == 1.0 || charge == 0.0) {
		passed = passed && std::abs(delta_energy) < 1.e-9;
	}
	if (weight == 0.0 && drag_rate == 0.0) {
		passed = passed && std::abs(heat) < 1.e-9;
	}
	csv << series << "," << quokka::dust::girkSchemeName(scheme) << "," << dt << "," << steps << "," << drag_rate << "," << charge * magnetic_field_z << ","
	    << weight << "," << w[0] << "," << w[1] << "," << heat << "," << delta_energy << "\n";
	return passed;
}

// Invert the unwrapped T1A2 phase error on 1 <= x = |Omega_L| dt <= 10.
auto stiffPhasePoint(double target) -> double
{
	double lo = 1.0;
	double hi = 10.0;
	for (int i = 0; i < 55; ++i) {
		const double x = 0.5 * (lo + hi);
		const double phase = 2.0 * (x + std::atan(x) - std::atan2(2.0 * x, 1.0 - 2.0 * x * x));
		if (phase < target) {
			lo = x;
		} else {
			hi = x;
		}
	}
	return 0.5 * (lo + hi);
}

auto problem_main() -> int
{
	std::ofstream csv;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		csv.open("dust_gyromotion_diagnostics.csv");
		csv << std::setprecision(17) << "series,scheme,dt,steps,alpha,omega,weight,wx,wy,heat,delta_energy\n";
	}
	bool passed = true;
	// About ten samples per decade, with each branch boundary owned by the next regime.
	for (int i = 0; i < 17; ++i) {
		const double x = 0.01 * std::pow(50.0, i / 17.0);
		for (auto const scheme : {GirkScheme::GL4, GirkScheme::TP25Resolved, GirkScheme::Midpoint}) {
			passed = runDiagnostic(csv, "gyro", scheme, x / omega_L, 1, 0.0) && passed;
		}
	}
	for (int i = 0; i < 3; ++i) {
		const double x = 0.5 * std::exp2(i / 3.0);
		passed = runDiagnostic(csv, "gyro", GirkScheme::T2A1, x / omega_L, 1, 0.0) && passed;
	}
	for (int i = 0; i <= 10; ++i) {
		const double x = std::pow(10.0, i / 10.0);
		passed = runDiagnostic(csv, "gyro", GirkScheme::T1A2, x / omega_L, 1, 0.0) && passed;
	}
	// Approach each wrapped phase zero from the left so it can be shown on a log scale.
	constexpr double phase_offset = std::numbers::pi / 64.0;
	for (int k = 0; k <= 10; ++k) {
		const double target = k * std::numbers::pi / 2.0;
		const double x = stiffPhasePoint(k % 4 == 0 ? target - phase_offset : target);
		passed = runDiagnostic(csv, "phase", GirkScheme::T1A2, x / omega_L, 1, 0.0) && passed;
	}
	for (double const x : {0.49, 0.5, 0.51, 0.75, 0.99, 1.0, 1.01}) {
		passed = runDiagnostic(csv, "boundary", GirkScheme::Automatic, x / omega_L, 1, 0.0) && passed;
	}

	// Same initial kinetic energy and field throughout. Switch off charge for pure drag.
	constexpr double alpha = omega_L / 100.0;
	constexpr double end_time = 10.0 / omega_L;
	for (auto const [rate, xi] :
	     {std::array{alpha, 0.0}, std::array{alpha, dimensionless_charge_to_mass_ratio}, std::array{0.0, dimensionless_charge_to_mass_ratio}}) {
		drag_rate = rate;
		charge = xi;
		for (double const weight : {0.0, 1.0}) {
			for (int const steps : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
				passed = runDiagnostic(csv, "energy", GirkScheme::Automatic, end_time / steps, steps, weight) && passed;
			}
			// Separate single-step stiff limit at dt/t_s = 1, 10, 100.
			for (double const ratio : {1.0, 10.0, 100.0}) {
				passed = runDiagnostic(csv, "stiff", GirkScheme::Automatic, ratio / alpha, 1, weight) && passed;
			}
		}
	}
	if (amrex::ParallelDescriptor::IOProcessor()) {
		csv.close();
		passed = passed && csv.good();
	}
	int failed = passed ? 0 : 1;
	amrex::ParallelDescriptor::ReduceIntMax(failed);
	return failed;
}
