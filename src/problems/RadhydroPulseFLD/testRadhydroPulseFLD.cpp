// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testRadhydroPulseFLD.cpp
/// \brief The advecting radiation pulse of Krumholz et al. (2007, ApJ 667, 626), Section 4.3.2, with implicit
/// flux-limited diffusion radiation: a Gaussian pulse of gas and radiation temperature in total pressure balance
/// diffuses in an optically thick medium (tau = 1.2e4 across the box), at rest and advected by the gas at v0, in the
/// dynamic diffusion regime (v0 tau / c ~ 0.4). The advected pulse, shifted back by v0 t, must match the pulse at rest,
/// which tests the O(v/c) terms of the FLD solver (the radiation enthalpy advection and the work and force terms).
/// The pulse varies along x only, on a thin periodic 3-D box; with amr.max_level > 0 a refined level follows the pulse.

#include <cmath>
#include <vector>

#include "AMReX.H"
#include "AMReX_Array4.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_TagBox.H"

#include "QuokkaSimulation.hpp"
#include "hydro/EOS.hpp"
#include "radiation/radiation_system.hpp"
#include "util/fextract.hpp"
#include "util/fundamental_constants.hpp"

struct PulseProblem {};	   // at rest
struct AdvPulseProblem {}; // advected by the gas

constexpr double T_low = 1.0e7; // K
constexpr double T_hi = 2.0e7;	// K
constexpr double rho0 = 1.2;	// g cm^-3
constexpr double a_rad = C::a_rad;
constexpr double width = 24.0; // cm, of the pulse
constexpr double erad_floor = a_rad * T_low * T_low * T_low * T_low * 1.0e-10;
constexpr double mu = 2.33 * C::m_u;
constexpr double k_B = C::k_B;

AMREX_GPU_MANAGED double kappa0 = 100.;	 // NOLINT
AMREX_GPU_MANAGED double v0_adv = 1.0e6; // NOLINT

template <> struct quokka::EOS_Traits<PulseProblem> {
	static constexpr double mean_molecular_weight = mu;
	static constexpr double gamma = 5. / 3.;
};
template <> struct quokka::EOS_Traits<AdvPulseProblem> {
	static constexpr double mean_molecular_weight = mu;
	static constexpr double gamma = 5. / 3.;
};

template <> struct RadSystem_Traits<PulseProblem> {
	static constexpr bool use_fld = true;
	static constexpr double c_hat_over_c = 1.0;
	static constexpr double Erad_floor = erad_floor;
	static constexpr int beta_order = 1;
};
template <> struct RadSystem_Traits<AdvPulseProblem> {
	static constexpr bool use_fld = true;
	static constexpr double c_hat_over_c = 1.0;
	static constexpr double Erad_floor = erad_floor;
	static constexpr int beta_order = 1;
};

template <> struct Physics_Traits<PulseProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_radiation_enabled = true;
	static constexpr int nGroups = 1;
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
};
template <> struct Physics_Traits<AdvPulseProblem> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_radiation_enabled = true;
	static constexpr int nGroups = 1;
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto compute_initial_Tgas(const double x) -> double
{
	return T_low + (T_hi - T_low) * std::exp(-x * x / (2.0 * width * width));
}

// total (gas + radiation) pressure balance
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto compute_exact_rho(const double x) -> double
{
	const double T = compute_initial_Tgas(x);
	return rho0 * T_low / T + (a_rad * mu / 3. / k_B) * (std::pow(T_low, 4) / T - std::pow(T, 3));
}

template <> AMREX_GPU_HOST_DEVICE auto RadSystem<PulseProblem>::ComputePlanckOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return kappa0;
}
template <> AMREX_GPU_HOST_DEVICE auto RadSystem<AdvPulseProblem>::ComputePlanckOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return kappa0;
}
template <> AMREX_GPU_HOST_DEVICE auto RadSystem<PulseProblem>::ComputeFluxMeanOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return kappa0;
}
template <> AMREX_GPU_HOST_DEVICE auto RadSystem<AdvPulseProblem>::ComputeFluxMeanOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return kappa0;
}

template <typename problem_t> void setPulse(quokka::grid const &grid_elem, const double v0)
{
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = grid_elem.prob_hi_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const amrex::Real x0 = prob_lo[0] + 0.5 * (prob_hi[0] - prob_lo[0]);

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const amrex::Real x = prob_lo[0] + (i + static_cast<amrex::Real>(0.5)) * dx[0];
		const double T = compute_initial_Tgas(x - x0);
		const double rho = compute_exact_rho(x - x0);
		const double Eint = quokka::EOS<problem_t>::ComputeEintFromTgas(rho, T);
		state_cc(i, j, k, RadSystem<problem_t>::radEnergy_index) = a_rad * std::pow(T, 4);
		state_cc(i, j, k, RadSystem<problem_t>::x1RadFlux_index) = 0.;
		state_cc(i, j, k, RadSystem<problem_t>::x2RadFlux_index) = 0.;
		state_cc(i, j, k, RadSystem<problem_t>::x3RadFlux_index) = 0.;
		state_cc(i, j, k, RadSystem<problem_t>::gasDensity_index) = rho;
		state_cc(i, j, k, RadSystem<problem_t>::x1GasMomentum_index) = rho * v0;
		state_cc(i, j, k, RadSystem<problem_t>::x2GasMomentum_index) = 0.;
		state_cc(i, j, k, RadSystem<problem_t>::x3GasMomentum_index) = 0.;
		state_cc(i, j, k, RadSystem<problem_t>::gasEnergy_index) = Eint + 0.5 * rho * v0 * v0;
		state_cc(i, j, k, RadSystem<problem_t>::gasInternalEnergy_index) = Eint;
	});
}

template <> void QuokkaSimulation<PulseProblem>::setInitialConditionsOnGrid(quokka::grid const &grid_elem) { setPulse<PulseProblem>(grid_elem, 0.0); }

template <> void QuokkaSimulation<AdvPulseProblem>::setInitialConditionsOnGrid(quokka::grid const &grid_elem) { setPulse<AdvPulseProblem>(grid_elem, v0_adv); }

// refine the pulse (where T > (T_low + T_hi) / 2 ... at one tenth of the pulse height)
template <typename problem_t> void tagPulse(amrex::MultiFab const &state, amrex::TagBoxArray &tags)
{
	const amrex::Real Erad_threshold = a_rad * std::pow(T_low + 0.1 * (T_hi - T_low), 4);
	for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi) {
		const auto s = state.const_array(mfi);
		const auto tag = tags.array(mfi);
		amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			if (s(i, j, k, RadSystem<problem_t>::radEnergy_index) > Erad_threshold) {
				tag(i, j, k) = amrex::TagBox::SET;
			}
		});
	}
}

template <> void QuokkaSimulation<PulseProblem>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	tagPulse<PulseProblem>(state_new_cc_[lev], tags);
}

template <> void QuokkaSimulation<AdvPulseProblem>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	tagPulse<AdvPulseProblem>(state_new_cc_[lev], tags);
}

// T_rad along x (at the low y and z cells) on the coarse level, after averaging down
template <typename problem_t> auto radiationTemperature(QuokkaSimulation<problem_t> &sim) -> std::vector<double>
{
	auto [position, values] = fextract(sim.state_new_cc_[0], sim.Geom(0), 0, 0.0);
	std::vector<double> Trad(position.size());
	for (size_t i = 0; i < Trad.size(); ++i) {
		Trad[i] = std::pow(values.at(RadSystem<problem_t>::radEnergy_index)[i] / a_rad, 0.25);
	}
	return Trad;
}

auto problem_main() -> int
{
	double max_time = 4.8e-5;
	double error_tol = 0.01;
	amrex::ParmParse pp; // NOLINT
	pp.query("kappa0", kappa0);
	pp.query("v0_adv", v0_adv);
	pp.query("max_time", max_time);
	pp.query("error_tolerance", error_tol);

	// at rest
	QuokkaSimulation<PulseProblem> sim;
	sim.stopTime_ = max_time;
	sim.plotfileInterval_ = -1;
	sim.setInitialConditions();
	sim.evolve();
	const std::vector<double> Trad = radiationTemperature(sim);

	// advected
	QuokkaSimulation<AdvPulseProblem> sim2;
	sim2.stopTime_ = max_time;
	sim2.plotfileInterval_ = -1;
	sim2.setInitialConditions();
	sim2.evolve();
	const std::vector<double> Trad2 = radiationTemperature(sim2);

	// shift the advected pulse back by v0 t, interpolating linearly between cells (periodic)
	const int nx = static_cast<int>(Trad.size());
	const double dx = sim2.Geom(0).CellSize(0);
	const double shift = v0_adv * sim2.tNew_[0] / dx; // in cells
	double err_norm = 0.;
	double sol_norm = 0.;
	for (int i = 0; i < nx; ++i) {
		const double source = static_cast<double>(i) + shift;
		const int i0 = static_cast<int>(std::floor(source));
		const double w = source - static_cast<double>(i0);
		const int ia = ((i0 % nx) + nx) % nx;
		const int ib = (ia + 1) % nx;
		const double shifted = (1.0 - w) * Trad2[ia] + w * Trad2[ib];
		err_norm += std::abs(shifted - Trad[i]);
		sol_norm += std::abs(Trad[i] - T_low);
	}
	const double rel_error = err_norm / sol_norm;
	amrex::Print() << "Advected pulse: shift = " << shift << " cells, relative L1 error of T_rad - T_low = " << rel_error << " (tolerance " << error_tol
		       << ")\n";
	return (rel_error < error_tol) ? 0 : 1;
}
