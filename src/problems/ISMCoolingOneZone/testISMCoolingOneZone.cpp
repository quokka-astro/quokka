// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testISMCoolingOneZone.cpp
/// \brief Tests of the network thermophotochemistry_ism_handwritten, selected by ism_test.mode.
///
/// Mode "startup" constructs a QuokkaSimulation with a uniform gas cell and runs one step. It exercises the startup checks of the photochemistry
/// cooling path (G0_external, ism_cooling.grackle_nT_table and the metallicity of the table), which abort with a message naming the parameter.
///
/// Mode "equilibrium" evolves a row of cells at fixed n_H from 1e-2 to 1e2 cm^-3 for 1 Gyr (G0 = 1, Z' = 1, no photons, hydro off) and compares their
/// temperatures with the Python integration of the same ODE (extern/cooling/ism_cooling_reference.py, ism_equilibrium_reference.csv), then checks that
/// they have settled and that the curve has a warm and a cold phase. It is 1D only.
///
/// Mode "hot_cell" takes one step of fixed length of a row of hot cells (n_H = 1e-2, T = 1e6 K, x_H+ = 0.5, G0 = 1) with a uniform chemical-band
/// photon field. The hot-cell step must ionize them fully and bring E_int to the Python integration of the same ODE (hot_cell_reference in
/// extern/cooling/ism_cooling_reference.py, ism_hot_cell_reference.csv), and the photons must be attenuated by dust only. One cell has a density below
/// photochemistry.min_density_allowed and must come out bit-unchanged. It is 1D only.
///
/// Mode "cross_threshold" takes two steps of a cell that starts hot (n_H = 1, T = 3e4 K, x_H+ = 0.5). After the first it must be fully ionized and
/// below T_th = 2e4 K, and after the second the burn must have run, so that H+ has begun to recombine. It is 1D only.
///
/// Mode "hot_cell_no_G0" takes one step of a dense hot cell (n_H = 100, T = 1e6 K) with G0 = 0 and a cooling time much shorter than the step. Without
/// heating, Lambda_net > 0 at every T of the table, so the hot-cell step must stop cooling at max(temperature_floor, table T_min): the step must finish
/// with a finite T >= temperature_floor. It is 1D only.
///
/// Mode "jacobian" is a host-only unit test:
///
/// For six gas states, chosen so that every branch of n_e^max is active in at least one (asserted), with G0 = 1, it checks that
///  - every entry of Network::jac matches a centred finite difference of Network::rhs, with n_gamma = 1e-3 and again with no photons (so that
///    photoheating does not set the scale of the energy row and the entries of the ISM terms are resolved),
///  - get_ism_energy_terms matches a centred finite difference of its own value in T, n_HI and n_H+, and
///  - the specific energy rate of Network::rhs equals the sum of the rate functions of cooling/ISMCooling.hpp called directly.

#include "AMReX.H"
#include "AMReX_Array.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

#include "QuokkaSimulation.hpp"
#include "cooling/GrackleNTTable.hpp"
#include "cooling/ISMCooling.hpp"
#include "hydro/EOS.hpp"
#include "microphysics/burn_state.hpp"
#include "microphysics/burner.hpp"
#include "microphysics/microphysics_traits.hpp"
#include "networks/thermophotochemistry_ism_handwritten/network.hpp"
#include "networks/thermophotochemistry_ism/ism_network.hpp"
#include "radiation/photochemistry.hpp"
#include "util/fextract.hpp"
#include "util/fundamental_constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ISM = quokka::ISMCooling;

struct ISMCoolingOneZone {};

template <> struct Microphysics_Traits<ISMCoolingOneZone> : DefaultMicrophysicsTraits {
	using Network = quokka::networks::ThermophotochemistryISMHandwritten;
	static constexpr bool photochemistry = true;
};

using Network = Microphysics_Traits<ISMCoolingOneZone>::Network;
using amrex::literals::operator""_rt;

constexpr double c_hat = C::c_light;
constexpr double Erad_floor_ = 1.0e-60; // erg cm^-3

template <> struct quokka::EOS_Traits<ISMCoolingOneZone> {
	static constexpr double mean_molecular_weight = 1.0;
	static constexpr double boltzmann_constant = C::k_B;
	static constexpr double gamma = 5. / 3.;
};

template <> struct Physics_Traits<ISMCoolingOneZone> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = false;
	static constexpr bool is_radiation_enabled = true;
	static constexpr int numMassScalars = Network::NumSpec;
	static constexpr int numPassiveScalars = numMassScalars + 0;
	static constexpr int nGroups = Network::NumThermalBands + Network::NumChemBands;
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
};

template <> struct RadSystem_Traits<ISMCoolingOneZone> {
	static constexpr double c_hat_over_c = c_hat / C::c_light;
	static constexpr double Erad_floor = Erad_floor_;
	static constexpr int beta_order = 0;
};

// The network absorbs chemical-band photons by dust (network.dust_kappa); there is no coupling model, so the absorbed energy is dropped.
template <> struct ISM_Traits<ISMCoolingOneZone> {
	static constexpr bool enable_dust_gas_thermal_coupling_model = false;
	static constexpr double gas_dust_coupling_threshold = 1.0e-6;
	static constexpr bool enable_photoelectric_heating = false;
};

constexpr Real fd_step = 1.0e-6;
constexpr Real jac_rtol = 1.0e-4;
// Roundoff floor of the finite difference, relative to the size of the terms in the row: a difference of two values of size f taken over a
// step h = 1e-6 x has an error of about 1e-10 f / x, and the floor leaves a margin of ten.
constexpr Real fd_noise_floor = 1.0e-9;
constexpr Real sum_rtol = 1.0e-12;
constexpr Real G0_test = 1.0;
constexpr Real n_gamma_test = 1.0e-3;
constexpr Real n_gamma_flux_test = 5.0e-4;
constexpr Real dust_kappa_test = 1.0e-2;
constexpr int max_reports = 10;

namespace
{

/// The burn state of the network: per chemical band the photon number and the flux attenuation factor, and G0.
constexpr int vars_per_group = Network::integrate_rad_flux ? 2 : 1;
static_assert(vars_per_group == 2, "the Jacobian test perturbs the flux attenuation factor rn[1]");
using IsmBurnState = quokka::microphysics::ISMPhotochemBurnState<Network::NumSpec, Network::NumChemBands, vars_per_group, Network::NumThermalBands>;
/// the number of integrated variables: species, energy, photon number, flux attenuation factor
constexpr int neqs = quokka::microphysics::BurnIndexMap<IsmBurnState>::neqs;
using JacMatrix = amrex::Array2D<Real, 0, neqs - 1, 0, neqs - 1>;
using RhsVector = amrex::GpuArray<Real, neqs>;

struct GasState {
	const char *name;
	Real nH;
	Real T;
	Real xHp;
	int branch; ///< the active branch of n_e^max: 0 network, 1 CIE, 2 C+ floor, 3 CR floor
};

constexpr std::array<GasState, 6> gas_states = {{
    {.name = "CNM", .nH = 30.0, .T = 60.0, .xHp = 1.0e-4, .branch = 2},
    {.name = "WNM", .nH = 0.5, .T = 8000.0, .xHp = 0.02, .branch = 0},
    {.name = "HII", .nH = 10.0, .T = 9000.0, .xHp = 0.999, .branch = 0},
    {.name = "partial", .nH = 1.0, .T = 1.2e4, .xHp = 0.5, .branch = 0},
    {.name = "CIE", .nH = 1.0, .T = 2.0e4, .xHp = 1.0e-3, .branch = 1},
    {.name = "CR", .nH = 1.0, .T = 120.0, .xHp = 1.0e-5, .branch = 3}, // not T = 100 K: the recombination cooling fit switches on there,
}};

/// The network parameters of the run, with the dust opacity of the test.
auto TestParams() -> Network::Params
{
	Network::Params p = Network::Parameters();
	p.dust_kappa = dust_kappa_test;
	return p;
}

auto MakeState(const GasState &g, bool photons = true) -> IsmBurnState
{
	IsmBurnState state{};
	state.xn[Network::e] = g.xHp * g.nH;
	state.xn[Network::H_p] = g.xHp * g.nH;
	state.xn[Network::H] = (1.0 - g.xHp) * g.nH;
	state.T = g.T;
	state.rho = g.nH * C::m_u;
	state.c_hat = C::c_light;
	state.G0 = G0_test;
	state.rn[0] = photons ? n_gamma_test : 0.0;
	state.rn[1] = photons ? n_gamma_flux_test : 0.0;
	// e and de/dT of the photochemistry EOS, so that the T column of the Jacobian has the 1/dedT of a burn
	state.e = quokka::EOS<ISMCoolingOneZone>::EnergyFromTemperature(state.T, state.xn);
	state.dedT = quokka::EOS<ISMCoolingOneZone>::dEnergy_dT(state.xn);
	return state;
}

/// Perturb variable `col` (a column of the Jacobian) of the state by `delta`. Energy is perturbed through T, with dT = delta / dedT.
void Perturb(IsmBurnState &state, int col, Real delta)
{
	if (col < Network::NumSpec) {
		state.xn[col] += delta;
	} else if (col == Network::ienuc) {
		state.T += delta / state.dedT;
	} else if (col == Network::i_ngamma) {
		state.rn[0] += delta;
	} else {
		state.rn[1] += delta;
	}
}

auto Variable(const IsmBurnState &state, int col) -> Real
{
	if (col < Network::NumSpec) {
		return state.xn[col];
	}
	if (col == Network::ienuc) {
		return state.T * state.dedT;
	}
	return (col == Network::i_ngamma) ? state.rn[0] : state.rn[1];
}

auto CheckJacobian(const GasState &g, bool photons) -> int
{
	const IsmBurnState state = MakeState(g, photons);
	const Network::Params p = TestParams();
	JacMatrix jac{}; // the network writes only the nonzero entries
	Network::jac(state, p, jac);

	int failures = 0;
	for (int col = 0; col < neqs; ++col) {
		IsmBurnState sp = state;
		IsmBurnState sm = state;
		const Real h = fd_step * std::abs(Variable(state, col));
		if (h == 0.0) {
			continue; // the photon variables of the pass without photons: no relative step is defined
		}
		Perturb(sp, col, h);
		Perturb(sm, col, -h);
		RhsVector yp{};
		RhsVector ym{};
		Network::rhs(sp, p, yp);
		Network::rhs(sm, p, ym);
		// the actual step in the variable, which differs from h by roundoff
		const Real dvar = (col == Network::ienuc) ? (sp.T - sm.T) * state.dedT : Variable(sp, col) - Variable(sm, col);
		for (int row = 0; row < neqs; ++row) {
			const Real fd = (yp[row] - ym[row]) / dvar;
			// the size of the terms in this row: sum over the variables of |d ydot / d x| x
			Real row_scale = 0.0;
			for (int c = 0; c < neqs; ++c) {
				row_scale += std::abs(jac(row, c) * Variable(state, c));
			}
			const Real err = std::abs(fd - jac(row, col));
			if (!(err <= jac_rtol * std::abs(jac(row, col)) + fd_noise_floor * row_scale / std::abs(Variable(state, col)))) {
				if (failures < max_reports) {
					std::cout << "  " << g.name << (photons ? "" : " (no photons)") << ": jac(" << row << ", " << col
						  << ") = " << jac(row, col) << ", finite difference " << fd << '\n';
				}
				++failures;
			}
		}
	}
	return failures;
}

auto ElectronDensityOf(const IsmBurnState &state) -> ISM::ElectronDensity
{
	const Network::Params &p = Network::Parameters();
	const Real T = state.T;
	const auto nt = ISM::LookupGrackleNT(state.xn[Network::H] + state.xn[Network::H_p], T, *ISM::GetGrackleNTTable());
	return ISM::ElectronDensityMax(state.xn[Network::H], state.xn[Network::H_p], nt.xe, nt.dxe_dT, nt.dxe_dnH, p.ism_metallicity, p.cr_ionization_rate_HI,
				       Network::get_recombination_coefficient(T, p), Network::dRecombination_coefficient_dT(T, p));
}

auto CheckBranch(const GasState &g) -> int
{
	const int branch = ElectronDensityOf(MakeState(g)).branch;
	if (branch != g.branch) {
		std::cout << "  " << g.name << ": n_e^max branch " << branch << ", expected " << g.branch << '\n';
		return 1;
	}
	return 0;
}

/// get_ism_energy_terms against a centred finite difference of its value in T, n_HI and n_H+.
auto CheckIsmTerms(const GasState &g) -> int
{
	const IsmBurnState state = MakeState(g);
	const Network::Params p = TestParams();
	const auto an = Network::get_ism_energy_terms(state, p);
	const Real T = state.T;
	const Real nHI = state.xn[Network::H];
	const Real nHp = state.xn[Network::H_p];
	// the size of the terms: roundoff floor of the finite differences
	const Real scale = std::abs(an.dT * T) + std::abs(an.dnHI * nHI) + std::abs(an.dnHp * nHp);
	const std::array<Real, 3> x_all = {T, nHI, nHp};
	const std::array<Real, 3> analytic_all = {an.dT, an.dnHI, an.dnHp};
	int failures = 0;
	for (int v = 0; v < 3; ++v) {
		IsmBurnState sp = state;
		IsmBurnState sm = state;
		const Real x0 = x_all.at(v);
		const Real h = fd_step * x0;
		const int species = (v == 1) ? Network::H : Network::H_p;
		Real &xp = (v == 0) ? sp.T : sp.xn[species];
		Real &xm = (v == 0) ? sm.T : sm.xn[species];
		xp += h;
		xm -= h;
		const Real fd = (Network::get_ism_energy_terms(sp, p).val - Network::get_ism_energy_terms(sm, p).val) / (xp - xm);
		const Real analytic = analytic_all.at(v);
		if (!(std::abs(fd - analytic) <= jac_rtol * std::abs(analytic) + fd_noise_floor * scale / x0)) {
			std::cout << "  " << g.name << ": get_ism_energy_terms partial " << v << " (T, nHI, nHp): analytic " << analytic
				  << ", finite difference " << fd << '\n';
			++failures;
		}
	}
	return failures;
}

/// The energy rate [erg cm^-3 s^-1] from the rate functions, written out independently of Network::rhs.
auto DirectEnergySum(const GasState &g) -> Real
{
	const IsmBurnState state = MakeState(g);
	const Network::Params p = TestParams();
	const Real T = state.T;
	const Real n_e = state.xn[Network::e];
	const Real n_HI = state.xn[Network::H];
	const Real n_Hp = state.xn[Network::H_p];

	// the new terms, on n_e^max
	const auto *table = ISM::GetGrackleNTTable();
	const auto nt = ISM::LookupGrackleNT(n_HI + n_Hp, T, *table);
	const auto ne_max = ISM::ElectronDensityMax(n_HI, n_Hp, nt.xe, nt.dxe_dT, nt.dxe_dnH, p.ism_metallicity, p.cr_ionization_rate_HI,
						    Network::get_recombination_coefficient(T, p), Network::dRecombination_coefficient_dT(T, p));
	const Real Zp = p.ism_metallicity;
	Real sum = 0.0;
	sum -= ISM::LyaCooling(n_HI, ne_max.ne, T).val;
	sum -= ISM::NebularCooling(n_Hp, ne_max.ne, T, Zp).val;
	sum -= ISM::CIICooling(n_HI, n_Hp, ne_max.ne, T, Zp).val;
	sum -= ISM::OICooling(n_HI, ne_max.ne, T, Zp).val;
	sum -= ISM::GrainRecombinationCooling(n_HI, n_Hp, ne_max.ne, T, G0_test, Zp).val;
	sum += ISM::PEHeating(n_HI, n_Hp, ne_max.ne, T, G0_test, Zp).val;
	sum += ISM::CRHeating(n_HI, p.cr_ionization_rate_HI, 0.0).val;

	// the kept H terms, on the network n_e
	const Real photoionization = state.c_hat * Network::get_photoionization_coefficient(T) * n_HI * state.rn[0];
	const Real collisional = n_e * n_HI * Network::get_collisional_ionization_coefficient(T);
	sum += Network::get_ionization_heating_coefficient() * photoionization;
	sum -= Network::get_recombination_cooling_coefficient(T) * n_e * n_Hp;
	sum -= Network::RydbergEnergy * collisional;
	sum -= 1.3 * 1.427e-27 * std::sqrt(T) * n_e * n_Hp;
	return sum;
}

auto CheckEnergySum(const GasState &g) -> int
{
	const IsmBurnState state = MakeState(g);
	RhsVector ydot{};
	Network::rhs(state, TestParams(), ydot);
	const Real got = ydot[Network::ienuc] * state.rho;
	const Real expected = DirectEnergySum(g);
	if (!(std::abs(got - expected) <= sum_rtol * std::abs(expected))) {
		std::cout << "  " << g.name << ": energy rate " << got << ", sum of the rate functions " << expected << '\n';
		return 1;
	}
	return 0;
}

/// The right-hand side of the jaff-generated network (ThermophotochemistryISM) must equal that of the hand-written one to round-off. Prints the
/// largest relative difference of each state. TODO: temporary, until the generated network replaces the hand-written one.
constexpr Real generated_rtol = 1.0e-12;
auto CheckGeneratedRhs(const GasState &g, bool photons) -> int
{
	using Generated = quokka::networks::ThermophotochemistryISM;
	const IsmBurnState state = MakeState(g, photons);
	RhsVector expected{};
	Network::rhs(state, TestParams(), expected);
	Generated::Params gp = Generated::Parameters();
	gp.dust_kappa = dust_kappa_test;
	RhsVector got{};
	Generated::rhs(state, gp, got);
	int failures = 0;
	Real worst = 0.0;
	for (int i = 0; i < neqs; ++i) {
		const Real diff = std::abs(got[i] - expected[i]);
		const Real scale = amrex::max(std::abs(got[i]), std::abs(expected[i]));
		if (scale > 0.0) {
			worst = amrex::max(worst, diff / scale);
		}
		if (!(diff <= generated_rtol * scale)) {
			std::cout << "  " << g.name << (photons ? "" : " (no photons)") << ": rhs[" << i << "] generated " << got[i] << ", hand-written "
				  << expected[i] << '\n';
			++failures;
		}
	}
	std::cout << "  " << g.name << (photons ? "" : " (no photons)") << ": largest relative difference of the generated rhs " << worst << '\n';
	return failures;
}

} // namespace

/// The gas of every cell along x, in cell order: number densities and temperature from the pure-H photochemistry EOS, as the burn sees them.
struct CellGas {
	std::vector<amrex::Real> n_HI;
	std::vector<amrex::Real> n_Hp;
	std::vector<amrex::Real> T;
};

template <> struct SimulationData<ISMCoolingOneZone> {
	amrex::Real temperature{};
	amrex::Real n_H{};
	amrex::Real x_Hp{};
	bool equilibrium{};			///< mode "equilibrium": the cells span n_H_min <= n_H <= n_H_max, log-spaced, instead of being uniform
	amrex::Real n_H_min{};			///< n_H of the first cell [cm^-3] (mode "equilibrium")
	amrex::Real n_H_max{};			///< n_H of the last cell [cm^-3] (mode "equilibrium")
	bool record_history{};			///< record the gas after every step (modes "equilibrium" and "cross_threshold")
	std::vector<amrex::Real> time_history_; ///< the time of each recorded step [s]
	std::vector<CellGas> gas_history_;	///< the gas of every cell at each recorded step
	int low_density_cell{-1};		///< mode "hot_cell": the cell whose density is scaled by low_density_factor
	amrex::Real low_density_factor{1.0};
	amrex::Real chem_band_energy{}; ///< initial energy density of the chemical band [erg cm^-3]
};

template <> void QuokkaSimulation<ISMCoolingOneZone>::preCalculateInitialConditions()
{
	amrex::ParmParse const pp("ism_test");
	userData_.temperature = 8000.0_rt;
	userData_.n_H = 1.0_rt;
	userData_.x_Hp = 0.01_rt;
	pp.query("temperature", userData_.temperature);
	pp.query("n_H", userData_.n_H);
	pp.query("x_Hp", userData_.x_Hp);
	std::string mode;
	pp.get("mode", mode);
	userData_.equilibrium = (mode == "equilibrium");
	userData_.record_history = (mode == "equilibrium") || (mode == "cross_threshold");
	userData_.chem_band_energy = Erad_floor_;
	pp.query("low_density_cell", userData_.low_density_cell);
	pp.query("low_density_factor", userData_.low_density_factor);
	pp.query("chem_band_energy", userData_.chem_band_energy);
	userData_.n_H_min = 1.0e-2_rt;
	userData_.n_H_max = 1.0e2_rt;
	pp.query("n_H_min", userData_.n_H_min);
	pp.query("n_H_max", userData_.n_H_max);
}

// The chemical bands couple to the gas only through photochemistry, so their opacities are zero.
template <> AMREX_GPU_HOST_DEVICE auto RadSystem<ISMCoolingOneZone>::ComputePlanckOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return 0.0_rt;
}

template <> AMREX_GPU_HOST_DEVICE auto RadSystem<ISMCoolingOneZone>::ComputeFluxMeanOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return 0.0_rt;
}

template <> void QuokkaSimulation<ISMCoolingOneZone>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;

	// In mode "equilibrium" cell i has n_H(i) = n_H_min (n_H_max / n_H_min)^(i / (n - 1)). The state below is that of n_H = 1 cm^-3: at fixed T and
	// composition the specific energy does not depend on the density, and the densities scale with n_H(i).
	const bool equilibrium = userData_.equilibrium;
	const amrex::Real n_H_min = userData_.n_H_min;
	const amrex::Real log_n_H_ratio = std::log(userData_.n_H_max / userData_.n_H_min);
	const int n_cells = geom[0].Domain().length(0);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!equilibrium || (AMREX_SPACEDIM == 1 && n_cells > 1),
					 "ISMCoolingOneZone: mode equilibrium needs a 1D build with n_cell > 1");
	const amrex::Real n_H_base = equilibrium ? 1.0_rt : userData_.n_H;
	const int low_density_cell = userData_.low_density_cell;
	const amrex::Real low_density_factor = userData_.low_density_factor;
	const amrex::Real chem_band_energy = userData_.chem_band_energy;

	quokka::microphysics::BurnState<Network::NumSpec> state;
	state.xn[Network::H_p] = userData_.x_Hp * n_H_base;
	state.xn[Network::H] = n_H_base - state.xn[Network::H_p];
	state.xn[Network::e] = state.xn[Network::H_p];
	state.T = userData_.temperature;
	Real rhotot = 0.0_rt;
	for (int n = 0; n < Network::NumSpec; ++n) {
		rhotot += state.xn[n] * Network::SpeciesMass()[n];
	}
	state.rho = rhotot;
	state.e = quokka::EOS<ISMCoolingOneZone>::EnergyFromTemperature(state.T, state.xn);
	const auto Egas0 = state.e * rhotot;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		amrex::Real scale =
		    equilibrium ? n_H_min * std::exp(log_n_H_ratio * static_cast<amrex::Real>(i) / static_cast<amrex::Real>(n_cells - 1)) : 1.0_rt;
		if (i == low_density_cell) {
			scale *= low_density_factor;
		}
		for (int g = 0; g < Physics_Traits<ISMCoolingOneZone>::nGroups; ++g) {
			// every group is a chemical band (NumThermalBands = 0)
			state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::radEnergy_index + Physics_NumVars::numRadVarsPerGroup * g) = chem_band_energy;
			state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x1RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0_rt;
			state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x2RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0_rt;
			state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x3RadFlux_index + Physics_NumVars::numRadVarsPerGroup * g) = 0.0_rt;
		}
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::gasEnergy_index) = scale * Egas0;
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::gasInternalEnergy_index) = scale * Egas0;
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x1GasMomentum_index) = 0.0_rt;
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x2GasMomentum_index) = 0.0_rt;
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::x3GasMomentum_index) = 0.0_rt;
		// the density is the sum of the mass scalars, in the order HydroSystem::EnforceLimits sums them, so that its renormalization of the
		// scalars to the density leaves them bit-unchanged (mode "hot_cell" checks that a skipped cell is bit-unchanged)
		amrex::Real rho = 0.0_rt;
		for (int nn = 0; nn < Network::NumSpec; ++nn) {
			const amrex::Real rho_species = scale * state.xn[nn] * Network::SpeciesMass()[nn];
			state_cc(i, j, k, HydroSystem<ISMCoolingOneZone>::scalar0_index + nn) = rho_species;
			rho += rho_species;
		}
		state_cc(i, j, k, RadSystem<ISMCoolingOneZone>::gasDensity_index) = rho;
	});
}

namespace
{
auto ReadCellGas(amrex::MultiFab &mf, amrex::Geometry &geom) -> CellGas
{
	using Hydro = HydroSystem<ISMCoolingOneZone>;
	using Rad = RadSystem<ISMCoolingOneZone>;
	auto [position, values] = fextract(mf, geom, 0, 0.0);
	const size_t n = position.size();
	CellGas gas;
	for (size_t i = 0; i < n; ++i) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(i == 0 || position[i] > position[i - 1], "ISMCoolingOneZone: cells are not ordered along x");
		const amrex::Real rho = values.at(Rad::gasDensity_index)[i];
		const amrex::Real Eint = values.at(Rad::gasInternalEnergy_index)[i];
		amrex::GpuArray<amrex::Real, Network::NumSpec> scalars{};
		for (int nn = 0; nn < Network::NumSpec; ++nn) {
			scalars[nn] = values.at(Hydro::scalar0_index + nn)[i];
		}
		gas.n_HI.push_back(scalars[Network::H] / Network::SpeciesMass()[Network::H]);
		gas.n_Hp.push_back(scalars[Network::H_p] / Network::SpeciesMass()[Network::H_p]);
		const quokka::optional<amrex::GpuArray<amrex::Real, Network::NumSpec>> massScalars = scalars;
		gas.T.push_back(quokka::EOS<ISMCoolingOneZone>::ComputeTgasFromEint(rho, Eint, massScalars));
	}
	return gas;
}
} // namespace

/// Modes "equilibrium" and "cross_threshold": record the gas of every cell after each step.
template <> void QuokkaSimulation<ISMCoolingOneZone>::computeAfterTimestep()
{
	if (!userData_.record_history) {
		return;
	}
	userData_.time_history_.push_back(tNew_[0]);
	userData_.gas_history_.push_back(ReadCellGas(state_new_cc_[0], geom[0]));
}

namespace
{

/// Mode "startup": construct the simulation, so that its startup checks run, set the initial conditions and take the steps of max_timesteps.
auto RunStartupMode() -> int
{
	QuokkaSimulation<ISMCoolingOneZone> sim;
	if (ISM::GetGrackleNTTable() == nullptr) {
		std::cout << "ISMCoolingOneZone: the simulation did not register the Grackle table\n";
		return 1;
	}
	sim.setInitialConditions();
	sim.plotfileInterval_ = -1;
	sim.evolve();
	std::cout << "ISMCoolingOneZone startup: PASSED\n";
	return 0;
}

/// Mode "jacobian": builds burn states directly, so there is no simulation to register the Grackle table and the mode registers it itself.
auto RunJacobianMode() -> int
{
	amrex::ParmParse const pp_cooling("ism_cooling");
	std::string table_path;
	pp_cooling.get("grackle_nT_table", table_path);

	// G0_external is G0 in Habing units: the one the states carry in G0 must be the one the input asks for
	amrex::ParmParse const pp_top;
	Real G0_input = 0.0;
	pp_top.getWithParser("G0_external", G0_input);
	if (MakeState(gas_states[0]).G0 != G0_input) {
		std::cout << "ISMCoolingOneZone: G0 = " << MakeState(gas_states[0]).G0 << " but G0_external = " << G0_input << '\n';
		return 1;
	}

	const auto data = ISM::ReadGrackleNTTable(table_path);
	const auto attrs = ISM::ReadGrackleNTAttributes(table_path);
	ISM::RegisterGrackleNTTable({.table = data->const_tables_host(), .zmet = attrs.zmet, .H_mass_fraction = attrs.H_mass_fraction},
				    {.table = data->const_tables(), .zmet = attrs.zmet, .H_mass_fraction = attrs.H_mass_fraction});

	int failures = 0;
	for (const GasState &g : gas_states) {
		const int branch_failures = CheckBranch(g);
		const int jac_failures = CheckJacobian(g, true) + CheckJacobian(g, false);
		const int ism_failures = CheckIsmTerms(g);
		const int sum_failures = CheckEnergySum(g) + CheckGeneratedRhs(g, true) + CheckGeneratedRhs(g, false);
		std::cout << "ISMCoolingOneZone " << g.name << ": " << branch_failures << " branch, " << jac_failures << " Jacobian entries, " << ism_failures
			  << " ISM-term partials and " << sum_failures << " energy sums failed\n";
		failures += branch_failures + jac_failures + ism_failures + sum_failures;
	}
	std::cout << (failures == 0 ? "ISMCoolingOneZone: PASSED\n" : "ISMCoolingOneZone: FAILED\n");
	return (failures == 0) ? 0 : 1;
}

/// A reference table of extern/cooling/ism_cooling_reference.py: a header line, then rows of 8 numbers. For ism_equilibrium_reference.csv, one row per
/// cell of (n_H, T, x_H+, n_e^max, branch) of the ODE solution at stop_time, then (T, x_H+, number of roots) of the steady state, which is only printed.
/// For ism_hot_cell_reference.csv, one row (n_H, T0, x_H+0, G0, dt, E_int0, E_int_end, T_end).
auto ReadReference(std::string const &path) -> std::vector<std::array<Real, 8>>
{
	std::ifstream file(path);
	if (!file.is_open()) {
		amrex::Abort("ISMCoolingOneZone: could not open " + path + "; run the test from the <quokka-root>/tests/ folder.");
	}
	std::vector<std::array<Real, 8>> rows;
	std::string line;
	std::getline(file, line); // header
	while (std::getline(file, line)) {
		std::stringstream ss(line);
		std::string value;
		std::array<Real, 8> row{};
		for (Real &v : row) {
			std::getline(ss, value, ',');
			v = std::stod(value);
		}
		rows.push_back(row);
	}
	return rows;
}

/// Mode "equilibrium": a row of cells at fixed n_H (log-spaced from n_H_min to n_H_max), with G0 = 1, Z' = 1 and no photons, evolved from T = 1e3 K to
/// stop_time with hydro off. Their temperatures must match the Python integration of the network ODE from the same initial state to temperature_rtol,
/// must no longer change (the last tenth of the run changes none of them by more than drift_rtol), and the curve must show the two phases.
auto RunEquilibriumMode() -> int
{
	constexpr Real temperature_rtol = 1.0e-3;
	constexpr Real drift_rtol = 1.0e-4;
	QuokkaSimulation<ISMCoolingOneZone> sim;
	if (ISM::GetGrackleNTTable() == nullptr) {
		std::cout << "ISMCoolingOneZone: the simulation did not register the Grackle table\n";
		return 1;
	}
	amrex::ParmParse const pp("ism_test");
	std::string reference_path;
	pp.get("reference_file", reference_path);
	const auto reference = ReadReference(reference_path);

	sim.setInitialConditions();
	const CellGas initial = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);
	const size_t n = initial.T.size();
	if (reference.size() != n) {
		std::cout << "ISMCoolingOneZone: " << n << " cells but " << reference.size() << " reference rows\n";
		return 1;
	}
	int failures = 0;
	for (size_t i = 0; i < n; ++i) {
		const Real n_H = initial.n_HI[i] + initial.n_Hp[i];
		if (!(std::abs(n_H - reference[i][0]) <= 1.0e-9 * reference[i][0]) ||
		    !(std::abs(initial.T[i] - sim.userData_.temperature) <= 1.0e-9 * sim.userData_.temperature)) {
			std::cout << "  cell " << i << ": initial n_H = " << n_H << " (reference " << reference[i][0] << "), T = " << initial.T[i] << '\n';
			++failures;
		}
	}

	sim.plotfileInterval_ = -1;
	sim.evolve();
	const CellGas final_gas = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);

	// how much each cell still changes over the last tenth of the run
	const auto &times = sim.userData_.time_history_;
	const Real t_end = times.back();
	size_t i_late = 0;
	while (times[i_late] < 0.9 * t_end) {
		++i_late;
	}

	std::cout << "ISMCoolingOneZone equilibrium: t = " << t_end << " s\n"
		  << "  n_H [cm^-3]   T_C++ [K]   T_Python [K]   rel. error   drift(last 10%)   branch C++/Python   x_H+ C++/Python   T_steady [K]\n";
	bool has_cold_phase = false;
	bool has_warm_phase = false;
	for (size_t i = 0; i < n; ++i) {
		const Real n_H = final_gas.n_HI[i] + final_gas.n_Hp[i];
		const Real T = final_gas.T[i];
		const Real T_ref = reference[i][1];
		const Real err = std::abs(T - T_ref) / T_ref;
		const Real drift = std::abs(T - sim.userData_.gas_history_[i_late].T[i]) / T;
		IsmBurnState state{};
		state.xn[Network::H] = final_gas.n_HI[i];
		state.xn[Network::H_p] = final_gas.n_Hp[i];
		state.T = T;
		const int branch = ElectronDensityOf(state).branch;
		std::cout << "  " << std::setw(11) << std::setprecision(5) << n_H << "  " << std::setw(10) << T << "  " << std::setw(12) << T_ref << "  "
			  << std::setw(10) << std::setprecision(3) << err << "  " << std::setw(14) << drift << "  " << std::setw(9) << branch << "/"
			  << static_cast<int>(reference[i][4]) << "  " << std::setw(12) << final_gas.n_Hp[i] / n_H << "/" << reference[i][2] << "  "
			  << std::setprecision(5) << reference[i][5] << '\n';
		if (!(err <= temperature_rtol)) {
			++failures;
		}
		if (!(drift <= drift_rtol)) {
			std::cout << "    n_H = " << n_H << ": T still changes by " << drift << " over the last tenth of the run\n";
			++failures;
		}
		has_cold_phase = has_cold_phase || (n_H >= 10.0 && n_H <= 100.0 && T >= 30.0 && T <= 100.0);
		has_warm_phase = has_warm_phase || (n_H <= 1.0 && T >= 5000.0 && T <= 9000.0);
	}
	if (!has_cold_phase) {
		std::cout << "  no cell with 10 <= n_H <= 100 cm^-3 has 30 <= T <= 100 K (no CNM)\n";
		++failures;
	}
	if (!has_warm_phase) {
		std::cout << "  no cell with n_H <= 1 cm^-3 has 5000 <= T <= 9000 K (no WNM)\n";
		++failures;
	}
	std::cout << (failures == 0 ? "ISMCoolingOneZone equilibrium: PASSED\n" : "ISMCoolingOneZone equilibrium: FAILED\n");
	return (failures == 0) ? 0 : 1;
}

/// Mode "hot_cell": one step of length dt of a row of hot cells, one of them below photochemistry.min_density_allowed. Each hot cell must be fully
/// ionized, with E_int (and E_gas, hydro being off) matching the Python integration of the hot-cell ODE to eint_rtol, and its photons must be attenuated
/// by dust only, N -> exp(-c_hat kappa_d rho dt) N. The low-density cell must come out bit-unchanged in every component.
auto RunHotCellMode() -> int
{
	using Rad = RadSystem<ISMCoolingOneZone>;
	using Hydro = HydroSystem<ISMCoolingOneZone>;
	constexpr Real eint_rtol = 1.0e-3;
	constexpr Real input_rtol = 1.0e-9;
	constexpr Real roundoff_rtol = 1.0e-12;
	QuokkaSimulation<ISMCoolingOneZone> sim;
	amrex::ParmParse const pp("ism_test");
	std::string reference_path;
	pp.get("reference_file", reference_path);
	const auto reference = ReadReference(reference_path);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(reference.size() == 1, "ISMCoolingOneZone: the hot-cell reference must have one row");
	const auto &ref = reference[0];
	const Real ref_nH = ref[0];
	const Real ref_T0 = ref[1];
	const Real ref_x0 = ref[2];
	const Real ref_dt = ref[4];
	const Real ref_Eint_end = ref[6];

	sim.setInitialConditions();
	const int low = sim.userData_.low_density_cell; // read by setInitialConditions
	const CellGas initial = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);
	const auto [position_before, before] = fextract(sim.state_new_cc_[0], sim.geom[0], 0, 0.0);
	sim.plotfileInterval_ = -1;
	sim.evolve();
	const CellGas final_gas = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);
	const auto [position_after, after] = fextract(sim.state_new_cc_[0], sim.geom[0], 0, 0.0);

	int failures = 0;
	if (sim.istep[0] != 1 || !(std::abs(sim.tNew_[0] - ref_dt) <= input_rtol * ref_dt)) {
		std::cout << "  the run took " << sim.istep[0] << " steps to t = " << sim.tNew_[0] << " s; the reference is one step of " << ref_dt << " s\n";
		++failures;
	}
	const size_t n = initial.T.size();
	if (low < 0 || std::cmp_greater_equal(low, n)) {
		std::cout << "  ism_test.low_density_cell = " << low << " is not a cell\n";
		return 1;
	}
	const Real kappa = Network::Parameters().dust_kappa;
	std::cout << "ISMCoolingOneZone hot_cell: one step of " << ref_dt << " s, kappa_d = " << kappa << " cm^2 g^-1\n"
		  << "  cell   E_int C++        E_int Python     rel. error   x_H+ after   N after / (f N before) - 1\n";
	for (size_t i = 0; i < n; ++i) {
		if (std::cmp_equal(i, low)) {
			for (amrex::Long c = 0; c < before.size(); ++c) {
				if (!(before[c][i] == after[c][i])) { // bit-unchanged
					std::cout << "  low-density cell " << i << ": component " << c << " changed from " << before[c][i] << " to "
						  << after[c][i] << '\n';
					++failures;
				}
			}
			continue;
		}
		const Real n_H0 = initial.n_HI[i] + initial.n_Hp[i];
		if (!(std::abs(n_H0 - ref_nH) <= input_rtol * ref_nH) || !(std::abs(initial.T[i] - ref_T0) <= input_rtol * ref_T0) ||
		    !(std::abs(initial.n_Hp[i] / n_H0 - ref_x0) <= input_rtol)) {
			std::cout << "  cell " << i << ": initial n_H = " << n_H0 << ", T = " << initial.T[i] << ", x_H+ = " << initial.n_Hp[i] / n_H0
				  << " do not match the reference\n";
			++failures;
		}
		const Real rho = after[Rad::gasDensity_index][i];
		const Real Eint = after[Rad::gasInternalEnergy_index][i];
		const Real Egas = after[Rad::gasEnergy_index][i];
		const Real err = std::abs(Eint - ref_Eint_end) / ref_Eint_end;
		const Real n_Hp = final_gas.n_Hp[i];
		const Real n_e = after[Hydro::scalar0_index + static_cast<int>(Network::e)][i] / Network::SpeciesMass()[Network::e];
		const Real f = std::exp(-Rad::c_hat_ * kappa * rho * ref_dt);
		const Real N_before = before[Rad::radEnergy_index][i];
		const Real N_after = after[Rad::radEnergy_index][i];
		const Real attenuation_err = N_after / (f * N_before) - 1.0;
		std::cout << "  " << std::setw(4) << i << "   " << std::setprecision(10) << std::setw(15) << Eint << "  " << std::setw(15) << ref_Eint_end
			  << "  " << std::setprecision(3) << std::setw(10) << err << "  " << std::setw(10) << n_Hp / (final_gas.n_HI[i] + n_Hp) << "  "
			  << attenuation_err << '\n';
		if (!(err <= eint_rtol)) {
			++failures;
		}
		if (!(std::abs(Egas - Eint) <= roundoff_rtol * Eint)) {
			std::cout << "    E_gas = " << Egas << " differs from E_int with hydro off\n";
			++failures;
		}
		if (!(final_gas.n_HI[i] == 0.0) || !(std::abs(n_e - n_Hp) <= roundoff_rtol * n_Hp) || !(std::abs(n_Hp - n_H0) <= roundoff_rtol * n_H0)) {
			std::cout << "    not fully ionized: n_HI = " << final_gas.n_HI[i] << ", n_H+ = " << n_Hp << ", n_e = " << n_e << ", n_H0 = " << n_H0
				  << '\n';
			++failures;
		}
		if (!(std::abs(attenuation_err) <= roundoff_rtol)) {
			++failures;
		}
	}
	std::cout << (failures == 0 ? "ISMCoolingOneZone hot_cell: PASSED\n" : "ISMCoolingOneZone hot_cell: FAILED\n");
	return (failures == 0) ? 0 : 1;
}

/// Mode "cross_threshold": two steps of a cell that starts hot. The first step's hot-cell cooling must leave it fully ionized and below the threshold,
/// and on the second step it is cold, so the burn runs and H+ recombines: x_H+ must then be below 1 by more than xHp_drop_min.
auto RunCrossThresholdMode() -> int
{
	constexpr Real xHp_drop_min = 1.0e-6;
	constexpr Real T_th = 2.0e4; // K, SPEC 5.1
	QuokkaSimulation<ISMCoolingOneZone> sim;
	sim.setInitialConditions();
	const CellGas initial = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);
	sim.plotfileInterval_ = -1;
	sim.evolve();
	const auto &history = sim.userData_.gas_history_;
	if (history.size() != 2) {
		std::cout << "ISMCoolingOneZone cross_threshold: " << history.size() << " steps were recorded, expected 2\n";
		return 1;
	}
	int failures = 0;
	std::cout << "ISMCoolingOneZone cross_threshold: T_th = " << T_th << " K\n"
		  << "  cell   T0 [K]   T step 1 [K]   x_H+ step 1   T step 2 [K]   1 - x_H+ step 2\n";
	for (size_t i = 0; i < initial.T.size(); ++i) {
		const Real x1 = history[0].n_Hp[i] / (history[0].n_HI[i] + history[0].n_Hp[i]);
		const Real x2 = history[1].n_Hp[i] / (history[1].n_HI[i] + history[1].n_Hp[i]);
		std::cout << "  " << std::setw(4) << i << "   " << std::setprecision(6) << initial.T[i] << "   " << history[0].T[i] << "   " << x1 << "   "
			  << history[1].T[i] << "   " << 1.0 - x2 << '\n';
		if (!(initial.T[i] >= T_th)) {
			std::cout << "    the cell does not start hot\n";
			++failures;
		}
		if (!(x1 == 1.0) || !(history[0].T[i] < T_th)) {
			std::cout << "    after step 1 the cell is not fully ionized below T_th\n";
			++failures;
		}
		if (!(1.0 - x2 > xHp_drop_min)) {
			std::cout << "    after step 2 H+ has not recombined: the burn did not run\n";
			++failures;
		}
	}
	std::cout << (failures == 0 ? "ISMCoolingOneZone cross_threshold: PASSED\n" : "ISMCoolingOneZone cross_threshold: FAILED\n");
	return (failures == 0) ? 0 : 1;
}

/// Mode "hot_cell_no_G0": one step of a dense hot cell without heating. The hot-cell step must finish (not abort) with a finite T >= temperature_floor
/// that is below T_th.
auto RunHotCellNoG0Mode() -> int
{
	constexpr Real T_th = 2.0e4; // K, SPEC 5.1
	QuokkaSimulation<ISMCoolingOneZone> sim;
	sim.setInitialConditions();
	sim.plotfileInterval_ = -1;
	sim.evolve();
	const CellGas final_gas = ReadCellGas(sim.state_new_cc_[0], sim.geom[0]);
	const Real T_floor = sim.tempFloor_;
	int failures = 0;
	std::cout << "ISMCoolingOneZone hot_cell_no_G0: temperature_floor = " << T_floor << " K\n  cell   T after [K]\n";
	for (size_t i = 0; i < final_gas.T.size(); ++i) {
		const Real T = final_gas.T[i];
		std::cout << "  " << std::setw(4) << i << "   " << std::setprecision(10) << T << '\n';
		if (!std::isfinite(T) || !(T >= T_floor) || !(T < T_th)) {
			std::cout << "    T is not finite, below temperature_floor, or not cooled below T_th\n";
			++failures;
		}
	}
	std::cout << (failures == 0 ? "ISMCoolingOneZone hot_cell_no_G0: PASSED\n" : "ISMCoolingOneZone hot_cell_no_G0: FAILED\n");
	return (failures == 0) ? 0 : 1;
}

} // namespace

auto problem_main() -> int
{
	// ReadCellGas uses fextract, which gathers all cells on the IO rank only, so the other ranks would see a partial set.
	if (amrex::ParallelDescriptor::NProcs() > 1) {
		amrex::Abort("ISMCoolingOneZone must run on a single MPI rank");
	}
	amrex::ParmParse const pp("ism_test");
	std::string mode;
	pp.get("mode", mode);
	if (mode == "jacobian") {
		return RunJacobianMode();
	}
	if (mode == "startup") {
		return RunStartupMode();
	}
	if (mode == "equilibrium") {
		return RunEquilibriumMode();
	}
	if (mode == "hot_cell") {
		return RunHotCellMode();
	}
	if (mode == "cross_threshold") {
		return RunCrossThresholdMode();
	}
	if (mode == "hot_cell_no_G0") {
		return RunHotCellNoG0Mode();
	}
	std::cout << "ISMCoolingOneZone: unknown ism_test.mode '" << mode << "'\n";
	return 1;
}
