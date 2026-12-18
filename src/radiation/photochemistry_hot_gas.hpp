// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PHOTOCHEMISTRY_HOT_GAS_HPP_ // NOLINT
#define PHOTOCHEMISTRY_HOT_GAS_HPP_

/// \file photochemistry_hot_gas.hpp
/// \brief The hot-gas regime of the ISM photochemistry cooling (SPEC §5.1), for a problem with an ISM cooling network (ism_cooling_enabled_v).
///
/// Once per hydro step and level, before the radiation substeps, BuildHotMask labels each cell hot if its photochemistry-EOS temperature is at or
/// above hot_gas_threshold_temperature, and ComputeHotGasCooling sets each hot cell fully ionized and integrates its internal energy over the hydro
/// step with the rate of the resampled (rho, e_int) cooling table (as cooling.enabled does), photoelectric heating and cosmic-ray heating.
/// computePhotoChemistry then skips the burn in hot cells and attenuates their chemical bands by dust only.

#include <array>
#include <cmath>
#include <cstdio>
#include <format>
#include <limits>

#include "AMReX.H"
#include "AMReX_Array4.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_MFIter.H"
#include "AMReX_MultiFab.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_iMultiFab.H"

#include "cooling/ResampledCooling.hpp"
#include "hydro/EOS.hpp"
#include "math/ODEIntegrate.hpp"
#include "microphysics/microphysics_traits.hpp"
#include "physics_info.hpp"
#include "radiation/radiation_system.hpp"

namespace quokka::photochemistry
{

/// Cells at or above this temperature [K] are hot (SPEC §5.1).
constexpr amrex::Real hot_gas_threshold_temperature = 2.0e4;

namespace detail
{
/// The problem's network, which must be an ISM cooling network of the species H, H+ and e-.
template <typename problem_t> using ISMNetwork = typename Microphysics_Traits<problem_t>::Network;

template <typename problem_t> consteval auto CheckISMNetwork() -> bool
{
	static_assert(ism_cooling_enabled_v<problem_t>, "the hot-gas step needs photochemistry with an ISM cooling network (Network::ism_cooling)");
	static_assert(ISMNetwork<problem_t>::NumSpec == 3, "the hot-gas step assumes the pure-H network of species H, H+ and e-");
	return true;
}

/// The species number densities [cm^-3] of a cell.
template <typename problem_t> using NumberDensities = amrex::GpuArray<amrex::Real, ISMNetwork<problem_t>::NumSpec>;

/// The gas internal energy density [erg cm^-3] of the cell, as computePhotoChemistry takes it: total minus kinetic minus magnetic energy.
/// Device-only, like ComputeCellCenteredMagneticEnergy.
template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto CellInternalEnergy(amrex::Array4<const amrex::Real> const &state, int i, int j, int k,
							    std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &cons_fc) -> amrex::Real
{
	const amrex::Real rho = state(i, j, k, RadSystem<problem_t>::gasDensity_index);
	const amrex::Real xmom = state(i, j, k, RadSystem<problem_t>::x1GasMomentum_index);
	const amrex::Real ymom = state(i, j, k, RadSystem<problem_t>::x2GasMomentum_index);
	const amrex::Real zmom = state(i, j, k, RadSystem<problem_t>::x3GasMomentum_index);
	const amrex::Real Ener = state(i, j, k, RadSystem<problem_t>::gasEnergy_index);
	const amrex::Real Emag = ComputeCellCenteredMagneticEnergy<problem_t>(i, j, k, cons_fc);
	return ::quokka::EOS<problem_t>::ComputeEintFromEgas(rho, xmom, ymom, zmom, Ener, Emag);
}

/// The temperature [K] of the problem's EOS (EOSMultigamma, as in the burn) for density rho, internal energy density Eint and species number
/// densities xn [cm^-3].
template <typename problem_t>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto PhotochemistryTemperature(amrex::Real rho, amrex::Real Eint, NumberDensities<problem_t> const &xn) -> amrex::Real
{
	return ::quokka::EOS<problem_t>::TemperatureFromEnergy(Eint / rho, xn);
}

/// The cell's species number densities [cm^-3], from its mass scalars.
template <typename problem_t>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto CellNumberDensities(amrex::Array4<const amrex::Real> const &state, int i, int j, int k)
    -> NumberDensities<problem_t>
{
	constexpr auto mass = ISMNetwork<problem_t>::SpeciesMass();
	NumberDensities<problem_t> xn{};
	for (int nn = 0; nn < ISMNetwork<problem_t>::NumSpec; ++nn) {
		xn[nn] = state(i, j, k, RadSystem<problem_t>::scalar0_index + nn) / mass[nn];
	}
	return xn;
}

/// The gas of a hot cell as Network::heating_cooling_rate reads it: species, temperature, FUV field and density.
template <typename problem_t> struct HotGasHeatingState {
	NumberDensities<problem_t> xn; ///< species number densities [cm^-3]
	amrex::Real T;		       ///< temperature [K]
	amrex::Real G0;		       ///< FUV field [Habing units]
	amrex::Real rho;	       ///< gas density [g cm^-3]
};

/// The parameters of the network with every cooling term of heating_cooling_rate switched off, so that it returns the network's heating only.
template <typename problem_t> auto HeatingOnlyParams() -> typename ISMNetwork<problem_t>::Params
{
	auto p = ISMNetwork<problem_t>::Parameters();
	p.lya_cooling_switch = 0.0;
	p.nebular_cooling_switch = 0.0;
	p.fine_structure_cooling_switch = 0.0;
	p.grain_recombination_cooling_switch = 0.0;
	p.recombination_cooling_switch = 0.0;
	p.ion_ff_cooling_switch = 0.0;
	return p;
}

/// The density [g cm^-3] at which a cell of n_H hydrogen nuclei per cm^3 reads the resampled cooling table: the table's gas of hydrogen mass
/// fraction X has n_H = rho X / m_p, so this is n_H m_p / X. The model gas of the network is pure hydrogen (rho = n_H m_H), so the table reads
/// it as the gas of the same n_H with helium added: its specific energy E_int / table_rho and its temperature count the helium particles, as in a
/// run with cooling.enabled and the same table.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto HotGasTableDensity(amrex::Real nH, quokka::ResampledCooling::resampledGpuConstTables const &tables) -> amrex::Real
{
	return nH * C::m_p / tables.cloudy_H_mass_fraction;
}

/// The right-hand side dE/dt = Edot_table(rho_table, E_int / rho_table) + G_PE + G_CR [erg cm^-3 s^-1] of a fully ionized hot cell at fixed density,
/// for rk_adaptive_integrate. Edot_table is the net heating rate of the resampled (rho, e_int) cooling table, read at rho_table =
/// HotGasTableDensity(n_H): the same rate as Edot = -n_H^2 Lambda_net(n_H, T_table), with T_table the table's temperature, which includes helium
/// (it is up to 12% below the temperature of the pure-H photochemistry EOS). The heating is the network's own (heating_cooling_rate with its
/// cooling switched off, at T_table): the photoelectric heating on n_e^max with n_HI = 0 and n_H+ = n_H, and the cosmic-ray heating, proportional
/// to the neutral H, which is zero; H2 and CO, proportional to it too, are absent. Each heating term is off if its network switch
/// (pe_heating_switch, cr_heating_switch) is 0, as in cold cells. The table must not include photoelectric heating (include_pe = 0), which the
/// network adds. At or below T_cool_min, or at the bottom of the table's e_int range, the net rate (table term plus heating) can only heat (net
/// cooling is set to zero), so that cooling cannot drive T below T_cool_min: without a heating source a cell with t_cool << dt would otherwise reach
/// E_int = 0. Clamping the sum, not the table term alone, makes T_cool_min absorbing where the table cooling exceeds the heating: otherwise the rate
/// jumps from heating below T_cool_min to net cooling above it, and the step size collapses at the jump.
template <typename problem_t> struct HotGasCoolingRHS {
	amrex::Real rho{};					  ///< gas density [g cm^-3]
	amrex::Real table_rho{};				  ///< density at which the table is read (HotGasTableDensity) [g cm^-3]
	NumberDensities<problem_t> xn;				  ///< species number densities, fully ionized [cm^-3]
	amrex::Real G0{};					  ///< FUV field [Habing units]
	amrex::Real T_cool_min{};				  ///< no net cooling at or below this temperature [K]: max(temperature_floor, T_CMB)
	typename ISMNetwork<problem_t>::Params heating_params;	  ///< the network's parameters, with its cooling off (HeatingOnlyParams)
	quokka::ResampledCooling::resampledGpuConstTables tables; ///< the resampled cooling table, without photoelectric heating

	/// The internal energy density [erg cm^-3] at temperature T of the photochemistry EOS, the temperature that temperature_floor bounds elsewhere.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto InternalEnergy(amrex::Real T) const -> amrex::Real
	{
		return ::quokka::EOS<problem_t>::EnergyFromTemperature(T, xn) * rho;
	}

	/// The table temperature [K] at internal energy density Eint.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto Temperature(amrex::Real Eint) const -> amrex::Real
	{
		return quokka::ResampledCooling::ComputeTgasFromEgas(table_rho, Eint, tables);
	}

	/// The net heating rate [erg cm^-3 s^-1] at internal energy density Eint.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto NetHeating(amrex::Real Eint) const -> amrex::Real
	{
		const amrex::Real T = Temperature(Eint);
		const amrex::Real Edot_table = quokka::ResampledCooling::resampled_cooling_function(table_rho, Eint, tables);
		const bool no_net_cooling = (T <= T_cool_min) || (Eint <= table_rho * tables.eint_min);
		const HotGasHeatingState<problem_t> gas{.xn = xn, .T = T, .G0 = G0, .rho = rho};
		const amrex::Real heating = ISMNetwork<problem_t>::heating_cooling_rate(gas, heating_params);
		const amrex::Real net = Edot_table + heating;
		return no_net_cooling ? amrex::max(net, 0.0) : net;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(amrex::Real /*t*/, quokka::valarray<amrex::Real, 1> &y,
								 quokka::valarray<amrex::Real, 1> &ydot) const -> int
	{
		if (!(y[0] > 0.0)) {
			return 1; // no temperature: the integrator retries with a smaller step
		}
		ydot[0] = NetHeating(y[0]);
		return 0;
	}
};
} // namespace detail

/// Label each cell hot (1) or cold (0). A cell is hot if rho >= min_density_allowed and its temperature, from the photochemistry EOS with the cell's
/// species, is at least hot_gas_threshold_temperature.
template <typename problem_t>
void BuildHotMask(amrex::MultiFab const &state, std::array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fc, amrex::iMultiFab &hotMask,
		  amrex::Real min_density_allowed)
{
	static_assert(detail::CheckISMNetwork<problem_t>());
	const BL_PROFILE("PhotoChemistry::BuildHotMask()");
	for (amrex::MFIter iter(state); iter.isValid(); ++iter) {
		const amrex::Box &indexRange = iter.validbox();
		auto const &s = state.const_array(iter);
		auto const &mask = hotMask.array(iter);
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
				cons_fc[dir] = fc[dir]->const_array(iter);
			}
		}
		amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			const amrex::Real rho = s(i, j, k, RadSystem<problem_t>::gasDensity_index);
			if (rho < min_density_allowed) {
				mask(i, j, k) = 0;
				return;
			}
			const amrex::Real Eint = detail::CellInternalEnergy<problem_t>(s, i, j, k, cons_fc);
			const amrex::Real T = detail::PhotochemistryTemperature<problem_t>(rho, Eint, detail::CellNumberDensities<problem_t>(s, i, j, k));
			mask(i, j, k) = (T >= hot_gas_threshold_temperature) ? 1 : 0;
		});
	}
}

/// The hot-cell step over one hydro step (SPEC §5.1). In each cell with hotMask = 1:
///  1. move all H to H+ and set n_e = n_H+, keeping the gas internal energy;
///  2. integrate dE_int/dt = Edot_table + G_PE + G_CR over dt_hydro at fixed density with rk_adaptive_integrate (HotGasCoolingRHS), the table
///     rate applying also below the threshold, but with no net cooling at or below max(tempFloor, T_CMB) in table temperature. Each heating term
///     is gated by its network switch. If network.energy_switch is 0, the integration is skipped and E_int is left unchanged;
///  3. clamp E_int to the energy at max(tempFloor, T_CMB) (if > 0) in the photochemistry EOS, the temperature the floor bounds elsewhere. The
///     fully ionized cell has more particles than the table's gas at the same table temperature, so the table clamp of step 2 alone would leave
///     the EOS temperature below T_CMB.
/// The change of E_int is added to the internal and total gas energy. Aborts, printing the cell, if the integration fails (rk_adaptive_integrate
/// reports more than maxStepsODEIntegrate steps): the step runs after hydro, so there is no retry. Prints the number of hot cells and their average and maximum
/// substeps, if there are hot cells.
/// \param G0Rate The FUV field G0 [Habing units] per cell, clamped to >= 0.
/// \param tables The resampled (rho, e_int) cooling table (ism_cooling.hot_gas_table), without photoelectric heating.
template <typename problem_t>
void ComputeHotGasCooling(amrex::MultiFab &state, std::array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fc, amrex::iMultiFab const &hotMask,
			  amrex::Real dt_hydro, quokka::ResampledCooling::ExternalHeatingRate const &G0Rate, amrex::Real tempFloor,
			  quokka::ResampledCooling::resampledGpuConstTables const &tables)
{
	static_assert(detail::CheckISMNetwork<problem_t>());
	using Network = detail::ISMNetwork<problem_t>;
	const BL_PROFILE("PhotoChemistry::ComputeHotGasCooling()");

	constexpr amrex::Real rtol = 1.0e-4;	   // as ResampledCooling::computeCooling
	constexpr amrex::Real reltol_floor = 0.01; // absolute tolerance, relative to the energy at tempFloor
	const auto &params = Network::Parameters();
	const bool energy_on = (params.energy_switch != 0);
	const auto heating_params = detail::HeatingOnlyParams<problem_t>();
	// the CMB floor of the network (cmb_temperature > 0): its cooling stops at T_CMB, so the hot-cell step does not cool below it either
	const amrex::Real T_cool_min = amrex::max(tempFloor, (params.cmb_temperature > 0) ? params.cmb_temperature : 0.0);

	amrex::iMultiFab nsubstepsMF(hotMask.boxArray(), hotMask.DistributionMap(), 1, 0);
	nsubstepsMF.setVal(0);

	for (amrex::MFIter iter(state); iter.isValid(); ++iter) {
		const amrex::Box &indexRange = iter.validbox();
		auto const &s = state.array(iter);
		auto const &mask = hotMask.const_array(iter);
		auto const &nsubsteps = nsubstepsMF.array(iter);
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
				cons_fc[dir] = fc[dir]->const_array(iter);
			}
		}
		amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			if (mask(i, j, k) == 0) {
				return;
			}
			const amrex::Real rho = s(i, j, k, RadSystem<problem_t>::gasDensity_index);

			// 1. fully ionized, conserving the number of H nuclei; E_int is not touched
			constexpr auto mass = Network::SpeciesMass();
			const auto xn_old = detail::CellNumberDensities<problem_t>(s, i, j, k);
			const amrex::Real nH = xn_old[Network::H] + xn_old[Network::H_p];
			detail::NumberDensities<problem_t> xn{};
			xn[Network::H] = 0.0;
			xn[Network::H_p] = nH;
			xn[Network::e] = nH;
			for (int nn = 0; nn < Network::NumSpec; ++nn) {
				s(i, j, k, RadSystem<problem_t>::scalar0_index + nn) = xn[nn] * mass[nn];
			}

			// 2. integrate the internal energy over the hydro step (skipped if network.energy_switch = 0)
			if (!energy_on) {
				return;
			}
			const amrex::Real Eint = detail::CellInternalEnergy<problem_t>(s, i, j, k, cons_fc);
			const amrex::Real G0 = amrex::max(G0Rate(i, j, k), 0.0);
			const detail::HotGasCoolingRHS<problem_t> rhs{.rho = rho,
								      .table_rho = detail::HotGasTableDensity(nH, tables),
								      .xn = xn,
								      .G0 = G0,
								      .T_cool_min = T_cool_min,
								      .heating_params = heating_params,
								      .tables = tables};
			const amrex::Real Eint_floor = (T_cool_min > 0.0) ? rhs.InternalEnergy(T_cool_min) : 0.0;
			quokka::valarray<amrex::Real, 1> y = {Eint};
			quokka::valarray<amrex::Real, 1> const abstol = {reltol_floor * amrex::max(Eint_floor, std::numeric_limits<amrex::Real>::min())};
			int nsteps = 0;
			rk_adaptive_integrate(rhs, 0, y, dt_hydro, rtol, abstol, nsteps);
			nsubsteps(i, j, k) = nsteps;
			if (nsteps > maxStepsODEIntegrate) {
				// NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,hicpp-vararg)
				printf("ComputeHotGasCooling: max substeps exceeded! rho = %.17e, n_H = %.17e, Eint = %.17e, T = %.17e, G0 = %.17e, dt = "
				       "%.17e\n", // NOLINT
				       rho, nH, Eint, rhs.Temperature(Eint), rhs.G0, dt_hydro);
				amrex::Abort("ComputeHotGasCooling: the hot-cell cooling integration failed.");
			}

			// 3. temperature floor, max(tempFloor, T_CMB), in the photochemistry EOS
			const amrex::Real Eint_new = (T_cool_min > 0.0) ? amrex::max(y[0], Eint_floor) : y[0];
			const amrex::Real dEint = Eint_new - Eint;
			s(i, j, k, RadSystem<problem_t>::gasInternalEnergy_index) += dEint;
			s(i, j, k, RadSystem<problem_t>::gasEnergy_index) += dEint;
		});
	}

	const amrex::Long nhot = hotMask.sum(0);
	if (nhot > 0) {
		const amrex::Real navg = static_cast<amrex::Real>(nsubstepsMF.sum(0)) / static_cast<amrex::Real>(nhot);
		amrex::Print() << std::format("\thot-gas cooling: {} hot cells, substeps (per hot cell): avg {}, max {}\n", nhot, navg, nsubstepsMF.max(0));
	}
}

} // namespace quokka::photochemistry

#endif // PHOTOCHEMISTRY_HOT_GAS_HPP_
