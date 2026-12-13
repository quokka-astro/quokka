// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PHOTOCHEMISTRY_HOT_GAS_HPP_ // NOLINT
#define PHOTOCHEMISTRY_HOT_GAS_HPP_

/// \file photochemistry_hot_gas.hpp
/// \brief The hot-gas regime of the ISM photochemistry cooling (SPEC §5.1), for a problem with an ISM cooling network (ism_cooling_enabled_v).
///
/// Once per hydro step and level, before the radiation substeps, BuildHotMask labels each cell hot if its photochemistry-EOS temperature is at or
/// above hot_gas_threshold_temperature, and ComputeHotGasCooling sets each hot cell fully ionized and integrates its internal energy over the hydro
/// step with the Grackle (nH, T) table rate, photoelectric heating and cosmic-ray heating. computePhotoChemistry then skips the burn in hot cells and
/// attenuates their chemical bands by dust only.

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

#include "cooling/GrackleNTTable.hpp"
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

/// The right-hand side dE/dt = -n_H^2 Lambda_net(n_H, T) + G_PE + G_CR [erg cm^-3 s^-1] of a fully ionized hot cell at fixed density, for
/// rk_adaptive_integrate. T comes from the photochemistry EOS at each call. The heating is the network's own (heating_cooling_rate with its cooling
/// switched off): the photoelectric heating on n_e^max with n_HI = 0 and n_H+ = n_H, and the cosmic-ray heating, proportional to the neutral H, which
/// is zero; H2 and CO, proportional to it too, are absent. Each heating term is off if its network switch (pe_heating_switch, cr_heating_switch) is 0,
/// as in cold cells. At or below T_cool_min the table term can only heat (net cooling is set to zero), so that cooling cannot drive T below
/// T_cool_min: without a heating source a cell with t_cool << dt would otherwise reach E_int = 0.
template <typename problem_t> struct HotGasCoolingRHS {
	amrex::Real rho;	       ///< gas density [g cm^-3]
	amrex::Real nH;		       ///< hydrogen number density [cm^-3]
	NumberDensities<problem_t> xn; ///< species number densities, fully ionized [cm^-3]
	amrex::Real G0;		       ///< FUV field [Habing units]
	amrex::Real T_cool_min;	       ///< no net cooling at or below this temperature [K]: max(temperature_floor, table T_min, T_CMB)
	typename ISMNetwork<problem_t>::Params heating_params; ///< the network's parameters, with its cooling off (HeatingOnlyParams)

	/// The internal energy density [erg cm^-3] at temperature T.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto InternalEnergy(amrex::Real T) const -> amrex::Real
	{
		return ::quokka::EOS<problem_t>::EnergyFromTemperature(T, xn) * rho;
	}

	/// The net heating rate [erg cm^-3 s^-1] at temperature T.
	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto NetHeating(amrex::Real T) const -> amrex::Real
	{
		namespace ISM = quokka::ISMCooling;
		const auto nt = ISM::LookupGrackleNT(nH, T, *ISM::GetGrackleNTTable());
		const HotGasHeatingState<problem_t> gas{.xn = xn, .T = T, .G0 = G0, .rho = rho};
		const amrex::Real heating = ISMNetwork<problem_t>::heating_cooling_rate(gas, heating_params);
		const amrex::Real Lambda = (T <= T_cool_min) ? amrex::min(nt.Lambda, 0.0) : nt.Lambda;
		return -nH * nH * Lambda + heating;
	}

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(amrex::Real /*t*/, quokka::valarray<amrex::Real, 1> &y,
								 quokka::valarray<amrex::Real, 1> &ydot) const -> int
	{
		if (!(y[0] > 0.0)) {
			return 1; // no temperature: the integrator retries with a smaller step
		}
		ydot[0] = NetHeating(PhotochemistryTemperature<problem_t>(rho, y[0], xn));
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
///  2. integrate dE_int/dt = -n_H^2 Lambda_net(n_H, T) + G_PE + G_CR over dt_hydro at fixed density with rk_adaptive_integrate, T coming from the
///     photochemistry EOS at each evaluation and the Grackle rate applying also below the threshold, but with no net cooling at or below
///     max(tempFloor, table T_min). Each heating term is gated by its network switch. If network.energy_switch is 0, the integration is skipped
///     and E_int is left unchanged;
///  3. clamp E_int to the energy at tempFloor (if tempFloor > 0).
/// The change of E_int is added to the internal and total gas energy. Aborts, printing the cell, if the integration does not finish in
/// maxStepsODEIntegrate steps: the step runs after hydro, so there is no retry. Prints the number of hot cells and their average and maximum
/// substeps, if there are hot cells.
/// \param G0Rate The FUV field G0 [Habing units] per cell, clamped to >= 0.
template <typename problem_t>
void ComputeHotGasCooling(amrex::MultiFab &state, std::array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fc, amrex::iMultiFab const &hotMask,
			  amrex::Real dt_hydro, quokka::ResampledCooling::ExternalHeatingRate const &G0Rate, amrex::Real tempFloor)
{
	static_assert(detail::CheckISMNetwork<problem_t>());
	using Network = detail::ISMNetwork<problem_t>;
	const BL_PROFILE("PhotoChemistry::ComputeHotGasCooling()");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(quokka::ISMCooling::GetGrackleNTTable() != nullptr,
					 "ComputeHotGasCooling: the Grackle (nH, T) table is not registered (ism_cooling.grackle_nT_table)");

	constexpr amrex::Real rtol = 1.0e-4;	   // as ResampledCooling::computeCooling
	constexpr amrex::Real reltol_floor = 0.01; // absolute tolerance, relative to the energy at tempFloor
	const auto &params = Network::Parameters();
	const bool energy_on = (params.energy_switch != 0);
	const auto heating_params = detail::HeatingOnlyParams<problem_t>();
	const amrex::Real T_table_min = std::exp(quokka::ISMCooling::GetGrackleNTTable()->table.coord_min[1]);
	// the CMB floor of the network (cmb_temperature > 0): its cooling stops at T_CMB, so the hot-cell step does not cool below it either
	const amrex::Real T_cool_min = amrex::max(amrex::max(tempFloor, T_table_min), (params.cmb_temperature > 0) ? params.cmb_temperature : 0.0);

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
								      .nH = nH,
								      .xn = xn,
								      .G0 = G0,
								      .T_cool_min = T_cool_min,
								      .heating_params = heating_params};
			const amrex::Real Eint_floor = (tempFloor > 0.0) ? rhs.InternalEnergy(tempFloor) : 0.0;
			quokka::valarray<amrex::Real, 1> y = {Eint};
			quokka::valarray<amrex::Real, 1> const abstol = {reltol_floor * amrex::max(Eint_floor, std::numeric_limits<amrex::Real>::min())};
			int nsteps = 0;
			rk_adaptive_integrate(rhs, 0, y, dt_hydro, rtol, abstol, nsteps);
			nsubsteps(i, j, k) = nsteps;
			if (nsteps >= maxStepsODEIntegrate) {
				// NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg,hicpp-vararg)
				printf("ComputeHotGasCooling: max substeps exceeded! rho = %.17e, n_H = %.17e, Eint = %.17e, T = %.17e, G0 = %.17e, dt = "
				       "%.17e\n", // NOLINT
				       rho, nH, Eint, detail::PhotochemistryTemperature<problem_t>(rho, Eint, xn), rhs.G0, dt_hydro);
				amrex::Abort("ComputeHotGasCooling: the hot-cell cooling integration failed.");
			}

			// 3. temperature floor
			const amrex::Real Eint_new = (tempFloor > 0.0) ? amrex::max(y[0], Eint_floor) : y[0];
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
