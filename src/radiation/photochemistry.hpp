// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PHOTOCHEMISTRY_HPP_ // NOLINT
#define PHOTOCHEMISTRY_HPP_

#include <array>
#include <iostream>

#include "AMReX.H"
#include "AMReX_BLassert.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_iMultiFab.H"

#include "physics_info.hpp"
#include "radiation/radiation_system.hpp"

#include "cooling/ResampledCooling.hpp"
#include "hydro/EOS.hpp"
#include "microphysics/burn_state.hpp"
#include "microphysics/burner.hpp"
#include "microphysics/integrator_params.hpp"
#include "microphysics/microphysics_traits.hpp"
#include "physics_numVars.hpp"

namespace quokka::photochemistry
{
using amrex::literals::operator""_rt;
// Only relevant when the O(v/c) work term is active (see do_vc_work below). If true, the work-term kinetic
// energy the gas gains from the absorbed-photon momentum kick is debited from the chem-band photon field
// (photon energy density reduced by (c / chat) * dEkin, and each band's flux rescaled by the same factor to
// preserve the M1 closure |F| <= c E), strictly conserving the gas+radiation energy. If false (default), the
// photon field is left unchanged after the burn: the gas still gains the kinetic energy, but it is not removed
// from the radiation, so the ionizing photon number density is conserved at the cost of gas+radiation energy
// conservation. Conserving the ionizing photon budget is the more important property for correct
// ionization-front propagation, so it is the default.
static constexpr bool debit_work_term_from_radiation = false;

/// Run the photochemistry burn in every cell of `mf`.
/// \param G0Rate The FUV field G0 [Habing units] per cell. Only read with an ISM cooling network (ism_cooling_enabled_v), whose burn state
/// carries it, clamped to >= 0.
/// \param hotMask The hot (1) / cold (0) label of each cell (photochemistry_hot_gas.hpp). Only read with an ISM cooling network, and then only if
/// not null. Hot cells skip the burn: their chemical bands are attenuated by dust only (Params::dust_kappa), the gas gets the absorbed photon
/// momentum, and the gas internal energy and the species are not changed.
template <typename problem_t>
auto computePhotoChemistry(amrex::MultiFab &mf, std::array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fc_mfs, const Real dt,
			   const Real max_density_allowed, const Real min_density_allowed, amrex::MultiFab &dustHeatingSource, amrex::MultiFab &radEnergySource,
			   quokka::ResampledCooling::ExternalHeatingRate const &G0Rate, amrex::iMultiFab const *hotMask) -> bool
{
	amrex::ignore_unused(dustHeatingSource, radEnergySource, G0Rate, hotMask);

	static_assert(Microphysics_Traits<problem_t>::photochemistry, "computePhotoChemistry needs Microphysics_Traits::photochemistry");
	using Network = typename Microphysics_Traits<problem_t>::Network;

	// The burn state: per chemical band the photon number and, if the network integrates the flux, a flux attenuation
	// factor; when the network heats the dust with chemical-band photons, the state that carries the dust members; with an ISM cooling
	// network, the state that carries G0.
	constexpr int vars_per_group = Network::integrate_rad_flux ? 2 : 1;
	constexpr bool ism_cooling = ism_cooling_enabled_v<problem_t>;
	static_assert(!(ism_cooling && RadSystem<problem_t>::chem_band_dust_heating_), "An ISM cooling network does not heat the dust (Q_dust).");
	using PhotochemState = std::conditional_t<
	    ism_cooling, quokka::microphysics::ISMPhotochemBurnState<Network::NumSpec, Network::NumChemBands, vars_per_group, Network::NumThermalBands>,
	    std::conditional_t<RadSystem<problem_t>::chem_band_dust_heating_,
			       quokka::microphysics::DustyPhotochemBurnState<Network::NumSpec, Network::NumChemBands, vars_per_group, Network::NumThermalBands>,
			       quokka::microphysics::PhotochemBurnState<Network::NumSpec, Network::NumChemBands, vars_per_group, Network::NumThermalBands>>>;
	// the burn's EOS (quokka::EOS<problem_t>); naming it through BurnSystem checks it is one a burn can use
	using BurnEOS = typename quokka::microphysics::BurnSystem<problem_t, PhotochemState>::EOS;

	// Start off by assuming a successful burn.
	int photochem_burn_success = 1;

	amrex::Gpu::Buffer<int> d_num_failed({0});
	auto *p_num_failed = d_num_failed.data();

	int num_failed = 0;

	const int firstChemIndex = RadSystem<problem_t>::radEnergy_index +
				   RadSystem<problem_t>::numRadVars_ * (RadSystem<problem_t>::nGroups_ - RadSystem_NChemBands<problem_t>::value);
	const int firstChemFxIndex = firstChemIndex + 1;
	const int firstChemFyIndex = firstChemFxIndex + 1;
	const int firstChemFzIndex = firstChemFyIndex + 1;

	// The O(v/c) radiation-pressure work term is gated on beta_order>=1 && is_hydro_enabled; the condition is
	// inlined inside the device lambda's if constexpr below to avoid NVCC first-capturing a local constexpr.

	amrex::GpuArray<Real, Network::NumChemBands> chemBandQuanta{};
	amrex::GpuArray<Real, Network::NumChemBands> invChemBandQuanta{};
	for (int nn = 0; nn < Network::NumChemBands; ++nn) {
		chemBandQuanta[nn] = RadSystem<problem_t>::GetChemBandQuanta(nn);
		invChemBandQuanta[nn] = 1.0_rt / chemBandQuanta[nn];
	}

	// copied to a local so the device lambda below captures it by value
	const amrex::GpuArray<double, RadSystem<problem_t>::nGroups_ + 1> radBoundaries = RadSystem<problem_t>::radBoundaries_;

	// Cells the burn skips (rho < min_density_allowed) must read zero, not the previous substep's deposit.
	if constexpr (RadSystem<problem_t>::chem_band_dust_heating_) {
		dustHeatingSource.setVal(0.0);
	}

	// the integrator's and the network's runtime parameters; the device lambda below captures these locals by value
	const quokka::microphysics::IntegratorParams integrator_params = quokka::microphysics::IntegratorParams::Parameters();
	const typename Network::Params network_params = Network::Parameters();
	const Real small_x = network_params.small_x;

	const BL_PROFILE("PhotoChemistry::computePhotoChemistry()");
	for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
		const amrex::Box &indexRange = iter.validbox();
		auto const &state = mf.array(iter);

		amrex::Array4<amrex::Real> dustHeatingSource_arr{};
		if constexpr (RadSystem<problem_t>::chem_band_dust_heating_) {
			dustHeatingSource_arr = dustHeatingSource.array(iter);
		}
		amrex::Array4<amrex::Real> radEnergySource_arr{};
		if constexpr (RadSystem<problem_t>::thermal_band_photochemistry_) {
			radEnergySource_arr = radEnergySource.array(iter);
		}
		const bool has_hot_mask = ism_cooling && (hotMask != nullptr);
		amrex::Array4<const int> hotMask_arr{};
		if (has_hot_mask) {
			hotMask_arr = hotMask->const_array(iter);
		}

		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			cons_fc[0] = fc_mfs[0]->const_array(iter);
#if (AMREX_SPACEDIM >= 2)
			cons_fc[1] = fc_mfs[1]->const_array(iter);
#endif
#if (AMREX_SPACEDIM == 3)
			cons_fc[2] = fc_mfs[2]->const_array(iter);
#endif
		}

		amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			const Real rho = state(i, j, k, RadSystem<problem_t>::gasDensity_index);
			// dont do photochemistry in cells with densities below the minimum density specified
			if (rho < min_density_allowed) {
				return;
			}
			// stop the test if we have reached very high densities
			if (rho > max_density_allowed) {
				amrex::Abort("Density exceeded max_density_allowed!");
			}

			const Real xmom = state(i, j, k, RadSystem<problem_t>::x1GasMomentum_index);
			const Real ymom = state(i, j, k, RadSystem<problem_t>::x2GasMomentum_index);
			const Real zmom = state(i, j, k, RadSystem<problem_t>::x3GasMomentum_index);
			const Real Ener = state(i, j, k, RadSystem<problem_t>::gasEnergy_index);
			const Real Emag = ComputeCellCenteredMagneticEnergy<problem_t>(i, j, k, cons_fc);

			const Real Eint = ::quokka::EOS<problem_t>::ComputeEintFromEgas(rho, xmom, ymom, zmom, Ener, Emag);

			// Also captures the variables that are first used inside an if constexpr below: nvcc rejects an extended device
			// lambda whose first capture of a variable is in a constexpr-if.
			amrex::ignore_unused(radBoundaries, radEnergySource_arr, dustHeatingSource_arr, network_params, G0Rate, hotMask_arr, dt);
			if constexpr (RadSystem<problem_t>::nGroupsThermal_ == 0) {
				// With no thermal groups the thermal IMEX stages are skipped, so check the chem-band opacities here.
				const auto massScalars = RadSystem<problem_t>::ComputeMassScalars(state, i, j, k);
				const Real Tgas = ::quokka::EOS<problem_t>::ComputeTgasFromEint(rho, Eint, massScalars);
				RadSystem<problem_t>::AssertChemBandOpacitiesAreZero(radBoundaries, rho, Tgas);
			}

			PhotochemState photochemstate;
			photochemstate.success = true;
			photochemstate.i = i;
			photochemstate.j = j;
			photochemstate.k = k;
			int burn_failed = 0;
			photochemstate.c_hat = RadSystem_Traits<problem_t>::c_hat_over_c * C::c_light;
			for (int nn = 0; nn < Network::NumSpec; ++nn) {
				photochemstate.xn[nn] = state(i, j, k, RadSystem<problem_t>::scalar0_index + nn) / Network::SpeciesMass()[nn];
			}
			// without integrate_rad_flux, the flux is attenuated after the burn by the change of the photon number
			[[maybe_unused]] amrex::GpuArray<Real, Network::NumChemBands> n_gamma_initial{};
			for (int nn = 0; nn < Network::NumChemBands; ++nn) {
				const Real n_gamma = state(i, j, k, firstChemIndex + Physics_NumVars::numRadVarsPerGroup * nn) * invChemBandQuanta[nn];
				photochemstate.rn[0 + PhotochemState::vars_per_group * nn] = n_gamma;
				if constexpr (Network::integrate_rad_flux) {
					photochemstate.rn[1 + PhotochemState::vars_per_group * nn] = 1.0_rt;
				} else {
					n_gamma_initial[nn] = n_gamma;
				}
			}
			amrex::GpuArray<Real, amrex::max(Network::NumThermalBands, 1)> re_thermal_initial{};
			if constexpr (RadSystem<problem_t>::thermal_band_photochemistry_) {
				for (int nn = 0; nn < Network::NumThermalBands; ++nn) {
					re_thermal_initial[nn] = state(i, j, k, RadSystem<problem_t>::radEnergy_index + RadSystem<problem_t>::numRadVars_ * nn);
					photochemstate.re_thermal[nn] = re_thermal_initial[nn];
				}
			}
			photochemstate.rho = rho;
			photochemstate.e = Eint / rho;
			if constexpr (PhotochemState::dust_absorption) {
				photochemstate.dust_kappa = network_params.dust_kappa;
				photochemstate.e_dust_absorbed = 0.0_rt;
			}

			// the temperature from the specific internal energy
			photochemstate.T = BurnEOS::TemperatureFromEnergy(photochemstate.e, photochemstate.xn);
			// hot cells skip the burn (their H is fully ionized, and the hot-cell step sets their internal energy)
			const bool hot = has_hot_mask && (hotMask_arr(i, j, k) != 0);
			// the attenuation factor of the chemical bands in a hot cell: dust only
			Real hot_attenuation = 1.0_rt;
			if constexpr (ism_cooling_enabled_v<problem_t>) { // not the local constexpr: nvcc would first-capture it here
				// the FUV field in Habing units, read by the network's photoelectric heating and grain recombination
				photochemstate.G0 = amrex::max(G0Rate(i, j, k), 0.0_rt);
				hot_attenuation = std::exp(-photochemstate.c_hat * network_params.dust_kappa * rho * dt);
			}

			if (!hot) {
				// do the actual integration
				quokka::microphysics::Burn<problem_t>(photochemstate, dt, integrator_params, network_params);

				if (std::isnan(photochemstate.xn[0]) || std::isnan(photochemstate.rho) || std::isnan(photochemstate.rn[0])) {
					amrex::Abort("Burner returned NAN");
				}

				if (!photochemstate.success) {
					burn_failed = 1;
				}

				if (burn_failed) {
					amrex::Gpu::Atomic::Add(p_num_failed, burn_failed);
				}

				// Ensure positivity
				for (double &nn : photochemstate.xn) {
					nn = amrex::max(nn, small_x);
				}
				for (int nn = 0; nn < Network::NumChemBands; nn += 1) {
					// TODO (james471): Ensure that flux doesn't deviate from the corresponding energy density.
					photochemstate.rn[static_cast<std::size_t>(nn) * PhotochemState::vars_per_group] =
					    amrex::max(photochemstate.rn[static_cast<std::size_t>(nn) * PhotochemState::vars_per_group], small_x);
				}

				for (int nn = 0; nn < Network::NumSpec; ++nn) {
					state(i, j, k, RadSystem<problem_t>::scalar0_index + nn) = photochemstate.xn[nn] * Network::SpeciesMass()[nn];
				}
			} else {
				for (int nn = 0; nn < Network::NumChemBands; ++nn) {
					Real &n_gamma = photochemstate.rn[static_cast<std::size_t>(nn) * PhotochemState::vars_per_group];
					n_gamma = amrex::max(hot_attenuation * n_gamma, small_x);
				}
			}
			// Update the chem-band photon number density, attenuate the flux by the burn's rn[1] factor or algebraically using the photon number
			// density if the network does not integrate the flux, and accumulate the momentum the gas absorbs from the O(v/c) work term: dP =
			// -(F_after - F_before) / c^2, summed over chem bands. The absorbed photon momentum is tied to the physical photon flux F = c E; the
			// reduced speed of light only changes the absorption rate used by the chemistry solve. dMom is computed here unconditionally (cheap)
			// and only applied when do_vc_work is true -- computing it outside the `if constexpr (do_vc_work)` block avoids NVCC's "cannot
			// first-capture in constexpr-if" restriction.
			const Real inv_c2 = 1.0_rt / (C::c_light * C::c_light);
			Real dMomX = 0.0_rt;
			Real dMomY = 0.0_rt;
			Real dMomZ = 0.0_rt;
			// per-band momentum-kick magnitudes, used only to split the optional work-term energy debit across bands
			[[maybe_unused]] amrex::GpuArray<Real, Network::NumChemBands> dMomMag{};
			[[maybe_unused]] Real dMomMagSum = 0.0_rt;
			for (int nn = 0; nn < Network::NumChemBands; ++nn) {
				const int fxIdx = firstChemFxIndex + Physics_NumVars::numRadVarsPerGroup * nn;
				const int fyIdx = firstChemFyIndex + Physics_NumVars::numRadVarsPerGroup * nn;
				const int fzIdx = firstChemFzIndex + Physics_NumVars::numRadVarsPerGroup * nn;
				const Real n_gamma_final = photochemstate.rn[0 + PhotochemState::vars_per_group * nn];
				state(i, j, k, firstChemIndex + Physics_NumVars::numRadVarsPerGroup * nn) = n_gamma_final * chemBandQuanta[nn];
				const Real FxOld = state(i, j, k, fxIdx);
				const Real FyOld = state(i, j, k, fyIdx);
				const Real FzOld = state(i, j, k, fzIdx);
				Real flux_factor = 0.0_rt;
				if (hot) {
					flux_factor = hot_attenuation;
				} else if constexpr (Network::integrate_rad_flux) {
					flux_factor = photochemstate.rn[1 + PhotochemState::vars_per_group * nn];
				} else {
					// flux is not carried in photochemstate; derive the attenuation factor from the change in n_gamma
					flux_factor = (n_gamma_initial[nn] > 0.0_rt) ? (n_gamma_final / n_gamma_initial[nn]) : 0.0_rt;
				}
				// dp = (F_before - F_after) / c^2 = (1 - flux_factor) * F_before / c^2
				const Real dpx = (1.0_rt - flux_factor) * FxOld * inv_c2;
				const Real dpy = (1.0_rt - flux_factor) * FyOld * inv_c2;
				const Real dpz = (1.0_rt - flux_factor) * FzOld * inv_c2;
				dMomX += dpx;
				dMomY += dpy;
				dMomZ += dpz;
				if constexpr (debit_work_term_from_radiation) {
					dMomMag[nn] = std::sqrt(dpx * dpx + dpy * dpy + dpz * dpz);
					dMomMagSum += dMomMag[nn];
				}
				state(i, j, k, fxIdx) = flux_factor * FxOld;
				state(i, j, k, fyIdx) = flux_factor * FyOld;
				state(i, j, k, fzIdx) = flux_factor * FzOld;
			}

			if constexpr (RadSystem<problem_t>::thermal_band_photochemistry_) {
				// Flux of thermal band is unchanged after burn since we assume isotropic emission.
				for (int nn = 0; nn < Network::NumThermalBands; ++nn) {
					radEnergySource_arr(i, j, k, nn) += (photochemstate.re_thermal[nn] - re_thermal_initial[nn]) / dt;
				}
			}

			if constexpr (PhotochemState::dust_absorption) {
				dustHeatingSource_arr(i, j, k) = photochemstate.e_dust_absorbed / dt;
			}

			// Quokka uses rho*eint. A hot cell's internal energy is set by the hot-cell step, not here.
			if (!hot) {
				const Real dEint = (photochemstate.e * photochemstate.rho) - Eint;
				state(i, j, k, RadSystem<problem_t>::gasInternalEnergy_index) += dEint;
				state(i, j, k, RadSystem<problem_t>::gasEnergy_index) += dEint;
			}

			// O(v/c) radiation-pressure work term: apply the absorbed photon momentum (dMom, computed above) to the
			// gas. This changes the kinetic energy of the updated momentum only; the auxiliary internal energy is
			// unaffected. Gated on beta_order>=1 && hydro, so beta_order==0 problems are untouched.
			if constexpr ((RadSystem_Traits<problem_t>::beta_order >= 1) && Physics_Traits<problem_t>::is_hydro_enabled) {
				const Real xmom_new = xmom + dMomX;
				const Real ymom_new = ymom + dMomY;
				const Real zmom_new = zmom + dMomZ;
				state(i, j, k, RadSystem<problem_t>::x1GasMomentum_index) = xmom_new;
				state(i, j, k, RadSystem<problem_t>::x2GasMomentum_index) = ymom_new;
				state(i, j, k, RadSystem<problem_t>::x3GasMomentum_index) = zmom_new;

				// Recompute total gas energy from the (unchanged) internal energy and the updated momentum so the
				// absorbed momentum appears only as kinetic energy.
				state(i, j, k, RadSystem<problem_t>::gasEnergy_index) = ::quokka::EOS<problem_t>::ComputeEgasFromEint(
				    rho, xmom_new, ymom_new, zmom_new, state(i, j, k, RadSystem<problem_t>::gasInternalEnergy_index), Emag);

				// Optionally enforce strict gas+radiation energy conservation: remove the work-term energy
				// (c / chat) * dEkin from the chem-band photon field, split across bands in proportion to each band's
				// momentum contribution, and rescale each band's flux by the same factor its energy density changes so
				// the reduced flux |F| / (c E) is preserved (keeps the M1 closure F / c <= E from being violated by the
				// debit). Disabled by default: conserving the ionizing photon number density is more important than
				// strict energy conservation for correct ionization-front propagation (see debit_work_term_from_radiation).
				if constexpr (debit_work_term_from_radiation) {
					if (dMomMagSum > 0.0_rt) {
						const Real dEkin = (xmom_new * xmom_new + ymom_new * ymom_new + zmom_new * zmom_new -
								    (xmom * xmom + ymom * ymom + zmom * zmom)) /
								   (2.0_rt * rho);
						const Real E_debit = (C::c_light / photochemstate.c_hat) * dEkin;
						for (int nn = 0; nn < Network::NumChemBands; ++nn) {
							const int eIdx = firstChemIndex + Physics_NumVars::numRadVarsPerGroup * nn;
							const int fxIdx = firstChemFxIndex + Physics_NumVars::numRadVarsPerGroup * nn;
							const int fyIdx = firstChemFyIndex + Physics_NumVars::numRadVarsPerGroup * nn;
							const int fzIdx = firstChemFzIndex + Physics_NumVars::numRadVarsPerGroup * nn;
							const Real E_old = state(i, j, k, eIdx); // > 0: rn[0] was clamped to small_x above
							const Real E_new =
							    amrex::max(E_old - E_debit * (dMomMag[nn] / dMomMagSum), small_x * chemBandQuanta[nn]);
							state(i, j, k, eIdx) = E_new;
							const Real flux_rescale = E_new / E_old;
							state(i, j, k, fxIdx) *= flux_rescale;
							state(i, j, k, fyIdx) *= flux_rescale;
							state(i, j, k, fzIdx) *= flux_rescale;
						}
					}
				}
			}
		});

#ifdef AMREX_USE_HIP
		amrex::Gpu::streamSynchronize(); // otherwise HIP may fail to allocate the necessary resources.
#endif
	}

	num_failed = *(d_num_failed.copyToHost());

	photochem_burn_success = num_failed == 0;
	amrex::ParallelDescriptor::ReduceIntMin(photochem_burn_success);

	if (!photochem_burn_success) {
		amrex::Abort("Burn failed in the Rosenbrock integrator. Aborting.");
	}

	return photochem_burn_success;
}

/// Run the photochemistry burn in every cell of `mf`, with no FUV field and no hot cells.
template <typename problem_t>
auto computePhotoChemistry(amrex::MultiFab &mf, std::array<amrex::MultiFab const *, AMREX_SPACEDIM> const &fc_mfs, const Real dt,
			   const Real max_density_allowed, const Real min_density_allowed, amrex::MultiFab &dustHeatingSource, amrex::MultiFab &radEnergySource)
    -> bool
{
	return computePhotoChemistry<problem_t>(mf, fc_mfs, dt, max_density_allowed, min_density_allowed, dustHeatingSource, radEnergySource, {}, nullptr);
}

} // namespace quokka::photochemistry

#endif
