// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef NETWORKS_THERMOPHOTOCHEMISTRY_ISM_HANDWRITTEN_NETWORK_HPP_
#define NETWORKS_THERMOPHOTOCHEMISTRY_ISM_HANDWRITTEN_NETWORK_HPP_
/// \file network.hpp
/// \brief The hand-written ISM thermophotochemistry network: case B photoionization of hydrogen in one LyC band, with the ISM cooling and
/// heating of src/cooling/ISMCooling.hpp (Ly-alpha, nebular lines, C II and O I, grain recombination, photoelectric and cosmic-ray heating).
/// It emits into no thermal bands: all cooling energy leaves the simulation. Dust absorbs the LyC photons (opacity Params::dust_kappa), and the
/// absorbed energy also leaves the simulation (there is no dust-gas thermal coupling), so ChemBandDustHeating is false. The burn runs on an
/// ISMPhotochemBurnState, which carries the FUV field G0 [Habing units] of the cell.

#include <cmath>

#include "AMReX.H"
#include "AMReX_Algorithm.H"
#include "AMReX_Array.H"
#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_ParmParse.H"
#include "AMReX_REAL.H"

#include "cooling/GrackleNTTable.hpp"
#include "cooling/ISMCooling.hpp"
#include "util/fundamental_constants.hpp"

namespace quokka::networks
{

using amrex::literals::operator""_rt;

struct ThermophotochemistryISMHandwritten {
	using Real = amrex::Real;

	/// the ISM cooling paths of Quokka (hot-cell step, G0, Grackle table) run with this network, and its burn carries G0
	static constexpr bool ism_cooling = true;

	static constexpr int NumSpec = 3;
	/// indices of the species in xn
	enum Species : int { H = 0, H_p, e }; // NOLINT(cppcoreguidelines-use-enum-class)

	/// mass of each species [g] (Microphysics' EOS/photoionization/_parameters)
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr auto SpeciesMass() -> amrex::GpuArray<amrex::Real, NumSpec>
	{
		return {{1.673773e-24, 1.6728620616289998e-24, 9.10938371e-28}};
	}
	/// adiabatic index of each species
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr auto SpeciesGamma() -> amrex::GpuArray<amrex::Real, NumSpec>
	{
		return {{5. / 3., 5. / 3., 5. / 3.}};
	}

	/// one ionizing (LyC) band, 13.6-26 eV, with a flat photon-number spectrum
	static constexpr int NumChemBands = 1;
	/// no thermal bands
	static constexpr int NumThermalBands = 0;
	/// the photon-number spectrum index alpha of each chemical band, n(E) ~ E^(alpha-2)
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr auto ChemBandsPowerLawIndex() -> amrex::GpuArray<double, NumChemBands> { return {{0.0}}; }
	/// the chemical band edges [eV]
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static constexpr auto ChemBands() -> amrex::GpuArray<double, NumChemBands + 1> { return {{13.6, 26.0}}; }

	/// whether each chemical band also integrates a flux attenuation factor
	static constexpr bool integrate_rad_flux = true;
	/// the dust absorbs LyC photons, but the absorbed energy is not passed to the dust (no Q_dust): it leaves the simulation
	static constexpr bool ChemBandDustHeating = false;

	/// The runtime parameters (prefix `network`). Kernels take a copy by value.
	struct Params {
		int recombination_switch = 1;
		int recombination_temperature_dependent = 1;
		int collisional_ionization_switch = 1;
		int energy_switch = 1;
		int photoheating_switch = 1;
		int recombination_cooling_switch = 1;
		int ion_ff_cooling_switch = 1;
		/// ISM metallicity in solar units, Z' = Z / Z_sun
		Real ism_metallicity = 1.0;
		/// cosmic-ray ionization rate of HI [s^-1]
		Real cr_ionization_rate_HI = 1.78e-18;
		int lya_cooling_switch = 1;
		int nebular_cooling_switch = 1;
		/// C II and O I fine-structure cooling
		int fine_structure_cooling_switch = 1;
		int grain_recombination_cooling_switch = 1;
		int pe_heating_switch = 1;
		int cr_heating_switch = 1;
		/// the gray dust opacity to the LyC photons [cm^2 g^-1]; 0 turns the dust absorption off
		Real dust_kappa = 0.0;
		/// the floor of the species after a burn
		Real small_x = 1.e-30;

		/// Read the parameters from the `network` prefix.
		static auto Read() -> Params
		{
			Params p{};
			const amrex::ParmParse pp("network");
			pp.query("recombination_switch", p.recombination_switch);
			pp.query("recombination_temperature_dependent", p.recombination_temperature_dependent);
			pp.query("collisional_ionization_switch", p.collisional_ionization_switch);
			pp.query("energy_switch", p.energy_switch);
			pp.query("photoheating_switch", p.photoheating_switch);
			pp.query("recombination_cooling_switch", p.recombination_cooling_switch);
			pp.query("ion_ff_cooling_switch", p.ion_ff_cooling_switch);
			pp.query("ism_metallicity", p.ism_metallicity);
			pp.query("cr_ionization_rate_HI", p.cr_ionization_rate_HI);
			pp.query("lya_cooling_switch", p.lya_cooling_switch);
			pp.query("nebular_cooling_switch", p.nebular_cooling_switch);
			pp.query("fine_structure_cooling_switch", p.fine_structure_cooling_switch);
			pp.query("grain_recombination_cooling_switch", p.grain_recombination_cooling_switch);
			pp.query("pe_heating_switch", p.pe_heating_switch);
			pp.query("cr_heating_switch", p.cr_heating_switch);
			pp.query("dust_kappa", p.dust_kappa);
			pp.query("small_x", p.small_x);
			return p;
		}
	};

	/// The parameters of this run, read on first use. Host only.
	static auto Parameters() -> const Params &
	{
		static const Params params = Params::Read();
		return params;
	}

	static constexpr int ie = e;
	static constexpr int iH = H;
	static constexpr int iHp = H_p;
	static constexpr int ienuc = NumSpec;
	static constexpr int i_ngamma = ienuc + 1;
	static constexpr int i_ngamma_flux = ienuc + 2;

	static constexpr amrex::Real RydbergEnergy = 13.6_rt * C::ev2erg;

	/// the case B networks' cross-section for the 13.6-26 eV band
	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_photoionization_coefficient(Real /*T*/) -> Real { return 3.2385396673401957e-18_rt; }

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_ionizing_band_photon_energy() -> Real
	{
		auto const ev_bounds = ChemBands();
		const amrex::Real ev_low = ev_bounds[0];
		const amrex::Real ev_high = ev_bounds[1];
		// flat photon-number spectrum (ChemBandsPowerLawIndex() = 0)
		return ev_low * ev_high * std::log(ev_high / ev_low) / (ev_high - ev_low) * C::ev2erg;
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_recombination_coefficient(Real T, const Params &p) -> Real
	{
		return quokka::ISMCooling::CaseBRecombinationCoefficient(T, p.recombination_temperature_dependent != 0).val;
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto dRecombination_coefficient_dT(Real T, const Params &p) -> Real
	{
		return quokka::ISMCooling::CaseBRecombinationCoefficient(T, p.recombination_temperature_dependent != 0).dT;
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_collisional_ionization_coefficient(Real T) -> Real
	{
		// Krumholz et al. 2007
		return 5.84e-11 * std::sqrt(T) * std::exp(-2.18e-11_rt / (C::k_B * T));
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto dCollisional_ionization_coefficient_dT(Real T) -> Real
	{
		return 5.84e-11 * 0.5 / std::sqrt(T) * std::exp(-2.18e-11_rt / (C::k_B * T)) +
		       5.84e-11 * std::sqrt(T) * std::exp(-2.18e-11_rt / (C::k_B * T)) * 2.18e-11_rt / (C::k_B * T * T);
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_ionization_heating_coefficient() -> Real
	{
		return amrex::max(get_ionizing_band_photon_energy() - RydbergEnergy, 0.0_rt);
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_recombination_cooling_coefficient(Real T) -> Real
	{
		// Krumholz et al. 2007
		if (T < 100.0_rt) {
			return 0.0_rt;
		}
		return 6.1e-10 * C::k_B * T * std::pow(T, -0.89);
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto dRecombination_cooling_coefficient_dT(Real T) -> Real
	{
		if (T < 100.0_rt) {
			return 0.0_rt;
		}
		return 6.1e-10 * C::k_B * (std::pow(T, -0.89) + T * (-0.89) * std::pow(T, -1.89));
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto get_ion_ff_cooling_coefficient(Real T) -> Real
	{
		return 1.3 * 1.427e-27 * std::sqrt(T); // Frazer and Heitsch 2019 (without their metal-line term, which the nebular lines replace)
	}

	AMREX_GPU_HOST_DEVICE AMREX_INLINE static auto d_ion_ff_cooling_coefficient_dT(Real T) -> Real { return 1.3 * 1.427e-27 * 0.5 / std::sqrt(T); }

	/// Net energy rate [erg cm^-3 s^-1] of the Lya, nebular, fine-structure, grain-recombination, PE and CR terms, as heating minus cooling,
	/// with its partial derivatives with respect to T, n_HI and n_H+. The terms that depend on the electron density use
	/// n_e^max (ISMCooling.hpp, ElectronDensityMax), whose dependence on n_HI, n_H+ and T is chained through; the network electron species
	/// does not enter. The derivative field dne of the result is zero.
	///
	/// Two guards keep the rates finite in unphysical states (an empty cell, or a negative number density in a Rosenbrock stage):
	/// n_HI and n_H+ are clamped to >= 0, and the partial with respect to a clamped density is returned as 0; n_e^max is floored at ne_floor
	/// (ISMCooling.hpp), with its derivatives set to 0 where the floor is active.
	template <typename BurnT>
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static auto get_ism_energy_terms(const BurnT &state, const Params &p) -> quokka::ISMCooling::Rate
	{
		namespace ISM = quokka::ISMCooling;
		if (p.energy_switch == 0) {
			return {.val = 0.0_rt, .dT = 0.0_rt, .dne = 0.0_rt, .dnHI = 0.0_rt, .dnHp = 0.0_rt};
		}
		const auto *table = ISM::GetGrackleNTTable();
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(table != nullptr,
						 "thermophotochemistry_ism_handwritten: the Grackle (nH, T) table is not registered (ism_cooling.grackle_nT_table)");

		const amrex::Real T = state.T;
		const amrex::Real n_HI = amrex::max(state.xn[iH], 0.0_rt);
		const amrex::Real n_Hp = amrex::max(state.xn[iHp], 0.0_rt);
		const amrex::Real G0 = state.G0;
		const amrex::Real Zp = p.ism_metallicity;

		const auto nt = ISM::LookupGrackleNT(n_HI + n_Hp, T, *table);
		auto ne = ISM::ElectronDensityMax(n_HI, n_Hp, nt.xe, nt.dxe_dT, nt.dxe_dnH, Zp, p.cr_ionization_rate_HI, get_recombination_coefficient(T, p),
						  dRecombination_coefficient_dT(T, p));
		// keep the rates finite when there is no gas at all
		if (ne.ne < ISM::ne_floor) {
			ne = {ISM::ne_floor, 0.0_rt, 0.0_rt, 0.0_rt, 0};
		}

		ISM::Rate net{.val = 0.0_rt, .dT = 0.0_rt, .dne = 0.0_rt, .dnHI = 0.0_rt, .dnHp = 0.0_rt};
		// add sign * r, with the dependence on ne chained through n_e^max
		const auto add = [&](const ISM::Rate &r, amrex::Real sign) {
			net.val += sign * r.val;
			net.dT += sign * (r.dT + r.dne * ne.dT);
			net.dnHI += sign * (r.dnHI + r.dne * ne.dnHI);
			net.dnHp += sign * (r.dnHp + r.dne * ne.dnHp);
		};
		if (p.lya_cooling_switch != 0) {
			add(ISM::LyaCooling(n_HI, ne.ne, T), -1.0_rt);
		}
		if (p.nebular_cooling_switch != 0) {
			add(ISM::NebularCooling(n_Hp, ne.ne, T, Zp), -1.0_rt);
		}
		if (p.fine_structure_cooling_switch != 0) {
			add(ISM::CIICooling(n_HI, n_Hp, ne.ne, T, Zp), -1.0_rt);
			add(ISM::OICooling(n_HI, ne.ne, T, Zp), -1.0_rt);
		}
		if (p.grain_recombination_cooling_switch != 0) {
			add(ISM::GrainRecombinationCooling(n_HI, n_Hp, ne.ne, T, G0, Zp), -1.0_rt);
		}
		if (p.pe_heating_switch != 0) {
			add(ISM::PEHeating(n_HI, n_Hp, ne.ne, T, G0, Zp), 1.0_rt);
		}
		if (p.cr_heating_switch != 0) {
			add(ISM::CRHeating(n_HI, p.cr_ionization_rate_HI, 0.0_rt), 1.0_rt); // y_He = 0 until the network has helium
		}
		// the rates are constant in a density that is clamped
		if (state.xn[iH] < 0.0_rt) {
			net.dnHI = 0.0_rt;
		}
		if (state.xn[iHp] < 0.0_rt) {
			net.dnHp = 0.0_rt;
		}
		return net;
	}

	template <typename BurnT, typename Vector> AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void rhs(const BurnT &state, const Params &p, Vector &ydot)
	{
		const amrex::Real sigma_photo = get_photoionization_coefficient(state.T);
		const amrex::Real chat_sigma_photo = state.c_hat * sigma_photo;
		const amrex::Real sigma_coll = (p.collisional_ionization_switch != 0) ? get_collisional_ionization_coefficient(state.T) : 0.0_rt;

		const amrex::Real n_e = state.xn[ie];
		const amrex::Real n_HI = state.xn[iH];
		const amrex::Real n_HII = state.xn[iHp];
		const amrex::Real n_gamma = amrex::max(state.rn[0], 0.0_rt);

		const amrex::Real photoionization_term = chat_sigma_photo * n_HI * n_gamma;
		const amrex::Real collisional_ionization_term = (p.collisional_ionization_switch != 0) ? n_e * n_HI * sigma_coll : 0.0_rt;
		const amrex::Real recombination_term =
		    (p.recombination_switch != 0) ? get_recombination_coefficient(state.T, p) * n_e * n_HII : 0.0_rt;

		ydot[ie] = photoionization_term + collisional_ionization_term - recombination_term;
		ydot[iH] = -ydot[ie];
		ydot[iHp] = ydot[ie];
		const bool energy_on = (p.energy_switch != 0);
		const amrex::Real recombination_cooling_rate =
		    (energy_on && p.recombination_cooling_switch != 0) ? get_recombination_cooling_coefficient(state.T) * n_e * n_HII : 0.0_rt;
		const amrex::Real ion_ff_cooling_rate =
		    (energy_on && p.ion_ff_cooling_switch != 0) ? get_ion_ff_cooling_coefficient(state.T) * n_e * n_HII : 0.0_rt;
		const amrex::Real collisional_ionization_cooling_rate =
		    (energy_on && p.collisional_ionization_switch != 0) ? RydbergEnergy * collisional_ionization_term : 0.0_rt;
		const amrex::Real photoheating_rate =
		    (energy_on && p.photoheating_switch != 0) ? get_ionization_heating_coefficient() * photoionization_term : 0.0_rt;
		amrex::Real energy_source = 0.0_rt;
		energy_source += photoheating_rate;
		energy_source -= recombination_cooling_rate;
		energy_source -= ion_ff_cooling_rate;
		energy_source -= collisional_ionization_cooling_rate;
		energy_source += get_ism_energy_terms(state, p).val;
		ydot[ienuc] = energy_source / state.rho;

		// dust absorption of the LyC photons; the absorbed energy leaves the simulation
		const amrex::Real chat_dust_kappa_rho = state.c_hat * p.dust_kappa * state.rho;
		ydot[i_ngamma] = -photoionization_term - chat_dust_kappa_rho * n_gamma;
		if constexpr (BurnT::vars_per_group == 2) {
			const amrex::Real n_gamma_flux = state.rn[1];
			ydot[i_ngamma_flux] = -chat_sigma_photo * n_HI * n_gamma_flux - chat_dust_kappa_rho * n_gamma_flux;
		}
	}

	/// The Jacobian of rhs, 0-based. The caller zeroes jac first, so only the nonzero entries are written.
	template <typename BurnT, typename MatrixType>
	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void jac(const BurnT &state, const Params &p, MatrixType &jac)
	{
		const int recombination_switch = p.recombination_switch;
		const int collisional_ionization_switch = p.collisional_ionization_switch;
		const int energy_switch = p.energy_switch;
		const int photoheating_switch = p.photoheating_switch;
		const int recombination_cooling_switch = p.recombination_cooling_switch;
		const int ion_ff_cooling_switch = p.ion_ff_cooling_switch;

		const amrex::Real sigma_photo = get_photoionization_coefficient(state.T);
		const amrex::Real chat_sigma_photo = state.c_hat * sigma_photo;
		amrex::Real sigma_coll = 0.0_rt;
		amrex::Real d_sigma_coll_dT = 0.0_rt;
		if (collisional_ionization_switch != 0) {
			sigma_coll = get_collisional_ionization_coefficient(state.T);
			d_sigma_coll_dT = dCollisional_ionization_coefficient_dT(state.T);
		}
		amrex::Real alpha_rec = 0.0_rt;
		amrex::Real d_alpha_rec_dT = 0.0_rt;
		if (recombination_switch != 0) {
			alpha_rec = get_recombination_coefficient(state.T, p);
			d_alpha_rec_dT = dRecombination_coefficient_dT(state.T, p);
		}

		const amrex::Real Gamma_photo = ((energy_switch != 0) && (photoheating_switch != 0)) ? get_ionization_heating_coefficient() : 0.0_rt;
		const amrex::Real Lambda_rec =
		    ((energy_switch != 0) && (recombination_cooling_switch != 0)) ? get_recombination_cooling_coefficient(state.T) : 0.0_rt;
		const amrex::Real d_Lambda_rec_dT =
		    ((energy_switch != 0) && (recombination_cooling_switch != 0)) ? dRecombination_cooling_coefficient_dT(state.T) : 0.0_rt;
		const amrex::Real Lambda_ff = ((energy_switch != 0) && (ion_ff_cooling_switch != 0)) ? get_ion_ff_cooling_coefficient(state.T) : 0.0_rt;
		const amrex::Real d_Lambda_ff_dT =
		    ((energy_switch != 0) && (ion_ff_cooling_switch != 0)) ? d_ion_ff_cooling_coefficient_dT(state.T) : 0.0_rt;

		const amrex::Real n_e = state.xn[ie];
		const amrex::Real n_HI = state.xn[iH];
		const amrex::Real n_HII = state.xn[iHp];
		const amrex::Real n_gamma = amrex::max(state.rn[0], 0.0_rt);
		const amrex::Real n_gamma_active = (state.rn[0] >= 0.0_rt) ? 1.0_rt : 0.0_rt;

		const amrex::Real d_collisional_ionization_term_dT = collisional_ionization_switch * n_e * n_HI * d_sigma_coll_dT;
		const amrex::Real d_recombination_term_dT = recombination_switch * (d_alpha_rec_dT * n_e * n_HII);
		const amrex::Real d_recombination_cooling_dT = recombination_cooling_switch * (d_Lambda_rec_dT * n_e * n_HII);
		const amrex::Real d_ion_ff_cooling_dT = ion_ff_cooling_switch * (d_Lambda_ff_dT * n_e * n_HII);

		const amrex::Real dTde = 1 / state.dedT;
		const auto ism = get_ism_energy_terms(state, p);

		const amrex::Real chat_dust_kappa_rho = state.c_hat * p.dust_kappa * state.rho;

		jac(ie, ie) = (collisional_ionization_switch * n_HI * sigma_coll - recombination_switch * alpha_rec * n_HII);
		jac(ie, iH) = (chat_sigma_photo * n_gamma + collisional_ionization_switch * n_e * sigma_coll);
		jac(ie, iHp) = -recombination_switch * alpha_rec * n_e;
		jac(ie, ienuc) = (d_collisional_ionization_term_dT - d_recombination_term_dT) * dTde;
		jac(ie, i_ngamma) = n_gamma_active * chat_sigma_photo * n_HI;

		jac(iH, ie) = -jac(ie, ie);
		jac(iH, iH) = -jac(ie, iH);
		jac(iH, iHp) = -jac(ie, iHp);
		jac(iH, ienuc) = -jac(ie, ienuc);
		jac(iH, i_ngamma) = -jac(ie, i_ngamma);
		jac(iHp, ie) = jac(ie, ie);
		jac(iHp, iH) = jac(ie, iH);
		jac(iHp, iHp) = jac(ie, iHp);
		jac(iHp, ienuc) = jac(ie, ienuc);
		jac(iHp, i_ngamma) = jac(ie, i_ngamma);

		jac(ienuc, ie) = energy_switch *
				 (-recombination_cooling_switch * Lambda_rec * n_HII - ion_ff_cooling_switch * Lambda_ff * n_HII -
				  RydbergEnergy * collisional_ionization_switch * n_HI * sigma_coll) /
				 state.rho;
		jac(ienuc, iH) = (energy_switch * (photoheating_switch * Gamma_photo * chat_sigma_photo * n_gamma -
						   RydbergEnergy * collisional_ionization_switch * n_e * sigma_coll) +
				  ism.dnHI) /
				 state.rho;
		jac(ienuc, iHp) =
		    (energy_switch * (-recombination_cooling_switch * Lambda_rec * n_e - ion_ff_cooling_switch * Lambda_ff * n_e) + ism.dnHp) / state.rho;
		jac(ienuc, ienuc) =
		    (energy_switch * (-d_recombination_cooling_dT - d_ion_ff_cooling_dT - RydbergEnergy * d_collisional_ionization_term_dT) + ism.dT) * dTde /
		    state.rho;
		jac(ienuc, i_ngamma) = energy_switch * (photoheating_switch * Gamma_photo * chat_sigma_photo * n_HI) * n_gamma_active / state.rho;

		jac(i_ngamma, iH) = -chat_sigma_photo * n_gamma;
		jac(i_ngamma, i_ngamma) = -n_gamma_active * (chat_sigma_photo * n_HI + chat_dust_kappa_rho);

		if constexpr (BurnT::vars_per_group == 2) {
			const amrex::Real n_gamma_flux = state.rn[1];
			jac(i_ngamma_flux, iH) = -chat_sigma_photo * n_gamma_flux;
			jac(i_ngamma_flux, i_ngamma_flux) = -n_HI * chat_sigma_photo - chat_dust_kappa_rho;
		}
	}
};

/// The ISM network without the flux attenuation factor: the flux is attenuated after the burn by the change of the photon number.
struct ThermophotochemistryISMHandwrittenNoFlux : ThermophotochemistryISMHandwritten {
	static constexpr bool integrate_rad_flux = false;
};

} // namespace quokka::networks

#endif // NETWORKS_THERMOPHOTOCHEMISTRY_ISM_HANDWRITTEN_NETWORK_HPP_
