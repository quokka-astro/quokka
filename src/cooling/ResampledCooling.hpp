// ABOUTME: Header for resampled cooling tables that interpolate on (rho, e_int) grid
// ABOUTME: Uses HDF5-format tables produced by extern/cooling/resample_grackle_cooling_tables.py
// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef RESAMPLEDCOOLING_HPP_ // NOLINT
#define RESAMPLEDCOOLING_HPP_
/// \file ResampledCooling.hpp
/// \brief Defines methods for interpolating cooling rates from resampled tables.
///

#include "AMReX_Extension.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_Parser.H"
#include "AMReX_iMultiFab.H"

#include "cooling/EOSTabulatedRegistry.hpp"
#include "hydro/hydro_system.hpp"
#include "math/ODEIntegrate.hpp"
#include "math/root_finding.hpp"
#include "util/DataTable.hpp"
#include <format>

namespace quokka::ResampledCooling
{

// Output indices into the DataTable<2, 5> for the five cooling quantities

class resampled_tables
{
      public:
	quokka::DataTable<2, 5> all_tables;
	amrex::Real cloudy_H_mass_fraction;
	bool include_pe{false};

	[[nodiscard]] auto const_tables() const -> resampledGpuConstTables;
	[[nodiscard]] auto const_tables_host() const -> resampledGpuConstTables;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto resampled_cooling_function(Real const rho, Real const Eint, resampledGpuConstTables const &tables) -> Real
{
	const Real eint = Eint / rho;
	std::array<amrex::Real, 2> const point = {rho, eint};

	// Interpolate cooling rate (DataTable handles fast_log coordinate transform internally)
	const Real Edot_over_rhosq = tables.all_tables.interpolate_single(point, COOLING_RATE_IDX);
	const Real Edot = Edot_over_rhosq * (rho * rho);
	return Edot;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto ComputeCoolingLength(Real const rho, Real const Eint, resampledGpuConstTables const &tables,
								   Real const_heating_rate = 0.0) -> Real
{
	// Compute cooling length l_cool = c_s * t_cool
	const Real eint = Eint / rho;
	std::array<amrex::Real, 2> const point = {rho, eint};
	const Real cs = tables.all_tables.interpolate_single(point, SOUND_SPEED_IDX);

	const Real Edot = resampled_cooling_function(rho, Eint, tables) + const_heating_rate;
	const Real t_cool = (Edot != 0.0) ? std::abs(Eint / Edot) : std::numeric_limits<Real>::max();

	return cs * t_cool;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto ComputePressureFromRhoEint(Real const rho, Real const Eint, resampledGpuConstTables const &tables) -> Real
{
	const Real eint = Eint / rho;
	std::array<amrex::Real, 2> const point = {rho, eint};
	return tables.all_tables.interpolate_single(point, PRESSURE_IDX);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto ComputeSoundSpeedFromRhoEint(Real const rho, Real const Eint, resampledGpuConstTables const &tables) -> Real
{
	const Real eint = Eint / rho;
	std::array<amrex::Real, 2> const point = {rho, eint};
	return tables.all_tables.interpolate_single(point, SOUND_SPEED_IDX);
}

//! \brief Spatially varying external heating rate per H atom (erg/s/H), evaluated as f(x, y, z, time, dt).
//!
//! Holds the compiled `heating_rate_external` parser together with the level geometry needed to turn
//! cell indices into coordinates. A default-constructed instance carries no parser and evaluates to zero.
struct ExternalHeatingRate {
	amrex::ParserExecutor<5> parser{};
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo{};
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx{};
	amrex::Real time{0.0};
	amrex::Real dt{0.0};

	[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(int i, [[maybe_unused]] int j, [[maybe_unused]] int k) const -> amrex::Real
	{
		if (!parser) {
			return 0.0;
		}
		const amrex::Real x = prob_lo[0] + (static_cast<amrex::Real>(i) + static_cast<amrex::Real>(0.5)) * dx[0];
#if (AMREX_SPACEDIM >= 2)
		const amrex::Real y = prob_lo[1] + (static_cast<amrex::Real>(j) + static_cast<amrex::Real>(0.5)) * dx[1];
#else
		const amrex::Real y = 0.0;
#endif
#if (AMREX_SPACEDIM == 3)
		const amrex::Real z = prob_lo[2] + (static_cast<amrex::Real>(k) + static_cast<amrex::Real>(0.5)) * dx[2];
#else
		const amrex::Real z = 0.0;
#endif
		return parser(x, y, z, time, dt);
	}
};

//! \brief Whether the cooling rate is looked up at the hydro EOS's temperature instead of at the gas internal energy.
//!
//! The cooling table is indexed by (rho, e_int), and its e_int <-> T relation uses Cloudy's own, temperature-dependent
//! mean molecular weight. With a non-tabulated hydro EOS (e.g. an ideal gas with a constant mu = 0.6) the same e_int
//! means a different temperature to the hydro and to the table. A problem can opt in by setting
//!     static constexpr bool cooling_uses_hydro_temperature = true;
//! in its EOS_Traits: the cooling step then takes T from the hydro EOS, converts it to the table's e_int at that T
//! (ComputeEgasFromTgas), and evaluates Lambda(n, T) there, so the gas cools at its own (hydro) temperature. The
//! temperature floor is likewise applied as a hydro temperature. Off by default (and meaningless with EOSTabulated).
template <typename problem_t> constexpr auto coolingUsesHydroTemperature() -> bool
{
	if constexpr (requires { EOS_Traits<problem_t>::cooling_uses_hydro_temperature; }) {
		static_assert(!EOS_Traits<problem_t>::cooling_uses_hydro_temperature || !quokka::EOS<problem_t>::is_tabulated,
			      "cooling_uses_hydro_temperature = true needs a non-tabulated EOS (with EOSTabulated, hydro and table agree already).");
		return EOS_Traits<problem_t>::cooling_uses_hydro_temperature;
	} else {
		return false;
	}
}

//! \brief Cooling-table internal energy (erg/cm^3) at which to evaluate the cooling rate for hydro internal energy Eint.
//! Identity unless coolingUsesHydroTemperature<problem_t>() (see above).
template <typename problem_t>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto TableEintFromHydroEint(Real const rho, Real const Eint, resampledGpuConstTables const &tables) -> Real
{
	if constexpr (coolingUsesHydroTemperature<problem_t>()) {
		const Real Tgas = quokka::EOS<problem_t>::ComputeTgasFromEint(rho, Eint);
		return ComputeEgasFromTgas(rho, Tgas, tables);
	} else {
		return Eint;
	}
}

template <typename problem_t> struct ResampledCoolingFunctor {
	Real rho;
	resampledGpuConstTables tables;
	Real const_heating_rate;

	AMREX_GPU_HOST_DEVICE ResampledCoolingFunctor(Real rho_in, resampledGpuConstTables const &tables_in, Real const_heating_rate_in)
	    : rho(rho_in), tables(tables_in), const_heating_rate(const_heating_rate_in)
	{
	}

	AMREX_GPU_HOST_DEVICE ~ResampledCoolingFunctor() = default;
	AMREX_GPU_HOST_DEVICE ResampledCoolingFunctor(ResampledCoolingFunctor const &) = default;
	AMREX_GPU_HOST_DEVICE ResampledCoolingFunctor(ResampledCoolingFunctor &&) = default;
	AMREX_GPU_HOST_DEVICE auto operator=(ResampledCoolingFunctor const &) -> ResampledCoolingFunctor & = default;
	AMREX_GPU_HOST_DEVICE auto operator=(ResampledCoolingFunctor &&) -> ResampledCoolingFunctor & = default;

	AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto operator()(Real /*t*/, quokka::valarray<Real, 1> &y_data, quokka::valarray<Real, 1> &y_rhs) const -> int
	{
		const Real Eint = y_data[0];
		y_rhs[0] = resampled_cooling_function(rho, TableEintFromHydroEint<problem_t>(rho, Eint, tables), tables) + const_heating_rate;
		return 0; // success
	}
};

// const_heating_rate_per_H: spatially uniform heating rate, unit erg/s/H
// external_heating: optional position-dependent heating rate added to it, unit erg/s/H
template <typename problem_t>
auto computeCooling(amrex::MultiFab &mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &mf_fc, const Real dt_in, resampled_tables &resampledTables,
		    const Real temp_floor, const Real const_heating_rate_per_H, ExternalHeatingRate const &external_heating = {}) -> bool
{
	const BL_PROFILE("quokka::ResampledCooling::computeCooling()");

	if constexpr (HydroSystem<problem_t>::is_eos_isothermal()) {
		amrex::Abort("Resampled cooling requires a non-isothermal EOS with positive gas internal energy.");
	}

	const Real dt = dt_in;
	const Real reltol_floor = 0.01;
	const Real rtol = 1.0e-4; // not recommended to change this

	auto tables = resampledTables.const_tables();

	const auto &ba = mf.boxArray();
	const auto &dmap = mf.DistributionMap();
	amrex::iMultiFab nsubstepsMF(ba, dmap, 1, 0);

	for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
		const amrex::Box &indexRange = iter.validbox();
		auto const &state = mf.array(iter);
		auto const &nsubsteps = nsubstepsMF.array(iter);

		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> state_fc{};
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
				state_fc[dir] = mf_fc[dir].const_array(iter);
			}
		}

		amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			// cooling function
			const Real rho = state(i, j, k, HydroSystem<problem_t>::density_index);
			const Real nH = rho * tables.cloudy_H_mass_fraction / C::m_p;			      // unit: cm^-3
			const Real heating_rate_per_H = const_heating_rate_per_H + external_heating(i, j, k); // unit: erg/s/H
			const ResampledCoolingFunctor<problem_t> user_rhs(rho, tables, heating_rate_per_H * nH);	      // unit: erg/cm^3/s

			// state vector
			const Real Eint = HydroSystem<problem_t>::ComputeInternalEnergy(state, i, j, k, &state_fc);
			quokka::valarray<Real, 1> y = {Eint};

			// integration tolerance
			Real Eint_floor = 0.0;
			if (temp_floor > 0.0) {
				if constexpr (coolingUsesHydroTemperature<problem_t>()) {
					Eint_floor = quokka::EOS<problem_t>::ComputeEintFromTgas(rho, temp_floor);
				} else {
					Eint_floor = ComputeEgasFromTgas(rho, temp_floor, tables);
				}
			}
			const Real abstol_floor = amrex::max(Eint_floor, std::numeric_limits<Real>::min());
			quokka::valarray<Real, 1> const abstol = {reltol_floor * abstol_floor};

			// do integration with RK2 (Heun's method)
			int nsteps = 0;
			rk_adaptive_integrate(user_rhs, 0, y, dt, rtol, abstol, nsteps);
			nsubsteps(i, j, k) = nsteps;

			// check if integration failed
			if (nsteps >= maxStepsODEIntegrate) {
				Real const Edot = resampled_cooling_function(rho, TableEintFromHydroEint<problem_t>(rho, Eint, tables), tables) +
						  heating_rate_per_H * nH; // unit: erg/cm^3/s
				Real const t_cool = (Edot != 0.0) ? std::abs(Eint / Edot) : std::numeric_limits<Real>::max();
				printf("max substeps exceeded! rho = %.17e, Eint = %.17e, cooling " // NOLINT
				       "time = %g, dt = %.17e\n",
				       rho, Eint, t_cool, dt);
			}
			const Real Eint_new = (temp_floor > 0.0) ? amrex::max(y[0], Eint_floor) : y[0];
			const Real dEint = Eint_new - Eint;

			state(i, j, k, HydroSystem<problem_t>::energy_index) += dEint;
			state(i, j, k, HydroSystem<problem_t>::internalEnergy_index) += dEint;
		});
	}

	const int nmax = nsubstepsMF.max(0);
	const Real navg = static_cast<Real>(nsubstepsMF.sum(0)) / static_cast<Real>(nsubstepsMF.boxArray().numPts());
	amrex::Print() << std::format("\tcooling substeps (per cell): avg {}, max {}\n", navg, nmax);

	// check if integration succeeded
	if (nmax >= maxStepsODEIntegrate) {
		amrex::Print() << "\t[ResampledCooling] Reaction ODE failure! Retrying hydro update...\n";
		return false;
	}
	return true; // success
}

auto readResampledData(std::string const &hdf5_file, resampled_tables &resampledTables) -> bool;

} // namespace quokka::ResampledCooling

#endif // RESAMPLEDCOOLING_HPP_
