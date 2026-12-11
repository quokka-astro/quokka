// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PHYSICS_INFO_HPP_ // NOLINT
#define PHYSICS_INFO_HPP_

#include "AMReX_Array4.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_REAL.H"
#include "physics_numVars.hpp"
#include "util/fundamental_constants.hpp"
#include <AMReX.H>
#include <array>

using Real = amrex::Real;

// enum for unit system, one of CGS, CONSTANTS, CUSTOM
enum class UnitSystem { CGS, CONSTANTS, CUSTOM };

// enum for MHD resistivity model
enum class ResistivityModel {
	none,		 // no physical resistivity model
	constant,	 // uniform Ohmic resistivity; eta read from mhd.resistivity in the TOML input file
	problem_defined, // per-cell Ohmic resistivity; eta returned by a problem-specific computeResistivity device function
};

// enum for hydro (shear + bulk) viscosity model
enum class ViscosityModel {
	none,		 // no physical viscosity model
	constant,	 // uniform shear/bulk viscosity; read from hydro.shear_viscosity / hydro.bulk_viscosity in the TOML input file
	problem_defined, // per-cell viscosity; returned by a problem-specific computeViscosity device function
};

// enum for thermal conduction conductivity model
enum class ConductionModel {
	none,		 // no thermal conduction
	constant,	 // uniform conductivity; read from the conduction.* coefficients in the TOML input file
	spitzer,	 // Spitzer conductivity, kappa = kappa0 * T^2.5; kappa0 read from the conduction.* coefficients in the TOML input file
	problem_defined, // per-point conductivity; returned by a problem-specific computeConductivity device function
};

// enum for thermal conduction geometry
enum class ConductionGeometry {
	isotropic,   // heat flux along -grad T (IsoConduction)
	anisotropic, // heat flux along the magnetic field (AnisoConduction); requires MHD
};

// default values for all Physics_Traits fields; specialize Physics_Traits by inheriting from this
// struct and overriding only the fields that differ from the defaults
struct DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = false;
	static constexpr int numMassScalars = 0;
	// NOTE: numPassiveScalars is evaluated at the point of definition of DefaultPhysicsTraits, not
	// at the point of specialization. If you override numMassScalars, you MUST also explicitly
	// override numPassiveScalars, or it will silently inherit the pre-evaluated default of 0.
	static constexpr int numPassiveScalars = numMassScalars + 0;
	static constexpr bool is_radiation_enabled = false;
	static constexpr bool is_dust_enabled = false;
	static constexpr bool is_dust_gsd_enabled = false;
	static constexpr bool is_self_gravity_enabled = false;
	static constexpr bool is_mhd_enabled = false;
	static constexpr ResistivityModel resistivity_model = ResistivityModel::none;
	static constexpr ViscosityModel viscosity_model = ViscosityModel::none;
	static constexpr ConductionModel conduction_model = ConductionModel::none;
	static constexpr ConductionGeometry conduction_geometry = ConductionGeometry::isotropic;
	static constexpr int nGroups = 1;     // number of radiation groups
	static constexpr int nDustGroups = 1; // number of dust groups
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
	static constexpr double boltzmann_constant = C::k_B;	    // Hydro, EOS
	static constexpr double gravitational_constant = C::Gconst; // gravity
	static constexpr double c_light = C::c_light;		    // radiation
	static constexpr double radiation_constant = C::a_rad;	    // radiation
	static constexpr double unit_length = 1.0;
	static constexpr double unit_mass = 1.0;
	static constexpr double unit_time = 1.0;
	static constexpr double unit_temperature = 1.0;
	// default values for cosmology
	static constexpr bool is_cosmology_enabled = false;
	static constexpr amrex::Real omega_m = 0.30966;
	static constexpr amrex::Real omega_r = 9.13896e-05;
	static constexpr amrex::Real omega_lambda = 0.68885;
	static constexpr amrex::Real omega_b = 0.04897;
	static constexpr amrex::Real omega_dm = 0.26069;
	static constexpr amrex::Real hubble_constant = 1.0;
	static constexpr amrex::Real a_init = 1.0;
	static constexpr amrex::Real cosmology_dt_limit = 0.01;
};

// this struct is specialized by the user application code.
template <typename problem_t> struct Physics_Traits : DefaultPhysicsTraits {};

// this struct stores the indices at which quantities start
template <typename problem_t> struct Physics_Indices {
	static_assert(!Physics_Traits<problem_t>::is_dust_gsd_enabled || Physics_Traits<problem_t>::is_dust_enabled, "Dust GSD requires dust to be enabled.");
	static constexpr int numDustVarsPerGroup = Physics_Traits<problem_t>::is_dust_gsd_enabled ? 5 : 4;

	// number of cc quantities
	// the hydro variables are always allocated: is_hydro_enabled only controls whether they are advected,
	// so the gas state (and any Strang-split sources acting on it) exists even when hydro is disabled
	static constexpr int nvarTotal_cc =
	    Physics_Traits<problem_t>::numPassiveScalars + Physics_NumVars::numHydroVars +
	    numDustVarsPerGroup * Physics_Traits<problem_t>::nDustGroups * static_cast<int>(Physics_Traits<problem_t>::is_dust_enabled) +
	    Physics_NumVars::numRadVarsPerGroup * Physics_Traits<problem_t>::nGroups * static_cast<int>(Physics_Traits<problem_t>::is_radiation_enabled);

	// cell-centered
	static constexpr int hydroFirstIndex = 0;
	static constexpr int pscalarFirstIndex = Physics_NumVars::numHydroVars;
	static constexpr int dustFirstIndex = pscalarFirstIndex + Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int radFirstIndex =
	    dustFirstIndex + numDustVarsPerGroup * Physics_Traits<problem_t>::nDustGroups * static_cast<int>(Physics_Traits<problem_t>::is_dust_enabled);
	// face-centered
	static constexpr int nvarPerDim_fc = Physics_NumVars::numMHDVars_per_dim * static_cast<int>(Physics_Traits<problem_t>::is_mhd_enabled);
	static constexpr int nvarTotal_fc = AMREX_SPACEDIM * nvarPerDim_fc;
	static constexpr int mhdFirstIndex = 0;
};

// Compute cell-centered magnetic energy density (0.5 * B^2) from face-centered field data.
// Defined here (rather than inline in a ParallelFor lambda) to work around an NVCC limitation
// that disallows first-capturing variables in constexpr-if contexts inside extended device lambdas.
template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto ComputeCellCenteredMagneticEnergy(int i, int j, int k,
									   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &fc) -> double
{
	if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
		constexpr int mhdIdx = Physics_Indices<problem_t>::mhdFirstIndex;
		const amrex::Real bx = 0.5 * (fc[0](i, j, k, mhdIdx) + fc[0](i + 1, j, k, mhdIdx));
#if (AMREX_SPACEDIM >= 2)
		const amrex::Real by = 0.5 * (fc[1](i, j, k, mhdIdx) + fc[1](i, j + 1, k, mhdIdx));
#endif
#if (AMREX_SPACEDIM == 3)
		const amrex::Real bz = 0.5 * (fc[2](i, j, k, mhdIdx) + fc[2](i, j, k + 1, mhdIdx));
#endif
		return 0.5 * (AMREX_D_TERM(bx * bx, +by * by, +bz * bz));
	}
	return 0.0;
}

#endif // PHYSICS_INFO_HPP_
