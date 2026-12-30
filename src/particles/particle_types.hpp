// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PARTICLE_TYPES_HPP_
#define PARTICLE_TYPES_HPP_

#include <cmath>

#include "AMReX_AmrParticles.H"
#include "AMReX_BLassert.H"
#include "AMReX_Enum.H"
#include "AMReX_ParIter.H"
#include "AMReX_Vector.H"
#include "particles/chabrier_imf.hpp"
#include "particles/particle_chemical_yield.hpp"
#include "particles/stellar_models.hpp"
#include "physics_info.hpp"
#include "util/fundamental_constants.hpp"
#include "util/time_units.hpp"

#include <cstddef>
#include <string>
#include <vector>

// Function to create bit flags: bitflag(position) = 2^(position - 1)
// Example: bitflag<1>() = 1, bitflag<2>() = 2, bitflag<3>() = 4, ...
template <unsigned int position> constexpr auto bitflag() -> unsigned int { return 1U << (position - 1U); }

// Particle type flags that can be combined using bitwise OR operation (|).
// Example: To enable both CIC and Rad particles, use:
//   particle_switch = ParticleSwitch::CIC | ParticleSwitch::Rad  (= 0b00000011)
// To check if CIC particles are enabled:
//   if (particle_switch & ParticleSwitch::CIC) { ... }
enum class ParticleSwitch : unsigned int {
	None = 0U,			     // No particles, = 0b0000
	CIC = bitflag<1>(),		     // Cloud-In-Cell (gravitating) particles, = 0b0001
	Rad = bitflag<2>(),		     // Radiation particles, = 0b0010
	CICRad = bitflag<3>(),		     // Combined gravitating-radiating particles, = 0b0100
	StochasticStellarPop = bitflag<4>(), // Stellar population particles, = 0b1000
	Sink = bitflag<5>(),		     // Sink particles, = 0b10000
	Test = bitflag<6>(),		     // Test particles with all features enabled, = 0b100000
	Star = bitflag<7>()		     // Star particles, = 0b1000000
};

// Enable bitwise operations on the enum class
constexpr auto operator|(ParticleSwitch a, ParticleSwitch b) -> ParticleSwitch
{
	return static_cast<ParticleSwitch>(static_cast<unsigned int>(a) | static_cast<unsigned int>(b));
}

constexpr auto operator&(ParticleSwitch flags, ParticleSwitch flag) -> bool
{
	return (static_cast<unsigned int>(flags) & static_cast<unsigned int>(flag)) != 0;
}

// This struct should be specialized by the user application code to configure particle behavior.
// The particle_switch member determines which particle types are enabled using bitwise flags.
// Examples:
// - static constexpr ParticleSwitch particle_switch = ParticleSwitch::None             -> No particles enabled
// - static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC              -> Only CIC particles
// - static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC | ParticleSwitch::Rad -> Both CIC and Rad particles
// Examples that will cause a compile error:
// - static constexpr int particle_switch = 1;
// enum class TestEnum : unsigned int {
// 	MISTAKE = 0b00000100U,
// };
// - static constexpr TestEnum particle_switch = TestEnum::MISTAKE;
// - static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC | TestEnum::MISTAKE;
struct DefaultParticleTraits {
	static constexpr bool enable_chemical_feedback = false;
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::None; // Determines which particle types are enabled using bitwise flags.
	using stellar_model = quokka::ToyStellarModel;				// Default stellar-evolution model
};

// This struct should be specialized by the user application code to configure particle behavior.
// Inherits from DefaultParticleTraits so that new parameters added to it don't require updating every problem.
template <typename problem_t> struct Particle_Traits : DefaultParticleTraits {};

// Static assertion helper to verify that particle_switch is of the correct type
namespace detail
{
template <typename problem_t> constexpr void verify_particle_switch_type()
{
	// This will fail to compile if particle_switch is not of type ParticleSwitch
	static_assert(std::is_same_v<decltype(Particle_Traits<problem_t>::particle_switch), const ParticleSwitch>,
		      "ERROR: Particle_Traits::particle_switch must be of type ParticleSwitch. "
		      "Use any of the members of ParticleSwitch enum class, or combinations with '|'");
}
} // namespace detail

namespace quokka
{

inline std::vector<std::string> chemical_tracked_isotope_list{"C12", "N14", "O16"}; // NOLINT
inline std::vector<std::string> chemical_tracked_channel_list{"SNII", "WR", "AGB"}; // NOLINT

inline auto chemicalTrackedIsotopeList() -> const std::vector<std::string> & { return chemical_tracked_isotope_list; }

inline auto chemicalTrackedChannelList() -> const std::vector<std::string> & { return chemical_tracked_channel_list; }

// Enum class to identify different particle types
enum class ParticleType {
	Rad,		      // Radiation particles
	CIC,		      // Gravitating particles
	CICRad,		      // Gravitating radiation particles
	StochasticStellarPop, // Stellar population particles
	Sink,		      // Sink particles
	Test,		      // Test particles with all features enabled
	Star,		      // Star particles
	StationaryEvent	      // Prescribed events at fixed positions, without gravitating mass
};

// Compile-time particle metadata.
// Default policy: do not split particles during restart refinement unless explicitly enabled.
template <ParticleType particleType> struct ParticleTypeTraits {
	static constexpr bool allow_restart_refine_splitting = false;
};

template <> struct ParticleTypeTraits<ParticleType::CIC> {
	static constexpr bool allow_restart_refine_splitting = true;
};

template <> struct ParticleTypeTraits<ParticleType::CICRad> {
	static constexpr bool allow_restart_refine_splitting = true;
};

// Enum for SN schemes: ThermalOnly, ThermalAndMomentum
AMREX_ENUM(SNScheme,				   // NOLINT
	   SN_thermal_only,			   // pure thermal
	   SN_thermal_or_thermal_momentum,	   // pure thermal (RM<1) or thermal+momentum (RM>=1)
	   SN_thermal_kinetic_or_thermal_momentum, // thermal+kinetic (RM<1) or thermal+momentum (RM>=1)
	   SN_pure_kinetic_or_thermal_momentum	   // pure kinetic (RM<1) or thermal+momentum (RM>=1)
);

//-------------------- Radiation particles --------------------

// Indices for radiation particles (Rad_particles) using AMREX_ENUM for automatic string conversion
AMREX_ENUM(RadParticleRealIdx, // NOLINT
	   birth_time,	       // Time when particle becomes active
	   death_time,	       // Time when particle becomes inactive
	   luminosity	       // Base luminosity component (expanded to luminosity_0, luminosity_1, ... in I/O)
);

// Backward compatibility aliases for existing code
constexpr int RadParticleBirthTimeIdx = static_cast<int>(RadParticleRealIdx::birth_time);
constexpr int RadParticleDeathTimeIdx = static_cast<int>(RadParticleRealIdx::death_time);
constexpr int RadParticleLumIdx = static_cast<int>(RadParticleRealIdx::luminosity); // Base index for luminosity components

// Number of real components for Rad_particles, birth time + death time + radiation groups
template <typename problem_t>
constexpr int RadParticleRealComps = []() constexpr {
	if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || Physics_Traits<problem_t>::is_radiation_enabled) {
		return 2 + Physics_Traits<problem_t>::nGroups; // birth_time death_time lum1 ... lumN
	} else {
		return 2; // birth_time death_time
	}
}();

// Type definitions for Rad_particles container and iterator
template <typename problem_t> using RadParticleContainer = amrex::AmrParticleContainer<RadParticleRealComps<problem_t>>;
template <typename problem_t> using RadParticleIterator = amrex::ParIter<RadParticleRealComps<problem_t>>;

//-------------------- Gravitating particles --------------------

// Indices for gravitating particles (CIC_particles) using AMREX_ENUM for automatic string conversion
AMREX_ENUM(CICParticleRealIdx, // NOLINT
	   mass,	       // Mass of the particle
	   vx,		       // Velocity in x direction
	   vy,		       // Velocity in y direction
	   vz		       // Velocity in z direction
);

// Backward compatibility aliases for existing code
constexpr int CICParticleMassIdx = static_cast<int>(CICParticleRealIdx::mass);
constexpr int CICParticleVxIdx = static_cast<int>(CICParticleRealIdx::vx);
constexpr int CICParticleVyIdx = static_cast<int>(CICParticleRealIdx::vy);
constexpr int CICParticleVzIdx = static_cast<int>(CICParticleRealIdx::vz);

// Number of real components for CIC_particles, mass + 3 velocity components
constexpr int CICParticleRealComps = 4;

// Type definitions for CIC_particles container and iterator
using CICParticleContainer = amrex::AmrParticleContainer<CICParticleRealComps>;
using CICParticleIterator = amrex::ParIter<CICParticleRealComps>;

//-------------------- Gravitating radiation particles --------------------

// Indices for gravitating radiation particles (CICRad_particles) using AMREX_ENUM for automatic string conversion
AMREX_ENUM(CICRadParticleRealIdx, // NOLINT
	   mass,		  // Mass of the particle
	   vx,			  // Velocity in x direction
	   vy,			  // Velocity in y direction
	   vz,			  // Velocity in z direction
	   birth_time,		  // Time when particle becomes active
	   death_time,		  // Time when particle becomes inactive
	   luminosity		  // Base luminosity component (expanded to luminosity_0, luminosity_1, ... in I/O)
);

// Backward compatibility aliases for existing code
constexpr int CICRadParticleMassIdx = static_cast<int>(CICRadParticleRealIdx::mass);
constexpr int CICRadParticleVxIdx = static_cast<int>(CICRadParticleRealIdx::vx);
constexpr int CICRadParticleVyIdx = static_cast<int>(CICRadParticleRealIdx::vy);
constexpr int CICRadParticleVzIdx = static_cast<int>(CICRadParticleRealIdx::vz);
constexpr int CICRadParticleBirthTimeIdx = static_cast<int>(CICRadParticleRealIdx::birth_time);
constexpr int CICRadParticleDeathTimeIdx = static_cast<int>(CICRadParticleRealIdx::death_time);
constexpr int CICRadParticleLumIdx = static_cast<int>(CICRadParticleRealIdx::luminosity); // Base index for luminosity components

// Number of real components for CICRad_particles, mass + 3 velocity components + birth time + death time + radiation groups
template <typename problem_t>
constexpr int CICRadParticleRealComps = []() constexpr {
	if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || Physics_Traits<problem_t>::is_radiation_enabled) {
		return 6 + Physics_Traits<problem_t>::nGroups; // mass, vx, vy, vz, birth_time, death_time, lum[nGroups]
	} else {
		return 6; // mass, vx, vy, vz, birth_time, death_time
	}
}();

// Type definitions for CICRad_particles container and iterator
template <typename problem_t> using CICRadParticleContainer = amrex::AmrParticleContainer<CICRadParticleRealComps<problem_t>>;
template <typename problem_t> using CICRadParticleIterator = amrex::ParIter<CICRadParticleRealComps<problem_t>>;

//-------------------- Stellar evolution stage enum --------------------

// Enum for particle evolution stages. This is designed to be shared among several particle types. However, not all particle types will use all stages.
// - HighMassNonExploding: high-mass stars (> 9 Msun) that will not explode as supernovae in the end of their lifetime
// - SNProgenitor: singular high-mass stars (> 9 Msun) that will explode as supernovae in the end of their lifetime
// - SNRemnant: Supernova remnant stage
// - LowMassComposite: composite of low-mass stars
// - Removed: marked for removal
enum class StellarEvolutionStage { HighMassNonExploding, SNProgenitor, SNRemnant, LowMassComposite, Removed };

//-------------------- Stellar population particles --------------------

// Indices for StochasticStellarPop_particles using AMREX_ENUM for automatic string conversion
AMREX_ENUM(StochasticStellarPopParticleRealIdx, // NOLINT
	   mass,				// Mass of the particle
	   vx,					// Velocity in x direction
	   vy,					// Velocity in y direction
	   vz,					// Velocity in z direction
	   birth_time,				// Time when particle becomes active
	   death_time,				// Time when particle becomes inactive
	   birth_x,				// Birth position x
	   birth_y,				// Birth position y
	   birth_z,				// Birth position z
	   death_x,				// Death position x
	   death_y,				// Death position y
	   death_z,				// Death position z
	   death_density,			// Density at death
	   mass_at_birth,			// Particle mass at birth
	   luminosity				// Base luminosity component (expanded to luminosity_0, luminosity_1, ... in I/O)
);

// Integer component indices using AMREX_ENUM
AMREX_ENUM(StochasticStellarPopParticleIntIdx, // NOLINT
	   evolution_stage		       // Evolution stage of the particle
);

// Backward compatibility aliases for existing code
constexpr int StochasticStellarPopParticleMassIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::mass);
constexpr int StochasticStellarPopParticleVxIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::vx);
constexpr int StochasticStellarPopParticleVyIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::vy);
constexpr int StochasticStellarPopParticleVzIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::vz);
constexpr int StochasticStellarPopParticleBirthTimeIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::birth_time);
constexpr int StochasticStellarPopParticleDeathTimeIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::death_time);
constexpr int StochasticStellarPopParticleBirthPosXIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::birth_x);
constexpr int StochasticStellarPopParticleBirthPosYIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::birth_y);
constexpr int StochasticStellarPopParticleBirthPosZIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::birth_z);
constexpr int StochasticStellarPopParticleDeathPosXIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::death_x);
constexpr int StochasticStellarPopParticleDeathPosYIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::death_y);
constexpr int StochasticStellarPopParticleDeathPosZIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::death_z);
constexpr int StochasticStellarPopParticleDeathDensityIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::death_density);
constexpr int StochasticStellarPopParticleMassAtBirthIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::mass_at_birth);
constexpr int StochasticStellarPopParticleLumIdx = static_cast<int>(StochasticStellarPopParticleRealIdx::luminosity); // Base index for luminosity components
constexpr int StochasticStellarPopParticleStageIdx = static_cast<int>(StochasticStellarPopParticleIntIdx::evolution_stage);

template <typename problem_t> constexpr auto StochasticStellarPopParticleChemistryBlockCapacity() -> int
{
	return Particle_Traits<problem_t>::enable_chemical_feedback ? Physics_Traits<problem_t>::numPassiveScalars : 0;
}

template <typename problem_t> constexpr auto StochasticStellarPopParticleChemistryBaseIdx() -> int
{
	if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || Physics_Traits<problem_t>::is_radiation_enabled) {
		return StochasticStellarPopParticleLumIdx + Physics_Traits<problem_t>::nGroups;
	} else {
		return StochasticStellarPopParticleLumIdx;
	}
}

template <typename problem_t> constexpr auto StochasticStellarPopParticleChemistryBlockBaseIdx(int blockIndex) -> int
{
	return StochasticStellarPopParticleChemistryBaseIdx<problem_t>() + blockIndex * StochasticStellarPopParticleChemistryBlockCapacity<problem_t>();
}

// Number of real components for StochasticStellarPop_particles, mass + 3 velocity components + times + positions + death density + luminosity
template <typename problem_t>
constexpr int StochasticStellarPopParticleRealComps =
    StochasticStellarPopParticleChemistryBaseIdx<problem_t>() +
    (ChemicalYieldLookup::max_tracked_channels + 1) * StochasticStellarPopParticleChemistryBlockCapacity<problem_t>();

// Number of integer components for StochasticStellarPop_particles
constexpr int StochasticStellarPopParticleIntComps = 1; // evolution stage

// Type definitions for StochasticStellarPop_particles container and iterator
template <typename problem_t>
using StochasticStellarPopParticleContainer =
    amrex::AmrParticleContainer<StochasticStellarPopParticleRealComps<problem_t>, StochasticStellarPopParticleIntComps>;
template <typename problem_t>
using StochasticStellarPopParticleIterator = amrex::ParIter<StochasticStellarPopParticleRealComps<problem_t>, StochasticStellarPopParticleIntComps>;

//-------------------- Test particles --------------------

// Indices for test particles (Test_particles) using AMREX_ENUM for automatic string conversion
// The enum values are short names that will appear directly in the Header file
AMREX_ENUM(TestParticleRealIdx, // NOLINT
	   mass,		// Mass of the particle
	   vx,			// Velocity in x direction
	   vy,			// Velocity in y direction
	   vz,			// Velocity in z direction
	   birth_time,		// Time when particle becomes active
	   death_time,		// Time when particle becomes inactive
	   luminosity		// Base luminosity component (expanded to luminosity_0, luminosity_1, ... in I/O)
);

// Integer component indices using AMREX_ENUM
AMREX_ENUM(TestParticleIntIdx, // NOLINT
	   evolution_stage     // Evolution stage of the particle
);

// Backward compatibility aliases for existing code
constexpr int TestParticleMassIdx = static_cast<int>(TestParticleRealIdx::mass);
constexpr int TestParticleVxIdx = static_cast<int>(TestParticleRealIdx::vx);
constexpr int TestParticleVyIdx = static_cast<int>(TestParticleRealIdx::vy);
constexpr int TestParticleVzIdx = static_cast<int>(TestParticleRealIdx::vz);
constexpr int TestParticleBirthTimeIdx = static_cast<int>(TestParticleRealIdx::birth_time);
constexpr int TestParticleDeathTimeIdx = static_cast<int>(TestParticleRealIdx::death_time);
constexpr int TestParticleLumIdx = static_cast<int>(TestParticleRealIdx::luminosity); // Base index for luminosity components
constexpr int TestParticleStageIdx = static_cast<int>(TestParticleIntIdx::evolution_stage);

// Number of real components for Test_particles
template <typename problem_t>
constexpr int TestParticleRealComps = []() constexpr {
	if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || Physics_Traits<problem_t>::is_radiation_enabled) {
		return 6 + Physics_Traits<problem_t>::nGroups; // mass, vx, vy, vz, birth_time, death_time, lum[nGroups]
	} else {
		return 6; // mass, vx, vy, vz, birth_time, death_time
	}
}();

// Number of integer components for Test_particles
constexpr int TestParticleIntComps = 1; // stellar evolution stage

// Type definitions for Test_particles container and iterator
template <typename problem_t> using TestParticleContainer = amrex::AmrParticleContainer<TestParticleRealComps<problem_t>, TestParticleIntComps>;
template <typename problem_t> using TestParticleIterator = amrex::ParIter<TestParticleRealComps<problem_t>, TestParticleIntComps>;

//-------------------- Sink particles --------------------

// Indices for Sink_particles using AMREX_ENUM for automatic string conversion
AMREX_ENUM(SinkParticleRealIdx, // NOLINT
	   mass,		// Mass of the particle
	   vx,			// Velocity in x direction
	   vy,			// Velocity in y direction
	   vz,			// Velocity in z direction
	   mdot,		// Current mass accretion rate
	   Lx,			// Angular momentum in x direction
	   Ly,			// Angular momentum in y direction
	   Lz			// Angular momentum in z direction
);

// Backward compatibility aliases for existing code
constexpr int SinkParticleMassIdx = static_cast<int>(SinkParticleRealIdx::mass);
constexpr int SinkParticleVxIdx = static_cast<int>(SinkParticleRealIdx::vx);
constexpr int SinkParticleVyIdx = static_cast<int>(SinkParticleRealIdx::vy);
constexpr int SinkParticleVzIdx = static_cast<int>(SinkParticleRealIdx::vz);
constexpr int SinkParticleMdotIdx = static_cast<int>(SinkParticleRealIdx::mdot);
constexpr int SinkParticleLxIdx = static_cast<int>(SinkParticleRealIdx::Lx);
constexpr int SinkParticleLyIdx = static_cast<int>(SinkParticleRealIdx::Ly);
constexpr int SinkParticleLzIdx = static_cast<int>(SinkParticleRealIdx::Lz);

// Number of real components for Sink_particles
constexpr int SinkParticleRealComps = 8; // mass, vx, vy, vz, mdot, Lx, Ly, Lz

// Type definitions for Sink_particles container and iterator
using SinkParticleContainer = amrex::AmrParticleContainer<SinkParticleRealComps>;
using SinkParticleIterator = amrex::ParIter<SinkParticleRealComps>;

//-------------------- Star particles --------------------
// The layout enum and index constants live in a standalone header so that stellar
// models can include them without pulling in the full particle type machinery.

#include "particles/star_particle_indices.H"

// Number of components = fixed scalars + nGroups luminosity slots + model extras.
template <typename problem_t>
constexpr int StarParticleRealComps = StarParticleFixedComps + Physics_Traits<problem_t>::nGroups + Particle_Traits<problem_t>::stellar_model::nExtraReal;
template <typename problem_t> constexpr int StarParticleIntComps = Particle_Traits<problem_t>::stellar_model::nExtraInt;

template <typename problem_t> using StarParticleContainer = amrex::AmrParticleContainer<StarParticleRealComps<problem_t>, StarParticleIntComps<problem_t>>;
template <typename problem_t> using StarParticleIterator = amrex::ParIter<StarParticleRealComps<problem_t>, StarParticleIntComps<problem_t>>;

//-------------------- Stationary event particles --------------------
// Ejecta mass and velocity describe the release. They do not gravitate or move the event.
AMREX_ENUM(StationaryEventParticleRealIdx, ejecta_mass, thermal_energy, vx, vy, vz, event_time); // NOLINT
AMREX_ENUM(StationaryEventParticleIntIdx, channel, event_id, source_id);			 // NOLINT

constexpr int StationaryEventParticleRealComps = static_cast<int>(StationaryEventParticleRealIdx::event_time) + 1;
constexpr int StationaryEventParticleIntComps = static_cast<int>(StationaryEventParticleIntIdx::source_id) + 1;
using StationaryEventParticleContainer = amrex::AmrParticleContainer<StationaryEventParticleRealComps, StationaryEventParticleIntComps>;

//-------------------- Component Names for I/O --------------------

// Helper function to generate component names from an enum type
// If expandLast is true, the last enum component is expanded with _0, _1, ... suffixes
// to fill up to nComps total components
template <typename EnumType, int nComps, bool expandLast> auto expandEnumNames() -> amrex::Vector<std::string>
{
	const std::vector<std::string> enum_names = amrex::getEnumNameStrings<EnumType>();
	const auto enum_size = static_cast<int>(enum_names.size());
	amrex::Vector<std::string> names;

	if constexpr (nComps <= 0) {
		return names;
	}

	if constexpr (!expandLast) {
		// No expansion - use enum names directly
		return {enum_names.begin(), enum_names.end()};
	}

	// Add all components except the last one
	for (int i = 0; i < enum_size - 1; ++i) {
		names.push_back(enum_names[i]);
	}

	// Expand the last component into name_0, name_1, ...
	const std::string &base_name = enum_names.back();
	const int nExtra = nComps - enum_size + 1;
	for (int i = 0; i < nExtra; ++i) {
		names.push_back(base_name + "_" + std::to_string(i));
	}

	return names;
}

// Unified template function to get real component names for any particle type
// Uses AMREX_ENUM's getEnumNameStrings() and expands the last component for particle types with luminosity
template <ParticleType particleType, typename problem_t> auto getParticleRealCompNames() -> amrex::Vector<std::string>
{
	if constexpr (particleType == ParticleType::Rad) {
		return expandEnumNames<RadParticleRealIdx, RadParticleRealComps<problem_t>, true>();
	} else if constexpr (particleType == ParticleType::CIC) {
		return expandEnumNames<CICParticleRealIdx, CICParticleRealComps, false>();
	} else if constexpr (particleType == ParticleType::CICRad) {
		return expandEnumNames<CICRadParticleRealIdx, CICRadParticleRealComps<problem_t>, true>();
	} else if constexpr (particleType == ParticleType::StochasticStellarPop) {
		amrex::Vector<std::string> names;
		const std::vector<std::string> enum_names = amrex::getEnumNameStrings<StochasticStellarPopParticleRealIdx>();
		for (int i = 0; i < static_cast<int>(enum_names.size()) - 1; ++i) {
			names.push_back(enum_names[i]);
		}
		if constexpr (Physics_Traits<problem_t>::is_hydro_enabled || Physics_Traits<problem_t>::is_radiation_enabled) {
			for (int g = 0; g < Physics_Traits<problem_t>::nGroups; ++g) {
				names.push_back(enum_names.back() + "_" + std::to_string(g));
			}
		}
		const auto &isotopes = chemicalTrackedIsotopeList();
		const auto isotope_count = static_cast<int>(isotopes.size());
		const auto isotopeName = [&](int idx) -> std::string {
			if (idx >= 0 && idx < isotope_count) {
				return isotopes[static_cast<std::size_t>(idx)];
			}
			return "unused_" + std::to_string(idx);
		};
		const std::array<std::string, ChemicalYieldLookup::max_tracked_channels> channel_names = {"SNII", "WR", "AGB"};
		// Birth-abundance names use total/channel blocks, e.g. chem_birth_total_C12 and chem_birth_SNII_C12.
		// Reserved slots use names such as chem_birth_total_unused_3; see docs/markdown/particles.md.
		for (int block = 0; block < ChemicalYieldLookup::max_tracked_channels + 1; ++block) {
			for (int n = 0; n < StochasticStellarPopParticleChemistryBlockCapacity<problem_t>(); ++n) {
				if (block == 0) {
					names.push_back("chem_birth_total_" + isotopeName(n));
				} else {
					names.push_back("chem_birth_" + channel_names[block - 1] + "_" + isotopeName(n));
				}
			}
		}
		// Include chemistry-history particle components added for tracked passive scalars.
		return names;
	} else if constexpr (particleType == ParticleType::Star) {
		using Model = typename Particle_Traits<problem_t>::stellar_model;
		auto names = expandEnumNames<StarParticleDataIdx, StarParticleFixedComps + Physics_Traits<problem_t>::nGroups, true>();
		names.insert(names.end(), Model::extraRealNames.begin(), Model::extraRealNames.end());
		return names;
	} else if constexpr (particleType == ParticleType::Sink) {
		return expandEnumNames<SinkParticleRealIdx, SinkParticleRealComps, false>();
	} else if constexpr (particleType == ParticleType::Test) {
		return expandEnumNames<TestParticleRealIdx, TestParticleRealComps<problem_t>, true>();
	} else if constexpr (particleType == ParticleType::StationaryEvent) {
		return expandEnumNames<StationaryEventParticleRealIdx, StationaryEventParticleRealComps, false>();
	} else {
		amrex::Abort("Unknown particle type");
		return {};
	}
}

// Unified template function to get integer component names for any particle type
template <ParticleType particleType, typename problem_t> auto getParticleIntCompNames() -> amrex::Vector<std::string>
{
	amrex::Vector<std::string> names;

	if constexpr (particleType == ParticleType::Rad) {	     // NOLINT
								     // No integer components
	} else if constexpr (particleType == ParticleType::CIC) {    // NOLINT
								     // No integer components
	} else if constexpr (particleType == ParticleType::CICRad) { // NOLINT
								     // No integer components
	} else if constexpr (particleType == ParticleType::Star) {
		using Model = typename Particle_Traits<problem_t>::stellar_model;
		names.insert(names.end(), Model::extraIntNames.begin(), Model::extraIntNames.end());
	} else if constexpr (particleType == ParticleType::StochasticStellarPop) {
		const std::vector<std::string> enum_names = amrex::getEnumNameStrings<StochasticStellarPopParticleIntIdx>();
		names = {enum_names.begin(), enum_names.end()};
	} else if constexpr (particleType == ParticleType::Sink) { // NOLINT
								   // No integer components
	} else if constexpr (particleType == ParticleType::Test) {
		const std::vector<std::string> enum_names = amrex::getEnumNameStrings<TestParticleIntIdx>();
		names = {enum_names.begin(), enum_names.end()};
	} else if constexpr (particleType == ParticleType::StationaryEvent) {
		return expandEnumNames<StationaryEventParticleIntIdx, StationaryEventParticleIntComps, false>();
	} else {
		amrex::Abort("Unknown particle type");
	}
	return names;
}

//-------------------- Units --------------------

// Units data for each particle type as powers of Mass, Length, Time, Temperature
inline auto get_units_data() -> const auto &
{
	static const auto units_data = std::map<ParticleType, std::vector<std::map<std::string, std::array<int, 4>>>>{
	    {ParticleType::Rad, {{{"birth_time", {0, 0, 1, 0}}, {"death_time", {0, 0, 1, 0}}, {"luminosity", {-1, 2, -3, 0}}}}},
	    {ParticleType::CIC, {{{"mass", {1, 0, 0, 0}}, {"vx", {0, 1, -1, 0}}, {"vy", {0, 1, -1, 0}}, {"vz", {0, 1, -1, 0}}}}},
	    {ParticleType::CICRad,
	     {{{"mass", {1, 0, 0, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"birth_time", {0, 0, 1, 0}},
	       {"death_time", {0, 0, 1, 0}},
	       {"luminosity", {-1, 2, -3, 0}}}}},
	    {ParticleType::StochasticStellarPop,
	     {{{"mass", {1, 0, 0, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"birth_time", {0, 0, 1, 0}},
	       {"death_time", {0, 0, 1, 0}},
	       {"birth_x", {0, 1, 0, 0}},
	       {"birth_y", {0, 1, 0, 0}},
	       {"birth_z", {0, 1, 0, 0}},
	       {"death_x", {0, 1, 0, 0}},
	       {"death_y", {0, 1, 0, 0}},
	       {"death_z", {0, 1, 0, 0}},
	       {"death_density", {1, -3, 0, 0}},
	       {"mass_at_birth", {1, 0, 0, 0}},
	       {"luminosity", {-1, 2, -3, 0}}}}},
	    {ParticleType::Star,
	     {{{"mass", {1, 0, 0, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"birth_time", {0, 0, 1, 0}},
	       {"death_time", {0, 0, 1, 0}},
	       {"mdot", {1, 0, -1, 0}},
	       {"radius", {0, 1, 0, 0}},
	       {"mdeut", {1, 0, 0, 0}},
	       {"n", {0, 0, 0, 0}},
	       {"luminosity", {-1, 2, -3, 0}}}}},
	    {ParticleType::Sink,
	     {{{"mass", {1, 0, 0, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"mdot", {1, 0, -1, 0}},
	       {"Lx", {1, 2, -1, 0}},
	       {"Ly", {1, 2, -1, 0}},
	       {"Lz", {1, 2, -1, 0}}}}},
	    {ParticleType::Test,
	     {{{"mass", {1, 0, 0, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"birth_time", {0, 0, 1, 0}},
	       {"death_time", {0, 0, 1, 0}},
	       {"luminosity", {-1, 2, -3, 0}}}}},
	    {ParticleType::StationaryEvent,
	     {{{"ejecta_mass", {1, 0, 0, 0}},
	       {"thermal_energy", {1, 2, -2, 0}},
	       {"vx", {0, 1, -1, 0}},
	       {"vy", {0, 1, -1, 0}},
	       {"vz", {0, 1, -1, 0}},
	       {"event_time", {0, 0, 1, 0}},
	       {"channel", {0, 0, 0, 0}},
	       {"event_id", {0, 0, 0, 0}},
	       {"source_id", {0, 0, 0, 0}}}}}};
	return units_data;
}

// Assumptions for any particle type:
// 1. For massive particles, velocity components start after mass
// 2. Birth time, if existing, is always followed by death time

// Global particle parameters
// The 'inline' keyword is used here to avoid multiple definition errors when this header
// is included in multiple source files. It ensures that all translation units that include
// this header will refer to the same instance of these variables, rather than creating
// their own copies.

// Disable SN feedback when a particle evolves from SNProgenitor to SNRemnant
inline bool disable_SN_feedback = false; // NOLINT

// Empirically motivated early feedback for StochasticStellarPop particles.
inline bool EMEF_enabled = false;				       // NOLINT
inline amrex::Real EMEF_p0_kmps = 377.0;			       // NOLINT [km/s]
inline amrex::Real EMEF_tFB_Myr = 3.3;				       // NOLINT [Myr]
inline amrex::Real EMEF_alpha = 1.0;				       // NOLINT
inline amrex::Real EMEF_max_velocity_kmps = 3000.0;		       // NOLINT [km/s]
inline amrex::Real EMEF_p0 = EMEF_p0_kmps * 1.0e5;		       // NOLINT [cm/s]
inline amrex::Real EMEF_tFB = EMEF_tFB_Myr * quokka::Myr_in_s;	       // NOLINT [s]
inline amrex::Real EMEF_max_velocity = EMEF_max_velocity_kmps * 1.0e5; // NOLINT [cm/s]

// Placeholder parameters for particles. Used in gravity_3d.cpp tests
inline amrex::Real particle_param1 = -1.0; // NOLINT
inline amrex::Real particle_param2 = -1.0; // NOLINT

inline amrex::Real particle_param3 = -1.0; // NOLINT
inline amrex::Real eps_ff = 0.01;	   // NOLINT

// Scheme for SN feedback
inline SNScheme SN_scheme = SNScheme::SN_thermal_or_thermal_momentum; // NOLINT

// When true, homogenize gas velocity before SN injection to ensure energy conservation.
// When false, do not homogenize gas velocity, causing an extra energy term whichis the cross product of the inhomogeneity and radial momentum.
inline bool SN_smooth_gas_velocity = true; // NOLINT

// Earliest absolute simulation time for new Sink formation (code time units).
inline amrex::Real sink_creation_start_time = 0.0; // NOLINT

// Sink particle accretion
inline bool sink_particle_use_uniform_kernel = false; // NOLINT. If true, use uniform accretion kernel in a (7 dx)^3 box
// Maximum allowed Alfv\'en speed after sink accretion in cm/s. A negative value disables the limiter.
inline amrex::Real sink_max_alfven_speed = -1.0; // NOLINT

// Verbosity for particle operations
inline int particle_verbose = 0; // NOLINT print particle logistics

// Disable particle drift
inline bool disable_particle_drift = false; // NOLINT

// Maximum velocity limit for stellar particles in cm/s (default: 1000 km/s)
inline amrex::Real stellar_velocity_limit = 1.0e8; // NOLINT

// Maximum mass for LowMassComposite particles. Default is set to max(), so no splitting is performed.
inline amrex::Real low_mass_composite_max_mass = std::numeric_limits<amrex::Real>::max(); // NOLINT

// Minimum initial mass [Msun] above which stars are sampled individually from the IMF. Stars below this
// mass are lumped into the LowMassComposite particle, which does not explode and does not radiate.
// Lowering it resolves more of the stellar population at the cost of more particles.
inline amrex::Real min_mass_individual_stars = 9.0; // NOLINT

// Derived from min_mass_individual_stars by integrating the Chabrier IMF. Both are recomputed in
// particleParmParse() whenever the threshold changes; they are never independent inputs.
//   imf_mass_fraction_individual: fraction of a stellar population's mass in individually sampled stars
//   imf_mean_mass_individual:     mean mass of one such star [g], which sets how many of them to draw
inline amrex::Real imf_mass_fraction_individual = quokka::ChabrierIMF::massFractionAbove(min_mass_individual_stars);	  // NOLINT
inline amrex::Real imf_mean_mass_individual = quokka::ChabrierIMF::meanMassAbove(min_mass_individual_stars) * C::M_solar; // NOLINT

inline int reproducibility_roundoff_redundancy = 20; // NOLINT; remove 20 bits from the significand

// Scalar yield per supernova (total amount, not density)
inline amrex::Real scalar_yield_per_SN = 1.0; // NOLINT

// Chemical feedback controls
inline bool enable_chemical_feedback = false; // NOLINT
inline bool enable_SNII_metal = true;	      // NOLINT
inline bool enable_WR_metal = true;	      // NOLINT
inline bool enable_AGB_metal = true;	      // NOLINT
inline bool store_channel_fields = true;      // NOLINT

inline int chemical_scalar_offset = 0; // NOLINT
inline int chemical_num_scalars = 1;   // NOLINT

inline amrex::Real snii_metal_yield_fraction = 0.1;   // NOLINT
inline amrex::Real wr_metal_yield_rate_per_mass = 0.; // NOLINT [1/s]
inline amrex::Real agb_metal_yield_rate_per_mass = 0; // NOLINT [1/s]

inline amrex::Real wr_age_start = 0.;  // NOLINT [s]
inline amrex::Real wr_age_end = 0.;    // NOLINT [s]
inline amrex::Real agb_age_start = 0.; // NOLINT [s]
inline amrex::Real agb_age_end = 0.;   // NOLINT [s]

inline bool use_table_driven_chemical_yield = true;	 // NOLINT
inline std::string chemical_yield_table_file = "yields"; // NOLINT
inline amrex::Real stellar_metallicity_fraction = 0.014; // NOLINT

// SN terminal momentum in units of M_sun * km/s (runtime-configurable). Default: canonical value from Kim & Ostriker 2015.
inline constexpr amrex::Real SN_p_term_Msunkmps_canonical = 2.8e5;    // [M_sun km/s]
inline amrex::Real SN_p_term_Msunkmps = SN_p_term_Msunkmps_canonical; // NOLINT

// Power-law index of the ambient-density dependence of the SN terminal momentum, p_snr = p_snr_0 * n_H^SN_p_term_exponent.
// Default: canonical value from Kim & Ostriker 2015.
inline amrex::Real SN_p_term_exponent = -0.17; // NOLINT

// Function to parse particle parameters from input file
// The 'inline' keyword allows this function to be defined in a header file without
// causing multiple definition errors when the header is included in multiple source files.
// It tells the linker that all instances of this function across different translation units
// should be treated as the same function. This is a common pattern for small utility
// functions defined in header files.
template <typename problem_t> inline void particleParmParse()
{
	// Parse particle parameters
	const amrex::ParmParse pp("particles");
	pp.query("disable_SN_feedback", disable_SN_feedback);
	pp.query("EMEF_enabled", EMEF_enabled);
	pp.query("EMEF_p0_kmps", EMEF_p0_kmps);
	pp.query("EMEF_tFB_Myr", EMEF_tFB_Myr);
	pp.query("EMEF_alpha", EMEF_alpha);
	pp.query("EMEF_max_velocity_kmps", EMEF_max_velocity_kmps);

	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(EMEF_p0_kmps) && EMEF_p0_kmps >= 0.0, "particles.EMEF_p0_kmps must be finite and non-negative.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(EMEF_tFB_Myr) && EMEF_tFB_Myr > 0.0, "particles.EMEF_tFB_Myr must be finite and positive.");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(EMEF_alpha) && EMEF_alpha >= 0.5 && EMEF_alpha <= 1.0,
					 "particles.EMEF_alpha must be finite and lie in [0.5, 1.0].");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(EMEF_max_velocity_kmps) && EMEF_max_velocity_kmps > 0.0,
					 "particles.EMEF_max_velocity_kmps must be finite and positive.");
	EMEF_p0 = EMEF_p0_kmps * 1.0e5;
	EMEF_tFB = EMEF_tFB_Myr * quokka::Myr_in_s;
	EMEF_max_velocity = EMEF_max_velocity_kmps * 1.0e5;
	pp.queryWithParser("sink_creation_start_time", sink_creation_start_time);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(sink_creation_start_time) && sink_creation_start_time >= 0.0,
					 "particles.sink_creation_start_time must be finite and non-negative.");
	pp.query("sink_particle_use_uniform_kernel", sink_particle_use_uniform_kernel);
	pp.query("sink_max_alfven_speed", sink_max_alfven_speed);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sink_max_alfven_speed != 0.0, "particles.sink_max_alfven_speed must be negative (disabled) or positive (cm/s).");

	// Handle SNScheme enum
	pp.query("SN_scheme", SN_scheme);

	// SN Galilean invariance option
	pp.query("SN_smooth_gas_velocity", SN_smooth_gas_velocity);

	// Stochastic SF parameters
	pp.query("eps_ff", eps_ff);

	// Handle integer verbose flag
	pp.query("verbose", particle_verbose);

	// Disable particle drift
	pp.query("disable_particle_drift", disable_particle_drift);

	// Stellar velocity limit parameter
	pp.query("stellar_velocity_limit", stellar_velocity_limit);

	// Low-mass composite particle mass cap (split into multiple particles if exceeded)
	pp.query("low_mass_composite_max_mass", low_mass_composite_max_mass);

	// Threshold above which stars are sampled individually. The two IMF-derived quantities must be
	// recomputed together with it: pairing a mass fraction from one threshold with a mean mass from
	// another silently rescales the number of massive stars formed.
	pp.query("min_mass_individual_stars", min_mass_individual_stars);
	quokka::ChabrierIMF::validateAgainstReferenceValues();
	imf_mass_fraction_individual = quokka::ChabrierIMF::massFractionAbove(min_mass_individual_stars);
	imf_mean_mass_individual = quokka::ChabrierIMF::meanMassAbove(min_mass_individual_stars) * C::M_solar;

	// Roundoff factor for particles
	pp.query("reproducibility_roundoff_redundancy", reproducibility_roundoff_redundancy);

	// Scalar yield per supernova
	pp.query("scalar_yield_per_SN", scalar_yield_per_SN);

	pp.query("enable_chemical_feedback", enable_chemical_feedback);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!enable_chemical_feedback || Particle_Traits<problem_t>::enable_chemical_feedback,
					 "Chemical feedback requires Particle_Traits<problem_t>::enable_chemical_feedback = true at compile time.");
	pp.query("enable_SNII_metal", enable_SNII_metal);
	pp.query("enable_WR_metal", enable_WR_metal);
	pp.query("enable_AGB_metal", enable_AGB_metal);
	pp.query("store_channel_fields", store_channel_fields);
	pp.query("chemical_scalar_offset", chemical_scalar_offset);
	pp.query("chemical_num_scalars", chemical_num_scalars);
	pp.query("snii_metal_yield_fraction", snii_metal_yield_fraction);
	pp.query("wr_metal_yield_rate_per_mass", wr_metal_yield_rate_per_mass);
	pp.query("agb_metal_yield_rate_per_mass", agb_metal_yield_rate_per_mass);
	pp.query("wr_age_start", wr_age_start);
	pp.query("wr_age_end", wr_age_end);
	pp.query("agb_age_start", agb_age_start);
	pp.query("agb_age_end", agb_age_end);
	pp.query("use_table_driven_chemical_yield", use_table_driven_chemical_yield);
	pp.query("chemical_yield_table_file", chemical_yield_table_file);
	amrex::Vector<std::string> tracked_isotopes(chemical_tracked_isotope_list.begin(), chemical_tracked_isotope_list.end());
	amrex::Vector<std::string> tracked_channels(chemical_tracked_channel_list.begin(), chemical_tracked_channel_list.end());
	pp.queryarr("chemical_tracked_isotopes", tracked_isotopes);
	pp.queryarr("chemical_tracked_channels", tracked_channels);
	chemical_tracked_isotope_list.assign(tracked_isotopes.begin(), tracked_isotopes.end());
	chemical_tracked_channel_list.assign(tracked_channels.begin(), tracked_channels.end());
	if (chemical_num_scalars <= 1) {
		chemical_num_scalars = static_cast<int>(chemical_tracked_isotope_list.size());
	}
	pp.query("stellar_metallicity_fraction", stellar_metallicity_fraction);

	if (enable_chemical_feedback && use_table_driven_chemical_yield) {
		const bool loaded = ChemicalYieldLookup::loadTable(chemical_yield_table_file, chemical_tracked_isotope_list, chemical_tracked_channel_list);
		if (!loaded) {
			amrex::Print() << "WARNING: failed to load chemical yield table '" << chemical_yield_table_file
				       << "'. Falling back to parameterized yields.\n";
		}
	}

	// SN terminal momentum (overrides canonical value if set)
	pp.query("SN_p_term_Msunkmps", SN_p_term_Msunkmps);

	// SN terminal momentum density scaling exponent (overrides canonical value if set)
	pp.query("SN_p_term_exponent", SN_p_term_exponent);

	// Placeholder parameters for particles
	pp.query("param1", particle_param1);
	pp.query("param2", particle_param2);
}

} // namespace quokka

#endif // PARTICLE_TYPES_HPP_
