// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef PARTICLE_RADIATION_HPP_
#define PARTICLE_RADIATION_HPP_

#include "AMReX_Extension.H"
#include "particle_types.hpp"
#include "util/DataTable.hpp"
#include "util/fundamental_constants.hpp"

namespace quokka
{

constexpr amrex::Real seconds_per_year = 3.15576e+07;

// GPU-friendly const table access for luminosity tables
// Nout should match nGroups in the problem
template <int Nout = 1, quokka::OutOfBounds oob_policy = quokka::OutOfBounds::clamp> struct LuminosityGpuConstTables {
	quokka::DataTableGpuConst<2, Nout, oob_policy> luminosity; // 2D table: (age, mass) -> luminosity per group
	amrex::Real min_mass_Msun = 0.0;			   // lowest tabulated mass; stars below it get zero luminosity
};

// Host-side luminosity table storage
template <int Nout = 1, quokka::OutOfBounds oob_policy = quokka::OutOfBounds::clamp> class LuminosityTables
{
      public:
	quokka::DataTable<2, Nout, oob_policy> luminosity; // 2D table: (age, mass) -> luminosity per group

	[[nodiscard]] auto const_tables() const -> LuminosityGpuConstTables<Nout, oob_policy>
	{
		LuminosityGpuConstTables<Nout, oob_policy> tables{luminosity.const_tables(), luminosity.coord_xlo()[1]};
		return tables;
	}

	[[nodiscard]] auto is_initialized() const -> bool { return luminosity.is_initialized(); }
};

// Static pointer to the current simulation's luminosity tables (set during initialization)
// Default to single output (Nout=1) and clamp out-of-bounds for backward compatibility
template <int Nout = 1, quokka::OutOfBounds oob_policy = quokka::OutOfBounds::clamp>
inline LuminosityTables<Nout, oob_policy> *g_luminosity_tables_ptr = nullptr; // NOLINT

// GPU-accessible copy of the luminosity tables, set by the host before each update.
// updateLuminosity reads this directly so that gpu_tables don't need to be threaded
// through applyUpdate / updateProperties.
template <int Nout = 1, quokka::OutOfBounds oob_policy = quokka::OutOfBounds::clamp>
#ifdef AMREX_USE_LOOM								// no managed globals; kernels must not read this
inline LuminosityGpuConstTables<Nout, oob_policy> g_device_luminosity_tables{}; // NOLINT
#else
AMREX_GPU_MANAGED inline LuminosityGpuConstTables<Nout, oob_policy> g_device_luminosity_tables{}; // NOLINT
#endif

// Class to handle luminosity updates for stellar particles.
// Tables are accessed via g_device_luminosity_tables<Nout> (set by host before the GPU launch).
class LuminosityUpdate
{
      public:
	template <typename problem_t, typename ParticleType, int Nout, quokka::OutOfBounds oob_policy = quokka::OutOfBounds::clamp>
	AMREX_GPU_DEVICE AMREX_FORCE_INLINE static void updateLuminosity(ParticleType &p, amrex::Real current_time) noexcept
	{
		constexpr int nGroups = Physics_Traits<problem_t>::nGroups;
		static_assert(nGroups == Nout, "Number of groups must match table outputs");

		// Use table interpolation: (age, mass) -> luminosity per group
		const int mass_idx = StochasticStellarPopParticleMassIdx;
		const int birth_time_idx = StochasticStellarPopParticleBirthTimeIdx;
		const int lum_idx = StochasticStellarPopParticleLumIdx;

		// Only individually sampled stars radiate. A LowMassComposite particle stands for the whole
		// sub-threshold population of a cell and carries ~1e5-1e6 Msun, which is far off the top of the
		// table's mass axis; with the clamp policy it would otherwise be assigned the luminosity of a
		// single star at the maximum tabulated mass. Its luminosity is zeroed in every group instead.
		const bool is_low_mass_composite = p.idata(StochasticStellarPopParticleStageIdx) == static_cast<int>(StellarEvolutionStage::LowMassComposite);
		if (is_low_mass_composite) {
			if (lum_idx + nGroups <= ParticleType::NReal) {
				for (int g = 0; g < nGroups; ++g) {
					p.rdata(lum_idx + g) = 0.0;
				}
			}
			return;
		}
		const amrex::Real age_in_seconds = current_time - p.rdata(birth_time_idx);
		const amrex::Real mass = p.rdata(mass_idx);

		const amrex::Real mass_in_solar_masses = mass / C::M_solar;

		// Stars below the lowest tabulated mass get zero luminosity rather than the clamped luminosity of
		// the lowest tabulated star, which would overestimate it badly since L rises steeply with mass
		// there. This matches slug, which also assigns zero luminosity to stars below its lowest track.
		if (mass_in_solar_masses < g_device_luminosity_tables<Nout, oob_policy>.min_mass_Msun) {
			if (lum_idx + nGroups <= ParticleType::NReal) {
				for (int g = 0; g < nGroups; ++g) {
					p.rdata(lum_idx + g) = 0.0;
				}
			}
			return;
		}

		amrex::Real age_in_years = age_in_seconds / seconds_per_year;
		age_in_years = std::max(age_in_years, 1.0e-30); // age = 0 is allowed
		// Table coordinates: (age, mass) as specified in CSV input_names
		std::array<amrex::Real, 2> const point = {age_in_years, mass_in_solar_masses};

		// Interpolate luminosity from table (returns array with nGroups elements)
		auto const luminosities = g_device_luminosity_tables<Nout, oob_policy>.luminosity.interpolate(point);

		// Update luminosity components (they are stored consecutively starting at lum_idx)
		if (lum_idx + nGroups <= ParticleType::NReal) {
			for (int g = 0; g < nGroups; ++g) {
				p.rdata(lum_idx + g) = luminosities[g];
			}
		}
	}
};

} // namespace quokka

#endif // PARTICLE_RADIATION_HPP_