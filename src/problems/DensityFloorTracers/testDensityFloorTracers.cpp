// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testDensityFloorTracers.cpp
/// \brief Check dilution of selected tracers when the density floor adds gas.

#include "hydro/hydro_system.hpp"

struct PreserveFractions {};
struct DiluteTracers {};

template <> struct Physics_Traits<PreserveFractions> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr int numMassScalars = 2;
	static constexpr int numPassiveScalars = 6;
};
template <> struct Physics_Traits<DiluteTracers> : Physics_Traits<PreserveFractions> {};

template <> struct quokka::EOS_Traits<PreserveFractions> {
	static constexpr double gamma = 5. / 3.;
	static constexpr double mean_molecular_weight = C::m_p;
};
template <> struct quokka::EOS_Traits<DiluteTracers> : quokka::EOS_Traits<PreserveFractions> {};

template <> struct DensityFloorTracers<DiluteTracers> {
	static constexpr int begin = 3;
	static constexpr int end = 5;
};

namespace
{
template <typename problem_t> void checkFloor(amrex::Real rho, amrex::Real expectedDensity, amrex::Real scale, amrex::Real tracerScale)
{
	using Hydro = HydroSystem<problem_t>;
	const amrex::Box domain(amrex::IntVect(0), amrex::IntVect(3));
	const amrex::RealBox bounds({AMREX_D_DECL(0., 0., 0.)}, {AMREX_D_DECL(1., 1., 1.)});
	const amrex::Geometry geom(domain, bounds, 0, {});
	amrex::BoxArray boxes(domain);
	boxes.maxSize(2);
	amrex::MultiFab state(boxes, amrex::DistributionMapping(boxes), Hydro::nvar_, 0);
	const std::array<amrex::MultiFab, AMREX_SPACEDIM> faces{};
	constexpr int s = Hydro::scalar0_index;
	state.setVal(0.);
	state.setVal(rho, Hydro::density_index, 1);
	state.setVal(1., Hydro::x1Momentum_index, 1);
	state.setVal(8., Hydro::energy_index, 2);
	state.setVal(rho / 4., s, 1);
	state.setVal(3. * rho / 4., s + 1, 1);
	state.setVal(0.125, s + 2, 4);

	const auto floor = [] AMREX_GPU_HOST_DEVICE(amrex::Real, amrex::Real, amrex::Real, amrex::Real base) { return base; };
	// Reapplying the same floor must not change any field.
	for (int pass = 0; pass < 2; ++pass) {
		Hydro::EnforceLimits(4., 0., 0., 0., state, faces, geom, floor);
		auto check = [&](int component, amrex::Real expected) {
			AMREX_ALWAYS_ASSERT(state.min(component) == expected && state.max(component) == expected);
		};
		check(Hydro::density_index, expectedDensity);
		check(Hydro::x1Momentum_index, 1.);
		check(Hydro::energy_index, 8.);
		check(Hydro::internalEnergy_index, 8.);
		check(s, scale * rho / 4.);
		check(s + 1, scale * 3. * rho / 4.);
		check(s + 2, scale * 0.125);
		check(s + 3, tracerScale * 0.125);
		check(s + 4, tracerScale * 0.125);
		check(s + 5, scale * 0.125);
	}
}
} // namespace

auto problem_main() -> int
{
	checkFloor<PreserveFractions>(1., 4., 4., 4.);
	checkFloor<DiluteTracers>(1., 4., 4., 1.);
	checkFloor<DiluteTracers>(4., 4., 1., 1.);
	checkFloor<DiluteTracers>(8., 8., 1., 1.);
	checkFloor<DiluteTracers>(0., 4., 0., 0.);
	checkFloor<DiluteTracers>(-1., 4., 0., 0.);
	return 0;
}
