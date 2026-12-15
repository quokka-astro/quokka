// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// Check the HLL energy current on both external faces and one internal face.

#include "AMReX_FArrayBox.H"
#include "AMReX_Geometry.H"
#include "AMReX_Gpu.H"
#include "main.hpp"
#include "physics_info.hpp"
#include "radiation/radiation_system.hpp"
#include "util/BC.hpp"
#include <array>
#include <cmath>

struct BoundaryProblem {};

template <> struct Physics_Traits<BoundaryProblem> : DefaultPhysicsTraits {
	static constexpr bool is_radiation_enabled = true;
	static constexpr int nGroups = 2;
	static constexpr UnitSystem unit_system = UnitSystem::CONSTANTS;
	static constexpr double c_light = 8.;
};

template <> struct RadSystem_Traits<BoundaryProblem> {
	static constexpr double c_hat_over_c = 0.25;
	static constexpr double Erad_floor = 0.;
	static constexpr int beta_order = 0;
	static constexpr OpacityModel opacity_model = OpacityModel::piecewise_constant_opacity;
	static constexpr amrex::GpuArray<double, 3> thermalRadBoundaries{0., 6., 13.6};
	static constexpr quokka::IsotropicRadiationBoundary<2> isotropicBoundary{{0., 1.}};
};

namespace
{
using Rad = RadSystem<BoundaryProblem>;

template <FluxDir DIR> void checkDirection()
{
	constexpr int dir = static_cast<int>(DIR);
	constexpr int tangential = (dir + 1) % 3;
	constexpr int offset = Rad::numRadVars_;
	constexpr int nvars = Rad::nvarHyperbolic_;
	constexpr double chat = Rad::c_hat_;
	const amrex::Box cells(amrex::IntVect(0), amrex::IntVect::TheDimensionVector(dir));
	const auto faces = amrex::surroundingNodes(cells, dir);
	amrex::Geometry geom(cells);
	amrex::FArrayBox state(amrex::grow(cells, 1), Rad::nvar_);
	amrex::FArrayBox prim(faces, nvars), flux(faces, nvars), diffusive(faces, nvars);
	const auto check = [&](double energy, double fn, double ft, double low, double high) {
		// Identical reconstructed states on both sides. Keep the cell data consistent for the first-order fallback at |f| = 1.
		prim.setVal<amrex::RunOn::Device>(0.);
		prim.setVal<amrex::RunOn::Device>(0.5, 0);
		prim.setVal<amrex::RunOn::Device>(energy, offset);
		prim.setVal<amrex::RunOn::Device>(fn, offset + 1 + dir);
		prim.setVal<amrex::RunOn::Device>(ft, offset + 1 + tangential);
		state.setVal<amrex::RunOn::Device>(0.);
		state.setVal<amrex::RunOn::Device>(energy, Rad::radEnergy_index + offset);
		state.setVal<amrex::RunOn::Device>(fn * Rad::c_light_ * energy, Rad::x1RadFlux_index + offset + dir);
		state.setVal<amrex::RunOn::Device>(ft * Rad::c_light_ * energy, Rad::x1RadFlux_index + offset + tangential);
		for (int g = 0; g < 2; ++g) {
			Rad::ComputeFluxes<DIR>(flux.array(), diffusive.array(), prim.const_array(), prim.const_array(), faces, state.const_array(), geom,
						false, {}, g, g + 1);
		}

		// The three face values for each component are contiguous in the FAB.
		std::array<double, 3 * nvars> result{};
		amrex::Gpu::copy(amrex::Gpu::deviceToHost, flux.dataPtr(), flux.dataPtr() + result.size(), result.begin());
		const std::array<double, 3> expected{low, energy * fn, high};
		for (int face = 0; face < 3; ++face) {
			AMREX_ALWAYS_ASSERT(result[face] == 0.); // group 0 has no imposed boundary
			AMREX_ALWAYS_ASSERT(std::abs(result[3 * offset + face] - chat * expected[face]) < 1.e-12);
			if (energy == 1. && fn == 0. && ft == 0.) {
				AMREX_ALWAYS_ASSERT(std::abs(result[3 * (offset + 1 + dir) + face] - chat * Rad::c_light_ / 3.) < 1.e-12);
			}
		}
	};
	check(1., 0., 0., 0., 0.);
	check(0.5, 0., 0., 0.125, -0.125);
	check(1., 0., 1., 0.25, -0.25); // grazing beam
	// For M1 beta_n = beta_t = 3/5 the outgoing hemisphere integrals are 25/7936 and 5145/7936.
	check(1., 20. / 31., 20. / 31., 0.25 - 25. / 7936., 5145. / 7936. - 0.25);
	check(2., 1., 0., 0.25, 1.75); // outgoing beam exceeds the range of an isotropic exterior state
	check(2., -1., 0., -1.75, -0.25);
	geom.setPeriodicity({AMREX_D_DECL(1, 1, 1)});
	check(0.5, 0., 0., 0., 0.);
}
} // namespace

auto problem_main() -> int
{
	AMREX_D_TERM(checkDirection<FluxDir::X1>();, checkDirection<FluxDir::X2>();, checkDirection<FluxDir::X3>();)
	return 0;
}
