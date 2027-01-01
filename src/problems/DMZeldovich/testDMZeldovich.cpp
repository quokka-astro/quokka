/// \file testDMZeldovich.cpp
/// \brief Zel'dovich pancake (Zel'dovich 1970) with dark matter only (EdS, single level)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <format>
#include <utility>

#include "AMReX_GpuQualifiers.H"
#include "AMReX_INT.H"
#include "AMReX_Loop.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "AMReX_ParticleReduce.H"

#include "AMReX_REAL.H"
#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "particles/particle_types.hpp"
#include "physics_info.hpp"

struct DMZeldovich {};

// the gas is negligible and not advected: isothermal, so that no temperature or pressure is ever needed
template <> struct quokka::EOS_Traits<DMZeldovich> {
	static constexpr amrex::Real gamma = 1.0;
	static constexpr amrex::Real cs_isothermal = 1.0e5; // cm/s, never used
	static constexpr amrex::Real mean_molecular_weight = C::m_u;
};

template <> struct Physics_Traits<DMZeldovich> : DefaultPhysicsTraits {
    static constexpr bool is_cosmology_enabled = true;
    static constexpr bool is_self_gravity_enabled = true;   
};

template <> struct Particle_Traits<DMZeldovich> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC;
};

/// Plane wave in an EdS universe, exact until the caustic at 1 + z = onePlusZc
struct ZeldovichWave {
	amrex::Real k;	       ///< comoving wavenumber [1/cm]
	amrex::Real xc;	       ///< pancake mid-plane [cm]
	amrex::Real onePlusZc; ///< 1 + collapse redshift = 1 / collapse scale factor

	/// Comoving displacement x - q; the peculiar velocity is a H times this
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto Displacement(amrex::Real q, amrex::Real a) const -> amrex::Real
	{
		return -a * onePlusZc * std::sin(k * (q - xc)) / k;
	}

	// Maximum displacement of the perturbation at scale factor a: normalize the error of particles with the maximum amplitude of the wave
	[[nodiscard]] AMREX_GPU_HOST_DEVICE auto Amplitude(amrex::Real a) const -> amrex::Real
	{
		return a * onePlusZc / k; // a * (1 + z_coll) / k
	}
};

// Get the parameters of the wave directly from the box
auto readWave(amrex::Geometry const &geom) -> ZeldovichWave
{
	amrex::Real z_collapse = 1.0;
	amrex::ParmParse const pp("zeldovich");
	pp.query("z_collapse", z_collapse);

	const amrex::Real x_lo = geom.ProbLo(0);
	const amrex::Real x_hi = geom.ProbHi(0);
	return {.k = 2.0 * M_PI / (x_hi - x_lo), .xc = 0.5 * (x_lo + x_hi), .onePlusZc = 1.0 + z_collapse};
}

/// Comparing positions and velocities of the particles against the EdS analytical solution
/// Largest error in x and vx over all particles, relative to the amplitude of the exact solution at scale factor a
auto MaxErrors(quokka::CICParticleContainer const &particles, amrex::Geometry const &geom, amrex::Real a, amrex::Real H) -> std::array<amrex::Real, 2> {
	const ZeldovichWave wave = readWave(geom);
	const amrex::Box domain = geom.Domain();
	const auto dx = geom.CellSizeArray();
	const auto prob_lo = geom.ProbLoArray();
	
	// compute the error on position for each particle and keep the biggest on the MPI rank via ReduceMax
	amrex::Real err_x = amrex::ReduceMax(particles, [=] AMREX_GPU_HOST_DEVICE(quokka::CICParticleContainer::ParticleType const &p) -> amrex::Real
	{
		const amrex::Long cell = p.id() - 1; // from index to cell, -1 compensates the +1 in createInitialCICParticles
		const int i = domain.atOffset(cell)[0]; // from cell to index: inverse operation of domain.index(): i = n % Nx, j = (n / Nx) % Ny, k = n / (Nx*Ny)
		const amrex::Real q = prob_lo[0] + (i + 0.5) * dx[0]; // from cell index to initial position: center of the cell
		return std::abs(p.pos(0) - q - wave.Displacement(q, a));
	});

	// compute the error on velocity for each particle and keep the biggest on the MPI rank via ReduceMax
	amrex::Real err_v = amrex::ReduceMax(particles, [=] AMREX_GPU_HOST_DEVICE(quokka::CICParticleContainer::ParticleType const &p) -> amrex::Real
	{
		const amrex::Long cell = p.id() - 1;
		const int i = domain.atOffset(cell)[0];
		const amrex::Real q = prob_lo[0] + (i + 0.5) * dx[0];
		return std::abs(p.rdata(quokka::CICParticleVxIdx) - a * H * wave.Displacement(q, a));
	});

	// Global maximum across the ranks
	amrex::ParallelDescriptor::ReduceRealMax(err_x); // overwrite r with the global maximum
	amrex::ParallelDescriptor::ReduceRealMax(err_v);

	// return the error normalized by the maximum amplitude of the wave (both for position and velocity)
	const amrex::Real amplitude = wave.Amplitude(a);
	return {err_x / amplitude, err_v / (a * H * amplitude)};
}

template <> void QuokkaSimulation<DMZeldovich>::setInitialConditionsOnGrid(const quokka::grid &grid_elem) {
    const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<amrex::Real> &state_cc = grid_elem.array_;

    // the gas state is always allocated and must have rho > 0: keep it negligible
    const amrex::Real rho_gas = 1.0e-10 * comovingMeanDensity_;

    // Hydro not active: no transport but grid and simulation clock still require the gas
    amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        for (int n = 0; n < nvarTotal_cc_; ++n) {
            state_cc(i, j, k, n) = 0.0;
        }
        state_cc(i, j, k, HydroSystem<DMZeldovich>::density_index) = rho_gas;
    });
}

// One particle per cell, mass = rho * dV, displaced according to the perturbation along x
template <> void QuokkaSimulation<DMZeldovich>::createInitialCICParticles() {
    const int lev = 0;
	const ZeldovichWave wave = readWave(geom[lev]);
	const amrex::Box domain = geom[lev].Domain();
	const auto dx = geom[lev].CellSizeArray();
	const auto prob_lo = geom[lev].ProbLoArray();

    const amrex::Real a = scaleFactorTable_.ScaleFactorAt(0.0);
	const amrex::Real H = scaleFactorTable_.HubbleAt(0.0);
	const amrex::Real particle_mass = comovingMeanDensity_ * dx[0] * dx[1] * dx[2];

    for (amrex::MFIter mfi(state_new_cc_[lev]); mfi.isValid(); ++mfi) {
        auto &tile = CICParticles->GetParticles(lev)[std::make_pair(mfi.index(), mfi.LocalTileIndex())];

		// on the host: push_back is not thread safe
		amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
			const amrex::Real q = prob_lo[0] + (i + 0.5) * dx[0];
			const amrex::Real disp = wave.Displacement(q, a);

            quokka::CICParticleContainer::ParticleType p;
			// Id of the initial cell, x, y, z ordered assignement (n = i + Nx*j + Nx*Ny*k): the id stores the lattice cell, hence q.
            p.id() = domain.index(amrex::IntVect(i, j, k)) + 1; // +1 prevent index 0 (also NextID() in amrex starts with 1, reserving id=0 for invalid or to deleted particles)
            p.cpu() = amrex::ParallelDescriptor::MyProc();
			p.pos(0) = q + disp;
			p.pos(1) = prob_lo[1] + (j + 0.5) * dx[1];
			p.pos(2) = prob_lo[2] + (k + 0.5) * dx[2];
			p.rdata(quokka::CICParticleMassIdx) = particle_mass;
			p.rdata(quokka::CICParticleVxIdx) = a * H * disp;
			p.rdata(quokka::CICParticleVyIdx) = 0.0;
			p.rdata(quokka::CICParticleVzIdx) = 0.0;
			tile.push_back(p);
        });
    }
CICParticles->Redistribute(); // the displacement moved some particles to another box

const amrex::Long n_particles = CICParticles->TotalNumberOfParticles(); // collective: every rank calls it
const auto [err_x, err_v] = MaxErrors(*CICParticles, geom[lev], a, H);
const amrex::Real amplitude = wave.Amplitude(a);

amrex::Print() << std::format("DM particles: {}\n", n_particles)
		       << std::format("  amplitude: {:.6f} dx, {:.3f} km/s\n", amplitude / dx[0], a * H * amplitude / 1.0e5)
		       << std::format("  initial error: x {:.3e}, v {:.3e}\n", err_x, err_v);
}

// Called by evolve() after the last step: compare the particles with the exact solution at the time reached
template <> void QuokkaSimulation<DMZeldovich>::computeAfterEvolve(amrex::Vector<amrex::Real> &/*initSumCons*/) {
	int lev = 0;
	const amrex::Real a = scaleFactorTable_.ScaleFactorAt(tNew_[lev]);
	const amrex::Real H = scaleFactorTable_.HubbleAt(tNew_[lev]);
	const auto [err_x, err_v] = MaxErrors(*CICParticles, geom[lev], a, H);
	
	// errorNorm_ public member in QuokkaSimulation, so bring the result in problem_main()
	errorNorm_ = std::max(err_x, err_v); // max: save the worst error

	const amrex::Real amplitude = readWave(geom[lev]).Amplitude(a);
	const amrex::Real amplitude_dx = amplitude / geom[lev].CellSize(0); // in cells
	const amrex::Real v_amplitude = a * H * amplitude / 1.0e5; // km/s
	const amrex::Real gyr = 1.0e9 * 365.25 * 86400.0;	   // s
	amrex::Print() << std::format("\nDMZeldovich at a = {:.6f} (z = {:.4f}), {:.3f} Gyr after a_init\n", a, 1.0 / a - 1.0, tNew_[lev] / gyr)
		       << std::format("  {:<10}{:>16}{:>16}{:>12}\n", "", "amplitude", "max error", "relative")
		       << std::format("  {:<10}{:>13.3f} dx{:>13.3f} dx{:>12.3e}\n", "position", amplitude_dx, err_x * amplitude_dx, err_x)
		       << std::format("  {:<10}{:>11.3f} km/s{:>11.3f} km/s{:>12.3e}\n", "velocity", v_amplitude, err_v * v_amplitude, err_v);
}

auto problem_main() -> int {
    QuokkaSimulation<DMZeldovich> sim;

    const auto &cosmo = sim.cosmologyParams_;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cosmo.Omega_m == 1.0 && cosmo.Omega_r == 0.0 && cosmo.Omega_L == 0.0,
					 "DMZeldovich: the analytic solution needs an EdS universe.");

	// stop at a_final, before the caustic. EdS: t = 2 / (3 H0) * (a_final^(3/2) - a_init^(3/2)), with t = 0 at a_init
	amrex::Real a_final = 0.45; // before the caustic (a_coll = 0.5)
	amrex::ParmParse const pp("zeldovich");
	pp.query("a_final", a_final);

	const amrex::Real a_init = sim.scaleFactorTable_.ScaleFactorAt(0.0);
	sim.stopTime_ = 2.0 / (3.0 * cosmo.H0) * (std::pow(a_final, 1.5) - std::pow(a_init, 1.5));

    sim.setInitialConditions();
	sim.evolve();

	// verdict of the test
	const amrex::Real tol = 3.0e-2; // for 64^3: the error is set by the grid and scales as dx
	bool passed = sim.errorNorm_ < tol; // false also if errorNorm_ is NaN
	amrex::Print() << (passed ? "DMZeldovich Test: PASSED\n" : "DMZeldovich Test: FAILED\n");

    return passed ? 0 : 1;
}