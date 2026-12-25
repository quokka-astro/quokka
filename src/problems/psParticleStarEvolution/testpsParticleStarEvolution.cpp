/// \file testpsParticleStarEvolution.cpp
/// \brief Validates the creation and evolution of star particle using ORION2
/// starparticles module, accreting from a Plummer-like density profile.

#include "AMReX.H"
#include "AMReX_BLassert.H"
#include "AMReX_MultiFab.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"

#include "QuokkaSimulation.hpp"
#include "SimulationData.hpp"
#include "util/fundamental_constants.hpp"
#include "hydro/hydro_system.hpp"
#include "particles/deuterium_stellar_model.hpp"
#include "particles/particle_types.hpp"
#include "util/BC.hpp"
#include "gcem.hpp"

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

using amrex::Real;

struct ParticleStar {};

// Ambient medium (matches ParticleAccretion: cold, dense, isothermal)
constexpr double T0 = 10.0;	      // K
constexpr double mu = 2.33 * C::m_p;  // mean molecular weight
constexpr double gamma_ = 5. / 3.;
constexpr double CV = 1. / (gamma_ - 1.) / mu * C::k_B;
constexpr double cs = gcem::sqrt(gamma_ * C::k_B * T0 / mu);
constexpr double B0 = 10.0e-6;	      // negligible field so that cf ~ cs (beta >> 1)
double rho0 = 1.0e-8 * C::m_p; // NOLINT ambient density [g cm^-3], overridden by problem.rho0
// Radiation energy floor must be a compile-time constant, so it uses the default rho0.
constexpr double Erad_floor_ = 1.0e-30 * CV * (1.0e-8 * C::m_p) * T0;
constexpr double dt_ = 0.1 * quokka::seconds_per_year;
constexpr double chat_over_c = 1.0;
//AMREX_GPU_MANAGED double M0_in_Msun = 0.1; // NOLINT initial particle mass
//double t_end_over_t_b = 300.0;		   // NOLINT run length in Bondi times

using StellarModel = quokka::Orion2007StellarModel;

template <> struct Particle_Traits<ParticleStar> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::Star;
	using stellar_model = StellarModel;
};

template <> struct quokka::EOS_Traits<ParticleStar> {
  	static constexpr double gamma = gamma_;
	static constexpr double mean_molecular_weight = mu;
};

template <> struct HydroSystem_Traits<ParticleStar> {
	static constexpr bool reconstruct_eint = true;
};

template <> struct Physics_Traits<ParticleStar> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
  	static constexpr int numMassScalars = 0;		     // number of mass scalars
	static constexpr int numPassiveScalars = numMassScalars + 0; // number of passive scalars
  	static constexpr bool is_radiation_enabled = true;
	// face-centred
	static constexpr bool is_mhd_enabled = true;
	static constexpr int nGroups = 1; // number of radiation groups
	static constexpr UnitSystem unit_system = UnitSystem::CGS;
};

template <> struct RadSystem_Traits<ParticleStar> {
	static constexpr double c_hat_over_c = chat_over_c;
	static constexpr double Erad_floor = Erad_floor_;
	static constexpr int beta_order = 0;
	static constexpr double energy_unit = C::ev2erg; // set boundary unit to eV
	// Single group: FUV, 6 eV to 13.6 eV
	static constexpr amrex::GpuArray<double, Physics_Traits<ParticleStar>::nGroups + 1> radBoundaries{6.0, 13.6};
	static constexpr OpacityModel opacity_model = OpacityModel::single_group; // required when nGroups == 1
};

// Single-group opacity (the flux- and energy-mean opacities default to this one); nearly optically thin.
template <> AMREX_GPU_HOST_DEVICE auto RadSystem<ParticleStar>::ComputePlanckOpacity(const double /*rho*/, const double /*Tgas*/) -> amrex::Real
{
	return 1.0e-20;
}

constexpr int n_groups = Physics_Traits<ParticleStar>::nGroups;
constexpr int mdeut_idx = quokka::StarParticleFixedComps + n_groups; // first model extra
constexpr int n_poly_idx = mdeut_idx + 1;

template <> struct SimulationData<ParticleStar> {
	std::vector<Real> time;
	std::vector<Real> mass;
	std::vector<Real> mdot;
	std::vector<Real> radius;
	std::vector<Real> lum;
};

template <> void QuokkaSimulation<ParticleStar>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;
	const auto prob_lo = grid_elem.prob_lo_;      // LOCAL level
	const auto dx      = grid_elem.dx_;           // LOCAL level

	// Base-level cell size: used ONLY for physical constants
	const auto base_dx = geom[0].CellSizeArray();

	const double jeans_density = quokka::ParticleUtils::computeJeansDensity(cs, base_dx[0]);
	const double Emag = 0.5 * B0 * B0;

	const double rho_peak  = 14.9 * jeans_density;
	const double rho_floor = 0.5 * jeans_density;
	const double a_core    = 4.0 * base_dx[0];    // flat core = 2 BASE cells
	const double power     = 1.0;
	double xp1 = 0.0 - 2.0e18;
        double yp1 = 0.0 - 2.0e18;
	double zp1 = 0.0;
	double xp2 = 0.0 + 2.0e18;
        double yp2 = 0.0 - 2.0e18;
	double zp2 = 0.0;
	double xp3 = 0.0 - 2.0e18;
        double yp3 = 0.0 + 2.0e18;
	double zp3 = 0.0;
	double xp4 = 0.0 + 2.0e18;
        double yp4 = 0.0 + 2.0e18;
	double zp4 = 0.0;
	const double Erad0 = 7.5657e-15 * pow(T0,4);
	const double r_floor = a_core * std::sqrt(std::pow(rho_peak / rho_floor, 2.0 / power) - 1.0);

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		const double x = prob_lo[0] + (i * dx[0]);   // LOCAL dx
		const double y = prob_lo[1] + (j * dx[1]);
		const double z = prob_lo[2] + (k * dx[2]);

		const double dxp1 = x - xp1;
		const double dyp1 = y - yp1;
		const double dzp1 = z - zp1;
		const double dxp2 = x - xp2;
		const double dyp2 = y - yp2;
		const double dzp2 = z - zp2;
		const double dxp3 = x - xp3;
		const double dyp3 = y - yp3;
		const double dzp3 = z - zp3;
		const double dxp4 = x - xp4;
		const double dyp4 = y - yp4;
		const double dzp4 = z - zp4;
		const double r2_1  = dxp1 * dxp1 + dyp1 * dyp1 + dzp1 * dzp1;
		const double r2_2  = dxp2 * dxp2 + dyp2 * dyp2 + dzp2 * dzp2;
		const double r2_3  = dxp3 * dxp3 + dyp3 * dyp3 + dzp3 * dzp3;
		const double r2_4  = dxp4 * dxp4 + dyp4 * dyp4 + dzp4 * dzp4;

		double rho;
		double r2 = amrex::min(amrex::min(r2_1,r2_2),amrex::min(r2_3,r2_4));

		if (r2 <= r_floor * r_floor) {
			rho = rho_peak * std::pow(1.0 + r2 / (a_core * a_core), -power / 2.0);
		} else {
			rho = rho_floor;
		}

		const double rho_e = CV * T0 * rho;
		state_cc(i, j, k, RadSystem<ParticleStar>::radEnergy_index) = Erad0;
		state_cc(i, j, k, RadSystem<ParticleStar>::x1RadFlux_index) = 0;
		state_cc(i, j, k, RadSystem<ParticleStar>::x2RadFlux_index) = 0;
		state_cc(i, j, k, RadSystem<ParticleStar>::x3RadFlux_index) = 0;
		state_cc(i, j, k, HydroSystem<ParticleStar>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<ParticleStar>::x1Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<ParticleStar>::x2Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<ParticleStar>::x3Momentum_index) = 0.0;
		state_cc(i, j, k, HydroSystem<ParticleStar>::energy_index) = rho_e + Emag;
		state_cc(i, j, k, HydroSystem<ParticleStar>::internalEnergy_index) = rho_e;
	  });
}

template <> void QuokkaSimulation<ParticleStar>::setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem)
{
	const amrex::Array4<double> &state_fc = grid_elem.array_;
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const quokka::direction dir = grid_elem.dir_;
	const double B_val = (dir == quokka::direction::z) ? B0 : 0.0;

	amrex::ParallelFor(indexRange,
			   [=] AMREX_GPU_DEVICE(int i, int j, int k) { state_fc(i, j, k, Physics_Indices<ParticleStar>::mhdFirstIndex) = B_val; });
}

// Record the particle's (t, M, mdot, R, L) after every coarse step.
template <> void QuokkaSimulation<ParticleStar>::computeAfterTimestep()
{
	const int finest_level = finestLevel();
	const auto [real_data, int_data] = particleRegister_.getParticleDescriptor(quokka::ParticleType::Star)->getParticleDataAtLevel(finest_level);

	if (amrex::ParallelDescriptor::IOProcessor()) {
		constexpr int off = AMREX_SPACEDIM; // 3 position components precede rdata
		for (const auto &p : real_data) {
			userData_.time.push_back(tNew_[0]);
			userData_.mass.push_back(p[off + quokka::StarParticleMassIdx]);
			userData_.mdot.push_back(p[off + quokka::StarParticleMdotIdx]);
			userData_.radius.push_back(p[off + quokka::StarParticleRadiusIdx]);
			userData_.lum.push_back(p[off + quokka::StarParticleLumIdx]);
		}
	}
}

template <> void QuokkaSimulation<ParticleStar>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	// refine on Jeans length
	const int N_cells = 4; // inverse of the 'Jeans number' [Truelove et al. (1997)]
	//	const amrex::Real cs = quokka::EOS_Traits<ParticleStar>::cs_isothermal;
	const amrex::Real dx = geom[lev].CellSizeArray()[0];
	const amrex::Real G = Gconst_;

	auto const &state = state_new_cc_[lev].const_arrays();
	auto tag = tags.arrays();

	amrex::ParallelFor(tags, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		Real const rho = state[bx](i, j, k, HydroSystem<ParticleStar>::density_index);
		const amrex::Real l_Jeans = cs * std::sqrt(M_PI / (G * rho));

		if (l_Jeans < (N_cells * dx)) {
			tag[bx](i, j, k) = amrex::TagBox::SET;
		}
	});
}
						      
auto problem_main() -> int
{
        int status = 0;
	
	const amrex::ParmParse pp("problem");
	pp.query("rho0", rho0);

	QuokkaSimulation<ParticleStar> sim;
	sim.reconstructionOrder_ = 3;
	sim.cflNumber_ = 0.3;
	sim.tempFloor_ = 10.0;
       	sim.stopTime_ = 1.0e7 * quokka::yr_in_s;

	sim.setInitialConditions();
	sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::Star)->setForceFinestLevel(true);

	sim.evolve();
	
	return status;
}
