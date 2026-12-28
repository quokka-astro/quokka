/// \file testCosmoFrozenA.cpp
/// \brief Frozen-a equivalence test: with H0 = 0 the comoving hydro at fixed a is the physical
/// hydro with t_phys = t / a on the same box. Two simulations (cosmology on / off) are evolved
/// to t_c = a * t_phys and t_phys and compared cell by cell. a = 1 must match bitwise (identity test).

#include <algorithm>
#include <cmath>
#include <format>

#include "AMReX_MultiFab.H"
#include "QuokkaSimulation.hpp"
#include "hydro/hydro_system.hpp"
#include "physics_info.hpp"

struct FrozenComoving {};
struct FrozenPhysical {};

template <> struct quokka::EOS_Traits<FrozenComoving> {
	static constexpr amrex::Real gamma = 5.0 / 3.0;
	static constexpr amrex::Real mean_molecular_weight = C::m_u;
};

template <> struct quokka::EOS_Traits<FrozenPhysical> {
	static constexpr amrex::Real gamma = 5.0 / 3.0;
	static constexpr amrex::Real mean_molecular_weight = C::m_u;
};

template <> struct Physics_Traits<FrozenComoving> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_cosmology_enabled = true; // H0 and a_init from the input (cosmology.*)
};

template <> struct Physics_Traits<FrozenPhysical> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
};

/// Initial state: uniform gas, Gaussian overpressure at the box centre, uniform bulk velocity.
struct FrozenIC {
	amrex::Real rho = 1.0;
	amrex::Real P = 1.0;
	amrex::Real dP = 9.0;	  // peak overpressure / P
	amrex::Real sigma = 0.05; // Gaussian width (box units)
	amrex::Real vx = 0.6;	  // different on each axis: a per-direction error shows up
	amrex::Real vy = 0.4;
	amrex::Real vz = 0.2;
};

auto readIC() -> FrozenIC
{
	FrozenIC ic{};
	amrex::ParmParse const pp("problem");
	pp.query("rho0", ic.rho);
	pp.query("P0", ic.P);
	pp.query("dP", ic.dP);
	pp.query("sigma", ic.sigma);
	pp.query("vx0", ic.vx);
	pp.query("vy0", ic.vy);
	pp.query("vz0", ic.vz);
	return ic;
}

// Template function to fill the ICs: specialized for the comoving and physical setInitialConditionsOnGrid specialization
template <typename problem_t> void FillFrozenIC(quokka::grid const &grid_elem)
{

	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<amrex::Real> &state_cc = grid_elem.array_;
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = grid_elem.dx_;		 // cell dimensions (dx, dy, dz)
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = grid_elem.prob_lo_; // low left physical coordinates
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = grid_elem.prob_hi_; // top right physical coordinates

	// Gas physics
	const FrozenIC ic = readIC();

	amrex::Real const rho = ic.rho;
	amrex::Real const px = ic.rho * ic.vx;
	amrex::Real const py = ic.rho * ic.vy;
	amrex::Real const pz = ic.rho * ic.vz;
	amrex::Real const P0 = ic.P;
	amrex::Real const dP = ic.dP;
	amrex::Real const sigma = ic.sigma;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> void {
		// Distance of each cell from the center of the domain: (x - x_c), (y - y_c), (z - z_c)
		const amrex::Real x = prob_lo[0] + (i + static_cast<amrex::Real>(0.5)) * dx[0] - static_cast<amrex::Real>(0.5) * (prob_lo[0] + prob_hi[0]);
		const amrex::Real y = prob_lo[1] + (j + static_cast<amrex::Real>(0.5)) * dx[1] - static_cast<amrex::Real>(0.5) * (prob_lo[1] + prob_hi[1]);
		const amrex::Real z = prob_lo[2] + (k + static_cast<amrex::Real>(0.5)) * dx[2] - static_cast<amrex::Real>(0.5) * (prob_lo[2] + prob_hi[2]);
		const amrex::Real r2 = x * x + y * y + z * z; // squared distance from the center

		amrex::Real const P_profile = P0 * (1.0 + dP * std::exp(-r2 / (2.0 * sigma * sigma)));
		amrex::Real const Eint_profile = quokka::EOS<problem_t>::ComputeEintFromPres(rho, P_profile);
		amrex::Real const Ekin_profile = 0.5 * (px * px + py * py + pz * pz) / rho;

		state_cc(i, j, k, HydroSystem<problem_t>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<problem_t>::x1Momentum_index) = px;
		state_cc(i, j, k, HydroSystem<problem_t>::x2Momentum_index) = py;
		state_cc(i, j, k, HydroSystem<problem_t>::x3Momentum_index) = pz;
		state_cc(i, j, k, HydroSystem<problem_t>::internalEnergy_index) = Eint_profile;
		state_cc(i, j, k, HydroSystem<problem_t>::energy_index) = Eint_profile + Ekin_profile;
	});
}

// Specialization of the template function for the ICs
template <> void QuokkaSimulation<FrozenComoving>::setInitialConditionsOnGrid(quokka::grid const &grid_elem) { FillFrozenIC<FrozenComoving>(grid_elem); }
template <> void QuokkaSimulation<FrozenPhysical>::setInitialConditionsOnGrid(quokka::grid const &grid_elem) { FillFrozenIC<FrozenPhysical>(grid_elem); }

// Distinct plotfile prefixes: called after the input is read and before the first plotfile
template <> void QuokkaSimulation<FrozenComoving>::preCalculateInitialConditions() { plot_file = "plt_comoving_"; }
template <> void QuokkaSimulation<FrozenPhysical>::preCalculateInitialConditions() { plot_file = "plt_physical_"; }

auto problem_main() -> int
{

	// Number of component of the state (must be equal for both the simulation set up)
	static_assert(Physics_Indices<FrozenComoving>::nvarTotal_cc == Physics_Indices<FrozenPhysical>::nvarTotal_cc);
	const int ncomp = Physics_Indices<FrozenComoving>::nvarTotal_cc; // for the difference MultiFab of the test

	amrex::Real t_phys = 0.15;
	amrex::ParmParse const pp("problem");
	pp.query("t_phys", t_phys);

	int negative_control = 0; // 1: forget the factor a in the comoving time on purpose, the two runs have different times: the test must see it
	pp.query("negative_control", negative_control);

	// comoving run: H0 = 0, a frozen at a_init; t_c = a * t_phys
	QuokkaSimulation<FrozenComoving> sim_c;
	sim_c.readParameters();
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sim_c.cosmologyParams_.H0 == 0.0, "CosmoFrozenA needs cosmology.hubble_constant = 0.");
	const amrex::Real a = sim_c.scaleFactorTable_.ScaleFactorAt(0.0); // node 0 of the table: a_init exactly
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(negative_control == 0 || a != 1.0, "negative_control needs a != 1: with a = 1 there is no factor to forget.");
	sim_c.stopTime_ = (negative_control == 1) ? t_phys : a * t_phys;
	sim_c.checkpointInterval_ = -1; // switch off checkpoints, no overwriting between comoving and physical run

	// physical run on the same box: t_phys
	QuokkaSimulation<FrozenPhysical> sim_p;
	sim_p.readParameters();
	sim_p.stopTime_ = t_phys;
	sim_p.checkpointInterval_ = -1; // avoid overwriting

	// Print of the parameters
	const FrozenIC ic = readIC();
	const amrex::Real cs = std::sqrt(quokka::EOS_Traits<FrozenComoving>::gamma * ic.P / ic.rho);
	const amrex::Real v = std::sqrt(ic.vx * ic.vx + ic.vy * ic.vy + ic.vz * ic.vz);
	amrex::Print() << "\n=== CosmoFrozenA setup ===\n"
		       << std::format("  a = {:g}   t_comoving = {:g}   t_physical = {:g}\n", a, sim_c.stopTime_, sim_p.stopTime_)
		       << std::format("  rho = {:g}   P = {:g}   dP/P = {:g}   sigma = {:g}\n", ic.rho, ic.P, ic.dP, ic.sigma)
		       << std::format("  v = ({:g}, {:g}, {:g})   c_s = {:.4f}   Mach = {:.3f}\n\n", ic.vx, ic.vy, ic.vz, cs, v / cs);

	sim_c.setInitialConditions();
	sim_c.evolve();
	sim_p.setInitialConditions();
	sim_p.evolve();

	// Allocate the MultiFab diff: box distribution across MPI ranks from sim_c, no ghost cells (no derivatives, only cell by cell difference)
	amrex::MultiFab diff(sim_c.boxArray(0), sim_c.DistributionMap(0), ncomp, 0);
	// Parallel copy on the diff MultiFab: sim_c and sim_p can have different box distribution BoxArray or DistributionMapping -> automatically aligned
	diff.ParallelCopy(sim_p.state_new_cc_[0], 0, 0, ncomp);
	// diff = diff - sim_c.state_new_cc_[0] = physical - comoving, on the comoving layout
	amrex::MultiFab::Subtract(diff, sim_c.state_new_cc_[0], 0, 0, ncomp, 0);

	// norm0: infinite norm -> absolute maximum over all the domain
	amrex::Real err_max = 0.0;
	amrex::Print() << std::format("\nFrozen-a test: a = {:.17g}, t_c = {:.17g}, t_phys = {:.17g}\n", a, sim_c.tNew_[0], sim_p.tNew_[0]);
	for (int n = 0; n < ncomp; ++n) {
		const amrex::Real ref = sim_p.state_new_cc_[0].norm0(n); // collective: every rank calls it
		const amrex::Real err =
		    (ref > 0.0) ? diff.norm0(n) / ref : diff.norm0(n); // if the physical component of the cell is 0, absolute error, no relative
		err_max = std::max(err_max, err);		       // max for the worst error over all the components
		amrex::Print() << std::format("  {:<18}: max|phys - comoving| / max|phys| = {:.3e}\n", sim_c.componentNames_cc_[n], err);
	}

	// Final check
	const amrex::Real tol = 1.0e-10;
	amrex::Print() << std::format("Tolerance (not for negative control): {:.2e}\n", tol);
	bool passed = (a == 1.0 || a == 0.5) ? (err_max == 0.0) : (err_max < tol); // a = 1 and a = 0.5: expected identity, bitwise
	if (negative_control == 1) {
		const amrex::Real min_err = 1.0e4 * tol; // detection threshold: well above roundoff, well below the expected O(0.1) error
		passed = (err_max > min_err);		 // the wrong time must be detected
		amrex::Print() << std::format("NEGATIVE CONTROL: a large error is expected (err_max must exceed {:.2e})\n", min_err);
	}
	amrex::Print() << (passed ? "CosmoFrozenA Test: PASSED\n" : "CosmoFrozenA Test: FAILED\n");
	return passed ? 0 : 1;
}