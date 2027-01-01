// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

/// \file testBinaryOrbitCIC.cpp
/// \brief Defines a test problem for a binary orbit.
///

#include "AMReX_BLassert.H"
#include "hydro/hydro_system.hpp"
#include "math/interpolate.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <utility>

#include "AMReX.H"
#include "AMReX_BC_TYPES.H"
#include "AMReX_DistributionMapping.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_MultiFab.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Print.H"
#include "util/BC.hpp"

#include "AMReX_REAL.H"
#include "QuokkaSimulation.hpp"

struct BinaryOrbit {};

static bool do_split_particles = false;	    // NOLINT
static int split_factor = 8;		    // NOLINT
static bool verify_particle_layout = false; // NOLINT

// Static mesh refinement: when finite, every cell with x >= refine_x_min is tagged for
// refinement, producing a planar coarse/fine boundary at x = refine_x_min. This is the
// geometry used by Zhu & Gnedin (2021) to expose gravitational self-force errors.
static double refine_x_min = std::numeric_limits<double>::quiet_NaN(); // NOLINT

// Self-force calibration only: an explicit axis-aligned refinement box. When any component of
// refine_box_lo/hi is finite, cells inside [refine_box_lo, refine_box_hi] are tagged instead
// of the x >= refine_x_min half-space. This exposes coarse/fine faces, edges and corners, and
// thin refined slabs, so that the locality and superposition assumptions behind the tabulated
// self-force kernel can be tested against the exact self-force.
static std::array<double, AMREX_SPACEDIM> refine_box_lo{AMREX_D_DECL(std::numeric_limits<double>::quiet_NaN(), // NOLINT
								     std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN())};
static std::array<double, AMREX_SPACEDIM> refine_box_hi{AMREX_D_DECL(std::numeric_limits<double>::quiet_NaN(), // NOLINT
								     std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN())};

// ASCII file holding the initial particle positions/velocities.
static std::string particles_file = "../inputs/BinaryOrbit_particles.txt"; // NOLINT

// When false, refinement does not follow the particles, so a refine_x_min-based tagging
// criterion alone determines the (static) mesh hierarchy.
static bool force_finest_level = true; // NOLINT

// Whether the run was long enough to sample the particle separation at least once.
static bool stats_cycle_reached = false; // NOLINT

// Diagnostic: print the final position and velocity of every particle. With a single
// stationary particle this measures the gravitational self-force directly, since
// v = a_self * t.
static bool print_particle_state = false; // NOLINT

// Tolerance on the drift of the binary's centre of mass, in level-0 cell widths. Zero or
// negative disables the check (the default, so that existing tests are unaffected).
static double max_com_disp_tol = -1.0; // NOLINT

template <> struct quokka::EOS_Traits<BinaryOrbit> {
	static constexpr double gamma = 1.0;	       // isothermal
	static constexpr double cs_isothermal = 1.3e7; // cm s^{-1}
	static constexpr double mean_molecular_weight = C::m_u;
};

template <> struct Particle_Traits<BinaryOrbit> : DefaultParticleTraits {
	static constexpr ParticleSwitch particle_switch = ParticleSwitch::CIC;
};

template <> struct HydroSystem_Traits<BinaryOrbit> {
	static constexpr bool reconstruct_eint = false;
};

template <> struct Physics_Traits<BinaryOrbit> : DefaultPhysicsTraits {
	static constexpr bool is_hydro_enabled = true;
	static constexpr bool is_self_gravity_enabled = true;
};

template <> struct SimulationData<BinaryOrbit> {
	std::vector<amrex::ParticleReal> time;
	std::vector<amrex::ParticleReal> dist;
	// Displacement of the particle centre of mass from its initial position, in level-0 cell
	// widths. No external force acts on the binary, so any drift is spurious momentum
	// injected by the gravity solver.
	std::vector<amrex::ParticleReal> com_disp;
	std::vector<double> com0;
};

template <> void QuokkaSimulation<BinaryOrbit>::setInitialConditionsOnGrid(quokka::grid const &grid_elem)
{
	const amrex::Box &indexRange = grid_elem.indexRange_;
	const amrex::Array4<double> &state_cc = grid_elem.array_;

	amrex::ParallelFor(indexRange, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
		double const rho = 1.0e-22; // g cm^{-3}
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::density_index) = rho;
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::x1Momentum_index) = 0;
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::x2Momentum_index) = 0;
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::x3Momentum_index) = 0;
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::energy_index) = 0;
		state_cc(i, j, k, HydroSystem<BinaryOrbit>::internalEnergy_index) = 0;
	});
}

template <> void QuokkaSimulation<BinaryOrbit>::createInitialCICParticles()
{
	// read particles from ASCII file
	const int nreal_extra = 4; // mass vx vy vz
	CICParticles->SetVerbose(1);
	CICParticles->InitFromAsciiFile(particles_file, nreal_extra, nullptr);

	// test particle splitting
	// (this is intended to only be used when restarting at a higher resolution)
	if (do_split_particles) {
		amrex::Print() << "Splitting CICParticles using split_factor = " << split_factor << "\n";
		int const lev = 0; // all CICParticles are on level 0
		particleRegister_.getParticleDescriptor(quokka::ParticleType::CIC)->splitParticles(lev, split_factor);
	}
}

template <> void QuokkaSimulation<BinaryOrbit>::refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real /*time*/, int /*ngrow*/)
{
	auto const &dx = geom[lev].CellSizeArray();
	auto const &plo = geom[lev].ProbLoArray();

	// An explicit refinement box wins if one was given (self-force kernel calibration).
	const bool use_box = std::isfinite(refine_box_lo[0]);
	if (use_box) {
		const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> blo{AMREX_D_DECL(refine_box_lo[0], refine_box_lo[1], refine_box_lo[2])};
		const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> bhi{AMREX_D_DECL(refine_box_hi[0], refine_box_hi[1], refine_box_hi[2])};
		for (amrex::MFIter mfi(state_new_cc_[lev]); mfi.isValid(); ++mfi) {
			const amrex::Box &box = mfi.validbox();
			const auto tag = tags.array(mfi);
			amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real x = plo[0] + (static_cast<amrex::Real>(i) + 0.5) * dx[0];
				const amrex::Real y = plo[1] + (static_cast<amrex::Real>(j) + 0.5) * dx[1];
				const amrex::Real z = plo[2] + (static_cast<amrex::Real>(k) + 0.5) * dx[2];
				if (x >= blo[0] && x <= bhi[0] && y >= blo[1] && y <= bhi[1] && z >= blo[2] && z <= bhi[2]) {
					tag(i, j, k) = amrex::TagBox::SET;
				}
			});
		}
		return;
	}

	// Static mesh refinement: tag the x >= refine_x_min half of the domain, so that the
	// binary orbits next to a fixed planar coarse/fine boundary at x = refine_x_min.
	if (!std::isfinite(refine_x_min)) {
		return;
	}

	const amrex::Real x_boundary = refine_x_min;

	for (amrex::MFIter mfi(state_new_cc_[lev]); mfi.isValid(); ++mfi) {
		const amrex::Box &box = mfi.validbox();
		const auto tag = tags.array(mfi);

		amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			const amrex::Real x = plo[0] + (static_cast<amrex::Real>(i) + 0.5) * dx[0];
			if (x >= x_boundary) {
				tag(i, j, k) = amrex::TagBox::SET;
			}
		});
	}
}

template <>
void QuokkaSimulation<BinaryOrbit>::ComputeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, const int ncomp_cc_in,
						      amrex::MultiFab const & /*state_cc*/,
						      amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const & /*state_fc*/) const
{
	// compute derived variables and save in 'mf'
	if (dname == "gpot") {
		const int ncomp = ncomp_cc_in;
		auto const &phi_arr = phi[lev].const_arrays();
		auto output = mf.arrays();
		amrex::ParallelFor(mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept { output[bx](i, j, k, ncomp) = phi_arr[bx](i, j, k); });
	}
}

namespace
{
// Gather particle data from every AMR level onto the IO rank. With static mesh refinement the
// two binary members can straddle a refinement boundary and end up on different levels, so
// looking only at the finest level would silently drop one of them. This is a collective call
// and must be made on every rank.
auto gatherParticleDataAllLevels(QuokkaSimulation<BinaryOrbit> &sim) -> std::vector<std::vector<double>>
{
	std::vector<std::vector<double>> all_data;
	auto *descriptor = sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::CIC);
	for (int lev = 0; lev <= sim.finestLevel(); ++lev) {
		const auto level_data = descriptor->getParticleDataAtLevel(lev).first;
		all_data.insert(all_data.end(), level_data.begin(), level_data.end());
	}
	return all_data;
}
} // namespace

template <> void QuokkaSimulation<BinaryOrbit>::computeAfterTimestep()
{
	if (verify_particle_layout) {
		bool layout_matches = CICParticles->GetParGDB() == GetParGDB();
		for (int lev = 0; lev <= finestLevel(); ++lev) {
			layout_matches = layout_matches && CICParticles->ParticleBoxArray(lev).CellEqual(boxArray(lev)) &&
					 CICParticles->ParticleDistributionMap(lev) == DistributionMap(lev);
		}
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_matches, "Particle container does not track the AMR hierarchy after restart refinement");
	}

	// every N cycles, save particle statistics at the finest level. When the trajectory
	// diagnostic is on we gather every cycle instead, so that orbits are sampled finely
	// enough to plot.
	static int cycle = 1;
	const bool is_stats_cycle = (cycle % 10 == 0);
	stats_cycle_reached = stats_cycle_reached || is_stats_cycle;
	if (is_stats_cycle || print_particle_state) {
		// Get particle data from all levels using the physics particle descriptor
		const auto real_data = gatherParticleDataAllLevels(*this);

		if (amrex::ParallelDescriptor::IOProcessor()) {
			if (print_particle_state) {
				for (const auto &p : real_data) {
					amrex::Print() << std::format("[TRAJ] t = {:.8e} pos = ({:.10e}, {:.10e}, {:.10e}) vel = ({:.10e}, {:.10e}, {:.10e})\n",
								      tNew_[0], p[0], p[1], p[2], p[4], p[5], p[6]);
				}
			}

			if (is_stats_cycle && real_data.size() >= 2) {
				amrex::Print() << "Computing particle statistics...\n";

				// compute orbital elements
				double dist = 0.0;

				// Loop over all pairs of particles
				for (size_t i = 0; i < real_data.size(); ++i) {
					for (size_t j = i + 1; j < real_data.size(); ++j) {
						const auto &p1 = real_data[i];
						const auto &p2 = real_data[j];
						const double dx = p1[0] - p2[0]; // position x
						const double dy = p1[1] - p2[1]; // position y
						const double dz = p1[2] - p2[2]; // position z
						const double pair_dist = std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
						dist = std::max(dist, pair_dist);
					}
				}

				const double dist0 = 6.25e12; // cm
				const amrex::Real cell_dx0 = this->geom[0].CellSize(0);

				// centre of mass: no external force acts on the binary, so any drift is
				// spurious momentum injected by the gravity solver
				double mtot = 0.0;
				double cx = 0.0;
				double cy = 0.0;
				double cz = 0.0;
				for (const auto &p : real_data) {
					const double m = p[3];
					mtot += m;
					cx += m * p[0];
					cy += m * p[1];
					cz += m * p[2];
				}
				cx /= mtot;
				cy /= mtot;
				cz /= mtot;
				if (userData_.com0.empty()) {
					userData_.com0 = {cx, cy, cz};
				}
				const double dcx = cx - userData_.com0[0];
				const double dcy = cy - userData_.com0[1];
				const double dcz = cz - userData_.com0[2];
				const double com_disp = std::sqrt((dcx * dcx) + (dcy * dcy) + (dcz * dcz)) / cell_dx0;

				// save statistics
				userData_.time.push_back(tNew_[finest_level]);
				userData_.dist.push_back((dist - dist0) / cell_dx0);
				userData_.com_disp.push_back(com_disp);
				amrex::Print() << "Maximum particle separation: " << dist << " cm, initial separation is " << dist0 << " cm.\n";
				amrex::Print() << "Centre-of-mass displacement: " << com_disp << " cell widths.\n";
			}
		}
	}
	++cycle;
}

auto problem_main() -> int
{
	// read in runtime parameters for this test problem
	amrex::ParmParse const pp("problem");
	pp.query("do_split_particles", do_split_particles);
	pp.query("split_factor", split_factor);
	pp.query("verify_particle_layout", verify_particle_layout);
	pp.query("refine_x_min", refine_x_min);
	pp.query("refine_box_lo", refine_box_lo);
	pp.query("refine_box_hi", refine_box_hi);
	pp.query("particles_file", particles_file);
	pp.query("force_finest_level", force_finest_level);
	pp.query("print_particle_state", print_particle_state);
	pp.query("max_com_disp_tol", max_com_disp_tol);

	// Problem initialization
	QuokkaSimulation<BinaryOrbit> sim;

	// initialize
	sim.setInitialConditions();

	sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::CIC)->setForceFinestLevel(force_finest_level);

	// evolve
	sim.evolve();

	if (sim.gravitySelfForceMode_ == "probe") {
		// Not an orbit: a single particle was moved over a list of positions. The run has
		// already aborted if gravity_self_force_probe_tol was exceeded.
		return 0;
	}

	std::array<int, AMREX_SPACEDIM> n_cell{};
	amrex::ParmParse const amr_pp("amr");
	amr_pp.query("n_cell", n_cell);
	const bool is_refactor = n_cell[0] == 64;
	const bool is_refactor_splitparticle = is_refactor && sim.splitParticlesOnRestartRefine_;

	// get the number of particles
	const int n_particles = sim.particleRegister_.getParticleDescriptor(quokka::ParticleType::CIC)->getNumParticles();

	const auto real_data = gatherParticleDataAllLevels(sim);

	int status = 0;
	// check max abs particle distance
	double max_deviation = 0.0;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::Print() << "Number of particles: " << n_particles << "\n";

		if (print_particle_state) {
			amrex::Print() << "[STATE] t = " << sim.tNew_[0] << "\n";
			for (const auto &p : real_data) {
				amrex::Print() << std::format("[STATE] pos = ({:.14e}, {:.14e}, {:.14e}) vel = ({:.14e}, {:.14e}, {:.14e})\n", p[0], p[1], p[2],
							      p[4], p[5], p[6]);
			}
		}

		// compute total particle mass and error
		double max_part_mass = 0.0;
		for (const auto &p : real_data) {
			max_part_mass = std::max(max_part_mass, p[3]);
		}
		amrex::Print() << "Maximum particle mass: " << max_part_mass << "\n";

		if (!sim.userData_.dist.empty()) {
			auto result = std::max_element(sim.userData_.dist.begin(), sim.userData_.dist.end(),
						       [](amrex::ParticleReal a, amrex::ParticleReal b) { return std::abs(a) < std::abs(b); });
			max_deviation = std::abs(*result);
			amrex::Print() << "max deviation from initial particle separation = " << max_deviation << " cell widths.\n";
		} else if (!stats_cycle_reached) {
			// For example, the single step of inputs/checkpoint_restart_refine_test.sh.
			amrex::Print() << "The run was too short to sample the particle separation; it is not checked.\n";
		} else {
			max_deviation = 1.0;
			amrex::Print() << "No particles in userData_.dist.\n";
		}

		// The binary is isolated, so its centre of mass must not move. A drift means the
		// gravity solver injected linear momentum (see subtractParticleSelfForce).
		if (max_com_disp_tol > 0.0) {
			double max_com_disp = 0.0;
			for (const auto &c : sim.userData_.com_disp) {
				max_com_disp = std::max(max_com_disp, static_cast<double>(c));
			}
			amrex::Print() << "max centre-of-mass displacement = " << max_com_disp << " cell widths.\n";
			if (max_com_disp >= max_com_disp_tol) {
				status += 1;
				amrex::Print() << "Test failed (centre of mass drifted " << max_com_disp << " >= tolerance " << max_com_disp_tol
					       << " cell widths)\n";
			}
		}

		if (do_split_particles) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(sim.maxTimesteps_ <= 20, "maxTimesteps_ must be <= 20 when do_split_particles is true");
			// compute velocity dispersion in particle splitting
			// compute dx
			const Real cell_dx0 = sim.geom[0].CellSize(0);
			// compute vdisp
			const Real orig_particle_mass = split_factor * max_part_mass;
			const Real vdisp = std::sqrt(C::Gconst * orig_particle_mass / cell_dx0);
			// expected maximum drift
			const Real l_drift_over_dx = vdisp * sim.tNew_[0] / cell_dx0;
			const double split_max_deviation = 2.0 * l_drift_over_dx * 1.01; // max deviation from the initial separation

			if (max_deviation < split_max_deviation) {
				amrex::Print() << "    Expected maximum deviation = " << split_max_deviation << " cell widths.\n";
			} else {
				status += 1;
				amrex::Print() << "    Expected maximum deviation = " << split_max_deviation << " cell widths.\n";
			}
			if (n_particles != 2 * split_factor) {
				status += 1;
				amrex::Print() << "Test failed (split particles, number of particles is not 2 * split_factor)\n";
			}
		} else if (!is_refactor) {
			const double max_err_tol = 0.18; // max error tol in cell widths
			if (max_deviation < max_err_tol) {
				amrex::Print() << "Test passed\n";
			} else {
				status += 1;
				amrex::Print() << "Test failed (max deviation " << max_deviation << " >= tolerance " << max_err_tol << ")\n";
			}
		} else {
			double max_err_tol = 0.05;
			int n_particles_expected = 2;
			if (is_refactor_splitparticle) {
				max_err_tol = 2.0;
				n_particles_expected = 2 * 8; // 8 = 2^3 is the split factor and is hard-coded
			}
			if (max_deviation < max_err_tol) {
				amrex::Print() << "Test passed\n";
			} else {
				status += 1;
				amrex::Print() << "Test failed (max deviation " << max_deviation << " >= tolerance " << max_err_tol << ")\n";
			}
			if (n_particles != n_particles_expected) {
				status += 1;
				amrex::Print() << "Test failed (refactor, number of particles is not " << n_particles_expected << ")\n";
			}
		}

		if (status > 0) {
			amrex::Print() << "Test failed\n";
		} else {
			amrex::Print() << "Test passed\n";
		}
	}

	return status;
}
