// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef SIMULATION_HPP_ // NOLINT
#define SIMULATION_HPP_
/// \file simulation.cpp
/// \brief Implements classes and functions to organise the overall setup,
/// timestepping, solving, and I/O of a simulation.

// c++ headers
#include "AMReX_BaseFab.H"
#include "AMReX_MFInterpolater.H"
#include "AMReX_Periodicity.H"
#include "AMReX_String.H"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#if __has_include(<filesystem>)
#include <filesystem>
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace std
{
namespace filesystem = experimental::filesystem;
}
#endif
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <variant>

// library headers
#include "AMReX.H"
#include "AMReX_AmrCore.H"
#include "AMReX_Array.H"
#include "AMReX_Array4.H"
#include "AMReX_AsyncOut.H"
#include "AMReX_BCRec.H"
#include "AMReX_BLassert.H"
#include "AMReX_DistributionMapping.H"
#include "AMReX_EdgeFluxRegister.H"
#include "AMReX_Extension.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_FillPatchUtil.H"
#include "AMReX_FillPatcher.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_INT.H"
#include "AMReX_IndexType.H"
#include "AMReX_IntVect.H"
#include "AMReX_Interpolater.H"
#include "AMReX_MultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_Orientation.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_Parser.H"
#include "AMReX_PlotFileUtil.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_SPACE.H"
#include "AMReX_TypeTraits.H"
#include "AMReX_Utility.H"
#include "AMReX_Vector.H"
#include "AMReX_VisMF.H"
#include "util/BC.hpp"
#include "util/time_units.hpp"
#include "util/volume_integral.hpp"
#include <AMReX_FluxRegister.H>
#include <format>
#include <unordered_set>

#include <yaml-cpp/yaml.h>

#if AMREX_SPACEDIM == 3
#include "AMReX_MLLinOp.H"
#include "AMReX_MLMG.H"
#include "AMReX_MLPoisson.H"
#include "AMReX_OpenBC.H"

#include "AMReX_AmrParticles.H"
#include "gravity/self_force_kernel.hpp"
#include "particles/PhysicsParticles.hpp"
#include "particles/particle_deposition.hpp"
#include "particles/particle_utils.hpp"
#endif // AMREX_SPACEDIM == 3

// internal headers
#include "conduction/ConductionHelpers.hpp"
#include "conduction/conductivity.hpp"
#include "grid.hpp"
#include "hydro/mhd_system.hpp"
#include "io/DerivedFieldBase.H"
#include "io/DiagBase.H"
#include "io/DiagFramePlane.H"
#include "io/DiagPDF.H"
#include "io/DiagParticleTxt.H"
#include "io/DiagPlotfile.H"
#include "util/fundamental_constants.hpp"
#if AMREX_SPACEDIM == 3
#include "io/DiagProjectionPlot.H"
#include "io/projection.hpp"
#endif
#include "io/io_utils.hpp"
#include "physics_info.hpp"

// Quokka version string to be stored in metadata. This is used in post-processing tools like YT to do version checks.
static constexpr auto QUOKKA_VERSION = "25.03";

inline auto formatIntVect(amrex::IntVect const &iv) -> std::string
{
#if AMREX_SPACEDIM == 1
	return std::format("({})", iv[0]);
#elif AMREX_SPACEDIM == 2
	return std::format("({}, {})", iv[0], iv[1]);
#else
	return std::format("({}, {}, {})", iv[0], iv[1], iv[2]);
#endif
}

inline auto formatRealVect(amrex::RealVect const &rv) -> std::string
{
#if AMREX_SPACEDIM == 1
	return std::format("({:.3e})", rv[0]);
#elif AMREX_SPACEDIM == 2
	return std::format("({:.3e}, {:.3e})", rv[0], rv[1]);
#else
	return std::format("({:.3e}, {:.3e}, {:.3e})", rv[0], rv[1], rv[2]);
#endif
}

using variant_t = std::variant<amrex::Real, std::string>;

namespace YAML
{
template <typename T> struct as_if<T, std::optional<T>> {
	explicit as_if(const Node &node_) : node(node_) {}
	const Node &node; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
	auto operator()() const -> std::optional<T>
	{
		std::optional<T> val;
		T t;
		if ((node.m_pNode != nullptr) && convert<T>::decode(node, t)) {
			val = std::move(t);
		}
		return val;
	}
};

// There is already a std::string partial specialisation,
// so we need a full specialisation here
template <> struct as_if<std::string, std::optional<std::string>> {
	explicit as_if(const Node &node_) : node(node_) {}
	const Node &node; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
	auto operator()() const -> std::optional<std::string>
	{
		std::optional<std::string> val;
		std::string t;
		if ((node.m_pNode != nullptr) && convert<std::string>::decode(node, t)) {
			val = std::move(t);
		}
		return val;
	}
};
} // namespace YAML

enum class FillPatchType { fillpatch_class, fillpatch_function };

// Main simulation class; solvers should inherit from this
template <typename problem_t> class AMRSimulation : public amrex::AmrCore
{
	// Allow diagnostic classes to access protected members
	friend class DiagPlotfile;
#if AMREX_SPACEDIM == 3
	friend class DiagProjectionPlot;
#endif
	friend class DiagPDF;
	friend class DiagFramePlane;

      public:
	amrex::Real maxDt_ = std::numeric_limits<double>::max();  // no limit by default
	amrex::Real initDt_ = std::numeric_limits<double>::max(); // no limit by default
	amrex::Real constantDt_ = 0.0;
	amrex::Vector<int> istep;	      // which step?
	amrex::Vector<int> nsubsteps;	      // how many substeps on each level?
	amrex::Vector<amrex::Real> tNew_;     // for state_new_cc_
	amrex::Vector<amrex::Real> tOld_;     // for state_old_cc_
	amrex::Vector<amrex::Real> dt_;	      // timestep for each level
	amrex::Real stopTime_ = 1.0;	      // default
	amrex::Real cflNumber_ = 0.3;	      // default
	amrex::Real particleCflNumber_ = 0.5; // default
	amrex::Real signalSpeedAbort_ = -1.0;
	amrex::Real particleSpeedAbort_ = -1.0;
	amrex::Real dtToleranceFactor_ = 1.1; // default
	amrex::Real dtCutoff_ = 0.0;	      // default: no cutoff (disabled when 0)
	amrex::Real initShrink_ = 1.0;	      // default: no shrink
	amrex::Long cycleCount_ = 0;
	int printCycleTiming_ = 0;				     // default: don't print
	amrex::Long maxTimesteps_ = std::numeric_limits<int>::max(); // default: no limit
	amrex::Long maxWalltime_ = 0;				     // default: no limit
	int plotfileInterval_ = -1;				     // -1 == no output
	int statisticsInterval_ = -1;				     // -1 == no output
	amrex::Real plotTimeInterval_ = -1.0;			     // time interval for plt file
	bool skipInitialPlotfile_ = false;			     // skip writing plotfile at t=0
	amrex::Real checkpointTimeInterval_ = -1.0;		     // time interval for checkpoints
	int checkpointInterval_ = -1;				     // -1 == no output
	int amrInterpMethod_ = 1;				     // 0 == piecewise constant, 1 == lincc_interp
	int restartRefineFactor_ = 1;				     // 1 == don't refine, >1 == refine by this factor on restart
	amrex::Real reltolPoisson_ = 1.0e-5;			     // default
	amrex::Real abstolPoisson_ = 1.0e-5;			     // default (scaled by minimum RHS value)
	// Order of the polynomial used to fill fine-level ghost cells at coarse/fine boundaries
	// in the Poisson solve. AMReX's default is 3 (a quadratic through the interpolated coarse
	// value and two fine interior values), whose truncation error is O(h^3 d^3phi/dn^3). That
	// error acts as a spurious Dirichlet perturbation on the refinement boundary and produces
	// a gravitational self-force ~ G M h^3 / d^5 on a source at distance d from the boundary.
	int gravityCoarseFineOrder_ = 3;
	// How to remove the gravitational self-force that a coarse/fine boundary induces on
	// massive particles. "none" (default) leaves it in; "exact" costs one Poisson solve per
	// particle and is intended as a reference; "symmetrized" costs four solves regardless of
	// the number of particles. See subtractParticleSelfForceExact / applySymmetrizedParticleForce.
	std::string gravitySelfForceMode_ = "none";
	// Device-resident copies of the tabulated self-force kernel (mode "kernel"), uploaded on
	// first use and reused for the rest of the run.
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableFine_;
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableCoarse_;
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableFineEdge_;
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableFineCorner_;
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableCoarseEdge_;
	amrex::Gpu::DeviceVector<amrex::Real> selfForceTableCoarseCorner_;
	// Whether "kernel" mode also removes the net spurious force the particle set exerts on
	// itself, and how.
	//   0 (default) : not at all. The kernel then costs zero Poisson solves.
	//   1           : from the particle-only potential. Exact, and its cost does not scale
	//                 with the number of particles, but it is one extra solve per kick.
	//   2           : from the potential the main solve already produced, minus the kernel's
	//                 own contribution. Zero extra solves, but it also cancels the physical
	//                 net gravitational force the gas exerts on the particle set, so it is
	//                 only valid when the self-gravity of the gas is negligible next to the
	//                 particles'.
	int selfForceKernelRemoveNetForce_ = 0;
	// Calibration harness (mode "probe"): file of probe positions, one "x y z" triple per
	// line, in cm. The single massive particle is teleported to each one in turn and its
	// self-force measured exactly. Used to build the self-force kernel table offline.
	std::string selfForceProbeFile_;
	// If positive, mode "probe" aborts when the table differs from the exact self-force by more
	// than this at any probe position, in units of G m / dx^2 with dx the finest cell size.
	amrex::Real selfForceProbeTol_ = -1.0;
	int poissonSupercycleInterval_ = 1;	    // number of coarse steps between Poisson solves (default: 1)
	bool splitParticlesOnRestartRefine_ = true; // whether to split particles when restarting with refinement
	amrex::Vector<amrex::MultiFab> phi;

	// SFH parameters
	int sfh_interval_ = -1;		       // interval for the star formation history
	amrex::Real sfh_time_interval_ = -1.0; // time interval for the star formation history
	amrex::Real last_sfh_time_ = 0.0;
	int sn_count_ = 0;	      // number of SN explosions in a step (used for diagnostics)
	int sn_count_cumulative_ = 0; // cumulative number of SN explosions (used for diagnostics)

	// Conduction parameters
	// conductivity prefactors for ConductionModel::constant/spitzer; model and geometry are set by Physics_Traits
	quokka::conduction::ConductivityParams conductivityParams_{};
	amrex::Real conductionCFL = 0.2; // default
	int enableConduction_ = 0;	 // default

	amrex::Real densityFloor_ = 0.0;     // default
	amrex::Real dustDensityFloor_ = 0.0; // default
	// Default temperature floor: the CMB temperature, 2.7 K, for problems in CGS units, where the
	// literal value below is unambiguously in kelvin. It defaults to 0 for the CONSTANTS and CUSTOM
	// unit systems, because there the value would be interpreted in code units rather than kelvin:
	// CONSTANTS fixes the physical constants without defining a temperature scale, and CUSTOM
	// rescales temperature by Physics_Traits::unit_temperature. Such problems should set
	// temperature_floor explicitly.
	amrex::Real tempFloor_ = (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) ? 2.7 : 0.0; // K (CGS only)
	bool useDensityFloorParser_ = false;
	std::string densityFloorExpr_;
	std::optional<amrex::Parser> densityFloorParser_;
	std::optional<amrex::ParserExecutor<4>> densityFloorParserExe_;
	bool useHeatingRateExternalParser_ = false;
	std::string heatingRateExternalExpr_;
	std::optional<amrex::Parser> heatingRateExternalParser_;
	std::optional<amrex::ParserExecutor<5>> heatingRateExternalParserExe_;
	bool debugDensityFloorPlot_ = false; // default: disabled

	mutable YAML::Node simulationMetadata_;

	// constructor
	explicit AMRSimulation(amrex::Vector<amrex::BCRec> &BCs_cc, amrex::Vector<amrex::BCRec> &BCs_fc) : BCs_cc_(BCs_cc), BCs_fc_(BCs_fc) {}

	explicit AMRSimulation(amrex::Vector<amrex::BCRec> &BCs_cc) : BCs_cc_(BCs_cc), BCs_fc_(builtin_BCs_fc(BCs_cc)) {}

	explicit AMRSimulation() { readBCs(); }

	auto builtin_BCs_fc(amrex::Vector<amrex::BCRec> & /*BCs_cc*/) -> amrex::Vector<amrex::BCRec>
	{
		static_assert(!(Physics_Traits<problem_t>::is_mhd_enabled), "You are required to explicitly define the face-centered BCs when MHD is enabled.");
		amrex::Vector<amrex::BCRec> BCs_fc(0);
		return BCs_fc;
	}

	void readBCs()
	{
		amrex::ParmParse const pp_quokka("quokka");
		amrex::Vector<quokka::BCType::mathematicalBndryTypes> bc_type;
		if (pp_quokka.queryarr("bc", bc_type) != 0) {
			// Parse BCs
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(bc_type.size() == 3, "quokka.bc must have 3 components");

			BCs_cc_ = quokka::BC_cc<problem_t>(bc_type[0], bc_type[1], bc_type[2]);
			BCs_fc_ = quokka::BC_fc<problem_t>(bc_type[0], bc_type[1], bc_type[2]);
		} else {
			amrex::Abort("quokka.bc must be specified in the input file.");
		}
	}

	void initialize();
	void PerformanceHints();
	void readParameters();
	void rereadRuntimeParameters(); // Re-read parameters to ensure runtime values override compile-time settings
	void setInitialConditions();
	void setInitialConditionsAtLevel_cc(int level, amrex::Real time);
	void setInitialConditionsAtLevel_fc(int level, amrex::Real time);
	void evolve();
	void computeTimestep();
	auto computeTimestepAtLevel(int lev) -> amrex::ValLocPair<amrex::Real, amrex::IntVect>;

	void AverageFCToCC(amrex::MultiFab &mf_cc, const amrex::MultiFab &mf_fc, int idim, int dstcomp_start, int srccomp_start, int srccomp_total) const;
	virtual void setCustomGhostCells() {}

	virtual void computeMaxSignalLocal(int level) = 0;
	virtual void printCellProperties(int lev, amrex::IntVect const &index) = 0;
	virtual void advanceSingleTimestepAtLevel(int lev, amrex::Real time, amrex::Real dt_lev, int ncycle) = 0;
	virtual void preCalculateInitialConditions() = 0;
	virtual void setInitialConditionsOnGrid(quokka::grid const &grid_elem) = 0;
	virtual void setInitialConditionsOnGridFaceVars(quokka::grid const &grid_elem) = 0;
	virtual void postInitialization() {}
	virtual void prepareGsdState() {}
	virtual void prepareRestartMetadata(YAML::Node & /*metadata*/) {}
	virtual void refineGrid(int lev, amrex::TagBoxArray &tags, amrex::Real time, int ngrow) = 0;
#if AMREX_SPACEDIM == 3
	virtual void createInitialRadParticles() = 0;
	virtual void createInitialCICParticles() = 0;
	virtual void createInitialCICRadParticles() = 0;
	virtual void createInitialStochasticStellarPopParticles() = 0;
	virtual void createInitialSinkParticles() = 0;
	virtual void createInitialStarParticles() = 0;
	virtual void createInitialTestParticles() = 0;
	void particleMeshInteraction(amrex::Real time, amrex::Real dt);
	// Test particles have integer components, and InitFromAsciiFile does not support integer components, so we do not allow creating them at the start
	// of the simulation
#endif // AMREX_SPACEDIM == 3
	virtual void computeBeforeTimestep() = 0;
	virtual void computeAfterTimestep() = 0;
	// called right before / after the flux-register correction of the cell-centered state on level lev
	virtual void preRefluxHook(int /*lev*/) {}
	virtual void postRefluxHook(int /*lev*/) {}
	virtual void computeAfterEvolve(amrex::Vector<amrex::Real> &initSumCons) = 0;
	virtual void fillPoissonRhsAtLevel(amrex::MultiFab &rhs, int lev) = 0;
	virtual void applyPoissonGravityAtLevel(amrex::MultiFab const &phi, int lev, amrex::Real dt) = 0;
	virtual void WriteSingleLevelPlotfileSimplified(const std::string &plotfile_prefix, const amrex::MultiFab &mf,
							const amrex::Vector<std::string> &compNames, int lev, int interval) = 0;

	/**
	 * Compute a problem-defined derived plotfile variable.
	 *
	 * Implementations must read cell-centered and face-centered simulation state
	 * from `state_cc` and `state_fc`, not directly from `state_new_cc_` or
	 * `state_new_fc_`.  Plotfile generation may pass scratch MultiFabs here
	 * instead of the live simulation state; when plotfile ghost cells are
	 * requested, those scratch MultiFabs contain freshly filled ghost zones.
	 * The only permitted side effect is writing the derived field into component
	 * `ncomp` of `mf`; implementations must not mutate simulation state or the
	 * provided input state.
	 * The level index is still provided for level-indexed auxiliary data such as
	 * geometry, gravitational potential, particles, and problem-owned caches.
	 */
	virtual void ComputeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, int ncomp, amrex::MultiFab const &state_cc,
				       amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc) const = 0;
	virtual void ComputeDensityFloor(int lev, amrex::MultiFab &mf, int ncomp) const;
	// compute a derived variable that the physics modules provide for every problem; returns false if `dname` is not one of them
	[[nodiscard]] virtual auto ComputeBuiltinDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, int ncomp, amrex::MultiFab const &state_cc,
							    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc) const -> bool;

	// compute statistics
	virtual auto ComputeStatistics() -> std::map<std::string, amrex::Real> = 0;

	// fix-up any unphysical states created by AMR operations
	// (e.g., caused by the flux register or from interpolation)
	virtual void FixupState(int level) = 0;

      protected:
	// tag cells for refinement
	void ErrorEst(int lev, amrex::TagBoxArray &tags, amrex::Real time, int ngrow) override = 0;

	// Make a new level using provided BoxArray and DistributionMapping
	void MakeNewLevelFromCoarse(int lev, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm) override;

	// Remake an existing level using provided BoxArray and DistributionMapping
	void RemakeLevel(int lev, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm) override;

	// Delete level data
	void ClearLevel(int lev) override;

	// Make a new level from scratch using provided BoxArray and
	// DistributionMapping
	void MakeNewLevelFromScratch(int lev, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm) override;

      public:
	// AMR utility functions
	template <typename PreInterpHook, typename PostInterpHook>
	void fillBoundaryConditions(amrex::MultiFab &S_filled, amrex::MultiFab &state, int lev, amrex::Real time, quokka::centering cen, quokka::direction dir,
				    PreInterpHook const &pre_interp, PostInterpHook const &post_interp, FillPatchType fptype = FillPatchType::fillpatch_class);

	template <typename PreInterpHook, typename PostInterpHook>
	void FillPatchWithData(int lev, amrex::Real time, amrex::MultiFab &mf, amrex::Vector<amrex::MultiFab *> &coarseData,
			       amrex::Vector<amrex::Real> &coarseTime, amrex::Vector<amrex::MultiFab *> &fineData, amrex::Vector<amrex::Real> &fineTime,
			       int icomp, int ncomp, amrex::Vector<amrex::BCRec> &BCs, quokka::centering &cen, quokka::direction dir, FillPatchType fptype,
			       PreInterpHook const &pre_interp, PostInterpHook const &post_interp);

	static void InterpHookNone(amrex::MultiFab &mf, int scomp, int ncomp);
	virtual void FillPatch(int lev, amrex::Real time, amrex::MultiFab &mf, int icomp, int ncomp, quokka::centering cen, quokka::direction dir,
			       FillPatchType fptype);

	auto getAmrInterpolaterCellCentered() -> amrex::MFInterpolater *;
	auto getAmrInterpolaterFaceCentered() -> amrex::Interpolater *;
	void FillCoarsePatch(int lev, amrex::Real time, amrex::MultiFab &mf, int icomp, int ncomp, amrex::Vector<amrex::BCRec> &BCs, quokka::centering cen,
			     quokka::direction dir);
	void FillCoarsePatchFaceArray(int lev, amrex::Real time, amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> &mf_array, int icomp, int ncomp,
				      amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> &BCs_array);
	void FillPatchFaceArray(int lev, amrex::Real time, amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> &mf_array, int icomp, int ncomp,
				amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> &BCs_array);
	void GetData(int lev, amrex::Real time, amrex::Vector<amrex::MultiFab *> &data, amrex::Vector<amrex::Real> &datatime, quokka::centering cen,
		     quokka::direction dir);
	void GetDataFaceArray(int lev, amrex::Real time, amrex::Array<amrex::Vector<amrex::MultiFab *>, AMREX_SPACEDIM> &data_array,
			      amrex::Vector<amrex::Real> &datatime);
	void AverageDown();
	void AverageDownTo(int crse_lev);
	void timeStepWithSubcycling(int lev, amrex::Real time, int iteration);
	void regridIfNeeded(int lev, amrex::Real time);
	void regrid(int lbase, amrex::Real time, bool initial) override;
	void calculateGpotAllLevels();
	void solvePoissonSystem(amrex::Vector<amrex::MultiFab> &rhs, amrex::Vector<amrex::MultiFab> &phi_out, amrex::Real rhs_min, bool verbose_solve);
	void subtractParticleSelfForceExact(amrex::Real dt);
	void checkPoissonSymmetry();
	auto compositeDot(amrex::Vector<amrex::MultiFab> &u, amrex::Vector<amrex::MultiFab> &v) -> amrex::Real;
	void applySymmetrizedParticleForce(amrex::Real dt);
	void subtractParticleSelfForceKernel(amrex::Real dt);
	void diagnoseSelfForceKernel(amrex::Real dt);
	void buildSelfForceMasks(int lev, amrex::iMultiFab &mask_self, amrex::iMultiFab &mask_fine);
	auto selfForceTableView() -> quokka::SelfForceKernel::TableView;
	auto measureSelfAccel(amrex::Long pid, int pcpu) -> amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;
	void probeSelfForceSweep();
	auto gatherGlobalMassiveParticleIds() -> std::vector<amrex::Long>;
	void computeAccelFromPhi(int lev, amrex::Vector<amrex::MultiFab> &phi_src, amrex::MultiFab &accel_cc, int nghost_acc);
	void gravAccelAllLevels(amrex::Real dt);
	void ellipticSolveAllLevels(amrex::Real dt);

	void incrementFluxRegisters(amrex::FluxRegister *fr_as_crse, amrex::FluxRegister *fr_as_fine, std::array<amrex::MultiFab, AMREX_SPACEDIM> &fluxArrays,
				    int lev, amrex::Real dt_lev);
	void incrementEMFRegisters(amrex::EdgeFluxRegister *emf_as_crse, amrex::EdgeFluxRegister *emf_as_fine,
				   std::array<amrex::MultiFab, AMREX_SPACEDIM> &ec_emf_components, int lev, amrex::Real dt_lev);

	// boundary condition
	AMREX_GPU_DEVICE static void setCustomBoundaryConditions(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, int dcomp, int numcomp,
								 amrex::GeometryData const &geom, amrex::Real time, const amrex::BCRec *bcr, int bcomp,
								 int orig_comp); // template specialized by problem generator

	// boundary condition
	template <quokka::direction dir>
	AMREX_GPU_DEVICE static void setCustomBoundaryConditionsFaceVar(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, int dcomp,
									int numcomp, amrex::GeometryData const &geom, amrex::Real time, const amrex::BCRec *bcr,
									int bcomp, int orig_comp); // template specialized by problem generator

	/// Helper function to set constant Dirichlet boundary conditions on the lower boundary of a specific dimension.
	/// @tparam dir The dimension to check (0=x, 1=y, 2=z)
	/// @param iv The cell index
	/// @param consVar The array to fill
	/// @param geom The geometry data
	/// @param values The values to set for all components
	template <int dir, auto N>
	AMREX_GPU_DEVICE static void setConstantDirichletBCLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
							      amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, N> const &values);

	/// Helper function to set constant Dirichlet boundary conditions on the upper boundary of a specific dimension.
	/// @tparam dir The dimension to check (0=x, 1=y, 2=z)
	/// @param iv The cell index
	/// @param consVar The array to fill
	/// @param geom The geometry data
	/// @param values The values to set for all components
	template <int dir, auto N>
	AMREX_GPU_DEVICE static void setConstantDirichletBCHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
							      amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, N> const &values);

	/// Helper function to set diode boundary conditions on the lower boundary of a specific dimension.
	/// Diode BC: allows outflow (using first-order extrapolation), prevents inflow (using reflection with flipped normal momentum).
	/// If radiation is enabled, the same rule is applied to each group's radiation flux: an outward flux is extrapolated, an inward flux is reflected.
	/// @tparam dir The dimension to check (0=x, 1=y, 2=z)
	/// @param iv The cell index
	/// @param consVar The array to fill
	/// @param geom The geometry data
	template <int dir>
	AMREX_GPU_DEVICE static void setDiodeBCLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar, amrex::GeometryData const &geom);

	/// Helper function to set diode boundary conditions on the upper boundary of a specific dimension.
	/// Diode BC: allows outflow (using first-order extrapolation), prevents inflow (using reflection with flipped normal momentum).
	/// If radiation is enabled, the same rule is applied to each group's radiation flux: an outward flux is extrapolated, an inward flux is reflected.
	/// @tparam dir The dimension to check (0=x, 1=y, 2=z)
	/// @param iv The cell index
	/// @param consVar The array to fill
	/// @param geom The geometry data
	template <int dir>
	AMREX_GPU_DEVICE static void setDiodeBCHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar, amrex::GeometryData const &geom);

	/// Problem hook: select the boundaries that use the MHD diode boundary condition (see applyMHDDiodeBC).
	/// @param dir The boundary dimension (0=x, 1=y, 2=z)
	/// @param side 0 for the lower boundary, 1 for the upper boundary
	/// @return true if this boundary uses the MHD diode boundary condition (default: false)
	static auto isMHDDiodeBoundary(int dir, int side) -> bool; // template specialized by problem generator

	/// Fill the face-centred magnetic field in the ghost cells of MHD diode boundaries.
	/// Must be called after the cell-centred fill (which must use setDiodeBCLo/Hi on these boundaries) and the face-centred fill.
	/// Transverse B is copied from the first valid cell (outflow) or mirrored with the same sign (inflow); a transverse ghost face
	/// is treated as inflow if either adjacent column is inflow. The normal B on the ghost faces is then integrated outward from the
	/// boundary face so that div B = 0 in every ghost cell. The boundary face itself is valid data and is never written.
	/// Finally, the ghost total energy is corrected so that the ghost pressure equals the pressure of its source cell.
	/// @param state_cc The cell-centred state (ghost cells already filled)
	/// @param state_fc The face-centred state (ghost faces already filled)
	/// @param lev The AMR level
	void applyMHDDiodeBC(amrex::MultiFab &state_cc, std::array<amrex::MultiFab, AMREX_SPACEDIM> &state_fc, int lev);

	/// Helper function to set constant Dirichlet boundary conditions on the lower boundary of a specific dimension for face variables.
	/// @tparam boundary_dim The dimension to check for boundaries (0=x, 1=y, 2=z)
	/// @tparam face_dir The face direction (quokka::direction::x, y, or z)
	/// @tparam ncomp Number of components (typically 3 for x, y, z face values)
	/// @param iv The cell index
	/// @param consVar_fc The face-centered array to fill
	/// @param geom The geometry data
	/// @param values The values to set for each face direction {x-face value, y-face value, z-face value}
	template <int boundary_dim, quokka::direction face_dir, int ncomp>
	AMREX_GPU_DEVICE static void setConstantDirichletBCFaceVarLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar_fc,
								     amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, ncomp> const &values);

	/// Helper function to set constant Dirichlet boundary conditions on the upper boundary of a specific dimension for face variables.
	/// @tparam boundary_dim The dimension to check for boundaries (0=x, 1=y, 2=z)
	/// @tparam face_dir The face direction (quokka::direction::x, y, or z)
	/// @tparam ncomp Number of components (typically 3 for x, y, z face values)
	/// @param iv The cell index
	/// @param consVar_fc The face-centered array to fill
	/// @param geom The geometry data
	/// @param values The values to set for each face direction {x-face value, y-face value, z-face value}
	template <int boundary_dim, quokka::direction face_dir, int ncomp>
	AMREX_GPU_DEVICE static void setConstantDirichletBCFaceVarHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar_fc,
								     amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, ncomp> const &values);

	// compute volume integrals. The callback signature is (i, j, k, state_cc, state_fc).
	template <typename F> auto computeVolumeIntegral(F const &user_f) -> amrex::Real;

	// I/O functions
	[[nodiscard]] auto PlotFileName(int lev) const -> std::string;
	[[nodiscard]] auto CustomPlotFileName(const char *base, int lev) const -> std::string;
	[[nodiscard]] auto GetPlotfileVarNames() const -> amrex::Vector<std::string>;
	[[nodiscard]] auto GetPlotfileVarNames_fc() const -> std::array<amrex::Vector<std::string>, AMREX_SPACEDIM>;
	[[nodiscard]] auto PlotFileMF_cc(int included_ghosts) -> amrex::Vector<amrex::MultiFab>;
	[[nodiscard]] auto PlotFileMFAtLevel_cc(int lev, int included_ghosts) -> amrex::MultiFab;
	[[nodiscard]] auto PlotFileMFAtLevel_cc(int lev, int included_ghosts, const amrex::MultiFab &src_cc,
						const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> &src_fc) -> amrex::MultiFab;
	[[nodiscard]] auto PlotFileMF_fc(int nghost_fc_) -> std::array<amrex::Vector<amrex::MultiFab>, AMREX_SPACEDIM>;
	[[nodiscard]] auto PlotFileMFAtLevel_fc(int lev, int idim, int nghost_fc_) -> amrex::MultiFab;
	[[nodiscard]] auto PlotFileMFAtLevel_fc(int lev, int idim, int nghost_fc_, const amrex::MultiFab &src_fc) -> amrex::MultiFab;
	void FillPlotFileScratchData(int finest_lev_to_fill, int included_ghosts, amrex::Vector<amrex::MultiFab> &scratch_cc,
				     amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &scratch_fc);
	void FillPlotFileScratchFaceData(int finest_lev_to_fill, int nghost_fc_, int idim, amrex::Vector<amrex::MultiFab> &scratch_fc);
	void AverageDownDerived(const amrex::Vector<amrex::MultiFab *> &mfs, const amrex::Vector<std::string> &varnames) const;
	void createDiagnostics();
	void createRuntimeDerivedFields();
	void updateRuntimeDerivedFields();
	[[nodiscard]] auto computeRuntimeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, int ncomp) const -> bool;
	void updateDiagnostics();
	void doDiagnostics();
	void WriteMetadataFile(std::string const &MetadataFileName) const;
	void ReadMetadataFile(std::string const &chkfilename);
	void WriteStatisticsFile();
	void WritePlotFile();
	void WriteCheckpointFile() const;
	void SetLastCheckpointSymlink(std::string const &checkpointname) const;
	void writeFaceVelocitiesToDisk(std::array<amrex::MultiFab, AMREX_SPACEDIM> const &faceVel, int lev, int step);
	void writeReconstructedStatesToDisk(std::array<amrex::MultiFab, AMREX_SPACEDIM> const &leftState,
					    std::array<amrex::MultiFab, AMREX_SPACEDIM> const &rightState, int lev, int step);

	// ABOUTME: Used to handle universal refinement during checkpoint restart operations
	struct RefinementContext {
		int refinement_factor = 1;
		amrex::Geometry coarse_level0_geom;
		[[nodiscard]] auto needs_refinement() const -> bool { return refinement_factor > 1; }
	};

	void ReadCheckpointFile();

	// Helper methods for checkpoint restart refactoring
	auto detectRefinementContext(const amrex::BoxArray &restart_ba, const amrex::Geometry &current_geom) -> RefinementContext;
	auto readCheckpointHeader(const std::string &restart_file) -> amrex::Vector<amrex::BoxArray>;
	void interpolateMultiFabFromRestart(amrex::MultiFab &target, const amrex::MultiFab &source, const RefinementContext &context,
					    const amrex::Geometry &coarse_geom, const amrex::Geometry &fine_geom, const amrex::Vector<amrex::BCRec> &bcs);
	void interpolateFaceMultiFabFromRestart(int lev, const RefinementContext &context, const amrex::Vector<amrex::Geometry> &restart_geom,
						amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &restart_fc);
	void loadMultiFabData(const RefinementContext &context);
	auto loadBalanceOnRestart(const amrex::BoxArray &input_ba, int lev) -> amrex::BoxArray;

	template <typename ParticleContainer>
	void restartParticleContainerWithRefinement(std::unique_ptr<ParticleContainer> &particles, std::string const &restart_chkfile,
						    std::string const &particle_type_name, amrex::Vector<amrex::BoxArray> const &header_box_arrays);

	template <quokka::ParticleType particle_type, typename ContainerType>
	void initializeParticleContainerFromCheckpoint(std::unique_ptr<ContainerType> &container, amrex::Vector<amrex::BoxArray> const &header_box_arrays);

	auto getGitHashForQuokka() const -> std::string;
	auto getGitHashForAmrex() const -> std::string;
	auto getWalltime() -> amrex::Real;
	auto getCycleWalltime() -> amrex::Real;
	void setChkFile(std::string const &chkfile_number);
	[[nodiscard]] auto getOldMF_cc() const -> amrex::Vector<amrex::MultiFab> const &;
	[[nodiscard]] auto getNewMF_cc() const -> amrex::Vector<amrex::MultiFab> const &;
	[[nodiscard]] auto getOldMF_fc() const -> amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> const &;
	[[nodiscard]] auto getNewMF_fc() const -> amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> const &;

	// particle functions
#if AMREX_SPACEDIM == 3
	void kickParticlesAllLevels(amrex::Real dt);
#endif // AMREX_SPACEDIM == 3

	// simulation metadata
	void initializeSimulationMetadata();

      protected:
	amrex::Vector<amrex::BCRec> BCs_cc_; // on level 0
	amrex::Vector<amrex::BCRec> BCs_fc_; // on level 0
	amrex::Vector<amrex::MultiFab> state_old_cc_;
	amrex::Vector<amrex::MultiFab> state_new_cc_;
	amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> state_old_fc_;
	amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> state_new_fc_;
	amrex::Vector<amrex::MultiFab> max_signal_speed_; // needed to compute CFL timestep

	// flux registers: store fluxes at coarse-fine interface for synchronization
	// this will be sized "nlevs_max+1"
	// NOTE: the flux register associated with flux_reg[lev] is associated with
	// the lev/lev-1 interface (and has grid spacing associated with lev-1)
	// therefore flux_reg[0] and flux_reg[nlevs_max] are never actually used in
	// the reflux operation
	amrex::Vector<std::unique_ptr<amrex::FluxRegister>> flux_reg_;
	amrex::Vector<std::unique_ptr<amrex::EdgeFluxRegister>> emf_reg_;

	// This is for fillpatch during timestepping, but not for regridding.
	amrex::Vector<std::unique_ptr<amrex::FillPatcher<amrex::MultiFab>>> fillpatcher_;

	// Persistent cell-/face-centered state ghost cells.
	// `readParameters()` updates these before any AMR nesting checks.
	// The hydro path needs `nghost_cc_ = nghost_Riemann + 4`:
	// - 1 extra reconstructed interface layer beyond the ghosted Riemann outputs
	// - 1 extra flattening-coefficient layer
	// - the +/-2 pressure stencil used to build those coefficients
	// The face-centered ghost count tracks the cell-centered ghost count. This
	// is required for MHD because converting B_face -> B_cell at the outermost
	// cell ghost uses the adjacent high-side face, and it also keeps generic
	// plot/diagnostic code paths from truncating the available cell ghosts.
	int nghost_cc_ = 6;
	int nghost_fc_ = 6;

	amrex::Vector<std::string> componentNames_cc_;
	amrex::Vector<std::string> componentNames_fc_flat_;
	std::array<amrex::Vector<std::string>, AMREX_SPACEDIM> componentNames_fc_;
	amrex::Vector<std::string> derivedNames_;
	amrex::Vector<std::string> plotfileVarsToInclude_cc_;
	bool areInitialConditionsDefined_ = false;

	/// output parameters
	std::string plot_file{"plt"};	       // plotfile prefix
	std::string chk_file{"chk"};	       // checkpoint prefix
	std::string stats_file{"history.txt"}; // statistics filename
	int plot_nfiles = -1;		       // default: -1 (i.e., one file per process)
	int checkpoint_nfiles = -1;	       // default: -1 (i.e., one file per process)
	/// input parameters (if >= 0 we restart from a checkpoint)
	std::string restart_chkfile;
	bool showPerformanceHints_ = true; // default: true

	bool useLuminosityTable_ = true;
	std::string luminosityTableFilename_;
	quokka::TransformType rad_table_output_transform_ = quokka::TransformType::fast_log;

#if AMREX_SPACEDIM == 3
	quokka::LuminosityTables<Physics_Traits<problem_t>::nGroups> luminosityTables_;
#endif // AMREX_SPACEDIM == 3

	// Diagnostics
	amrex::Vector<std::unique_ptr<DiagBase>> m_diagnostics;
	amrex::Vector<std::string> m_diagVars;
	amrex::Vector<std::unique_ptr<quokka::DerivedFieldBase>> m_runtimeDerivedFields;
	amrex::Vector<std::string> m_runtimeDerivedVarNames;
	quokka::DerivedFieldBase::ComputeContext computeContext_;

	/// AMR-specific parameters
	int regrid_int = 2;	 // regrid interval (number of coarse steps)
	int do_reflux = 1;	 // 1 == reflux, 0 == no reflux
	int do_subcycle = 1;	 // 1 == subcycle, 0 == no subcyle
	int suppress_output = 0; // 1 == show timestepping, 0 == do not output each timestep

	// performance metrics
	amrex::Long cellUpdates_ = 0;
	amrex::Vector<amrex::Long> cellUpdatesEachLevel_;

	// gravity
	static constexpr amrex::Real Gconst_ = []() constexpr {
		if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) {
			return C::Gconst; // gravitational constant G, CGS units
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CONSTANTS) {
			return Physics_Traits<problem_t>::gravitational_constant; // gravitational constant G, user defined
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CUSTOM) {
			// G / G_bar = u_l^3 / u_m / u_t^2
			return C::Gconst /
			       (Physics_Traits<problem_t>::unit_length * Physics_Traits<problem_t>::unit_length * Physics_Traits<problem_t>::unit_length /
				Physics_Traits<problem_t>::unit_mass / (Physics_Traits<problem_t>::unit_time * Physics_Traits<problem_t>::unit_time));
		}
	}();

	// unit length, mass, time, temperature
	static constexpr amrex::Real unit_length = []() constexpr {
		if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CUSTOM) {
			return Physics_Traits<problem_t>::unit_length;
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) {
			return 1.0;
		} else {
			return NAN;
		}
	}();
	static constexpr amrex::Real unit_mass = []() constexpr {
		if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CUSTOM) {
			return Physics_Traits<problem_t>::unit_mass;
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) {
			return 1.0;
		} else {
			return NAN;
		}
	}();
	static constexpr amrex::Real unit_time = []() constexpr {
		if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CUSTOM) {
			return Physics_Traits<problem_t>::unit_time;
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) {
			return 1.0;
		} else {
			return NAN;
		}
	}();
	static constexpr amrex::Real unit_temperature = []() constexpr {
		if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CUSTOM) {
			return Physics_Traits<problem_t>::unit_temperature;
		} else if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS) {
			return 1.0;
		} else {
			return NAN;
		}
	}();

	// tracer particles
      public:
	int do_tracers = 0;

      protected:
	void InitParticles(); // create tracer particles
	std::unique_ptr<amrex::AmrTracerParticleContainer> TracerPC;

#if AMREX_SPACEDIM == 3
	void InitPhyParticles(amrex::Vector<amrex::BoxArray> const *header_box_arrays = nullptr); // create PhysicsParticles or load from checkpoint
	std::unique_ptr<quokka::RadParticleContainer<problem_t>> RadParticles;
	std::unique_ptr<quokka::CICParticleContainer> CICParticles;
	std::unique_ptr<quokka::CICRadParticleContainer<problem_t>> CICRadParticles;
	std::unique_ptr<quokka::StochasticStellarPopParticleContainer<problem_t>> StochasticStellarPopParticles;
	std::unique_ptr<quokka::SinkParticleContainer> SinkParticles;
	std::unique_ptr<quokka::StarParticleContainer<problem_t>> StarParticles;
	std::unique_ptr<quokka::TestParticleContainer<problem_t>> TestParticles;

	// Add PhysicsParticleRegister member
	quokka::PhysicsParticleRegister<problem_t> particleRegister_;
#endif // AMREX_SPACEDIM == 3

      public:
#if AMREX_SPACEDIM == 3
	// Public access to particle register
	auto GetParticleRegister() -> quokka::PhysicsParticleRegister<problem_t> & { return particleRegister_; }
#endif // AMREX_SPACEDIM == 3
};

template <typename problem_t> auto AMRSimulation<problem_t>::getGitHashForQuokka() const -> std::string
{
	// NOTE: this is defined by a preprocessor macro in CMakeLists.txt
	return QUOKKA_GIT_HASH;
}

template <typename problem_t> auto AMRSimulation<problem_t>::getGitHashForAmrex() const -> std::string
{
	// NOTE: this is defined by a preprocessor macro in CMakeLists.txt
	return AMREX_GIT_HASH;
}

template <typename problem_t> void AMRSimulation<problem_t>::setChkFile(std::string const &chkfile_number) { restart_chkfile = chkfile_number; }

template <typename problem_t> auto AMRSimulation<problem_t>::getOldMF_cc() const -> const amrex::Vector<amrex::MultiFab> & { return state_old_cc_; }

template <typename problem_t> auto AMRSimulation<problem_t>::getNewMF_cc() const -> const amrex::Vector<amrex::MultiFab> & { return state_new_cc_; }

template <typename problem_t> auto AMRSimulation<problem_t>::getOldMF_fc() const -> const amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &
{
	return state_old_fc_;
}

template <typename problem_t> auto AMRSimulation<problem_t>::getNewMF_fc() const -> const amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &
{
	return state_new_fc_;
}

template <typename problem_t> void AMRSimulation<problem_t>::initialize()
{
	BL_PROFILE("AMRSimulation::initialize()"); // NOLINT(misc-const-correctness)

	readParameters();

	// print derived vars
	if (!derivedNames_.empty()) {
		amrex::Print() << "Using derived variables:\n";
		for (auto const &name : derivedNames_) {
			amrex::Print() << "\t" << name << "\n";
		}
		amrex::Print() << "\n";
	}

	int nlevs_max = max_level + 1;
	istep.resize(nlevs_max, 0);
	nsubsteps.resize(nlevs_max, 1);
	if (do_subcycle == 1) {
		for (int lev = 1; lev <= max_level; ++lev) {
			nsubsteps[lev] = MaxRefRatio(lev - 1);
		}
	}

	tNew_.resize(nlevs_max, 0.0);
	tOld_.resize(nlevs_max, -1.e100);
	dt_.resize(nlevs_max, 1.e100);
	state_new_cc_.resize(nlevs_max);
	state_old_cc_.resize(nlevs_max);
	state_new_fc_.resize(nlevs_max);
	state_old_fc_.resize(nlevs_max);
	max_signal_speed_.resize(nlevs_max);
	flux_reg_.resize(nlevs_max + 1);
	emf_reg_.resize(nlevs_max + 1);
	fillpatcher_.resize(nlevs_max + 1);
	cellUpdatesEachLevel_.resize(nlevs_max, 0);

	// check that grids will be properly nested on each level
	// (this is necessary since FillPatch only fills from non-ghost cells on
	// lev-1)
	auto checkIsProperlyNested = [this](int const lev, amrex::IntVect const &blockingFactor) {
		return amrex::ProperlyNested(refRatio(lev - 1), blockingFactor, nghost_cc_, amrex::IndexType::TheCellType(), &amrex::cell_cons_interp);
	};

	for (int lev = 1; lev <= max_level; ++lev) {
		if (!checkIsProperlyNested(lev, blocking_factor[lev])) {
			// level lev is not properly nested
			amrex::Print() << "Blocking factor is too small for proper grid nesting! "
					  "Increase blocking factor to >= ceil(nghost,ref_ratio)*ref_ratio."
				       << std::endl; // NOLINT(performance-avoid-endl)
			amrex::Abort("Grids not properly nested!");
		}
	}

	// check that ncells >= nghost_cc_ in each dimension
	// (this is necessary to prevent out-of-bounds access when filling ghost cells)
	const amrex::Box domain = Geom()[0].Domain();
	const amrex::IntVect ncells{
	    AMREX_D_DECL(domain.bigEnd(0) - domain.smallEnd(0) + 1, domain.bigEnd(1) - domain.smallEnd(1) + 1, domain.bigEnd(2) - domain.smallEnd(2) + 1)};

	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		if (ncells[idim] < nghost_cc_) {
			amrex::Print() << "Number of cells in dimension " << idim << " (" << ncells[idim] << ") is less than nghost_cc_ (" << nghost_cc_
				       << ")! "
				       << "This will cause out-of-bounds access when filling ghost cells." << std::endl; // NOLINT(performance-avoid-endl)
			amrex::Abort("Insufficient grid resolution for ghost cell operations!");
		}
	}

	// add Quokka version to metadata
	simulationMetadata_["quokka_version"] = QUOKKA_VERSION;

	// add git commit to metadata
	simulationMetadata_["git_hash_quokka"] = getGitHashForQuokka();
	simulationMetadata_["git_hash_amrex"] = getGitHashForAmrex();

	// print version and git hashes to stdout
	amrex::Print() << std::format("\nQuokka version {} (git: {})\n", QUOKKA_VERSION, getGitHashForQuokka());
	amrex::Print() << std::format("\tAMReX git: {}\n", getGitHashForAmrex());
#if AMREX_SPACEDIM == 3
	amrex::Print() << std::format("\tAMReX-Hydro git: {}\n", AMREX_HYDRO_GIT_HASH);
#endif
	amrex::Print() << std::format("\tTurbGen git: {}\n", TURBULENCE_GIT_HASH);
}

template <typename problem_t> void AMRSimulation<problem_t>::PerformanceHints()
{
	// Check requested MPI ranks and available boxes
	for (int ilev = 0; ilev <= finestLevel(); ++ilev) {
		const amrex::Long nboxes = boxArray(ilev).size();
		if (amrex::ParallelDescriptor::NProcs() > nboxes) {
			amrex::Print() << "\n[Warning] [Performance] Too many resources / too little work!\n"
				       << "  It looks like you requested more compute resources than "
				       << "  the number of boxes of cells available on level " << ilev << " (" << nboxes << "). "
				       << "You started with (" << amrex::ParallelDescriptor::NProcs() << ") MPI ranks, so ("
				       << amrex::ParallelDescriptor::NProcs() - nboxes << ") rank(s) will have no work on this level.\n"
#ifdef AMREX_USE_GPU
				       << "  On GPUs, consider using 1-8 boxes per GPU per level that "
					  "together fill each GPU's memory sufficiently.\n"
#endif
				       << "\n";
		}
	}

	// check that blocking_factor and max_grid_size are set to reasonable values
#ifdef AMREX_USE_GPU
	const int recommended_blocking_factor = 32;
	const int recommended_max_grid_size = 128;
#else
	const int recommended_blocking_factor = 16;
	const int recommended_max_grid_size = 64;
#endif
	int min_blocking_factor = INT_MAX;
	int min_max_grid_size = INT_MAX;
	for (int ilev = 0; ilev <= finestLevel(); ++ilev) {
		min_blocking_factor = std::min(min_blocking_factor, blocking_factor[ilev].min());
		min_max_grid_size = std::min(min_max_grid_size, max_grid_size[ilev].min());
	}
	if (min_blocking_factor < recommended_blocking_factor) {
		amrex::Print() << "\n[Warning] [Performance] The grid blocking factor (" << min_blocking_factor
			       << ") is too small for reasonable performance. It should be 32 (or "
				  "greater) when running on GPUs, and 16 (or greater) when running on "
				  "CPUs.\n";
	}
	if (min_max_grid_size < recommended_max_grid_size) {
		amrex::Print() << "\n[Warning] [Performance] The maximum grid size (" << min_max_grid_size
			       << ") is too small for reasonable performance. It should be "
				  "128 (or greater) when running on GPUs, and 64 (or "
				  "greater) when running on CPUs.\n";
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::readParameters()
{
	BL_PROFILE("AMRSimulation::readParameters()"); // NOLINT(misc-const-correctness)

	// Register physical time unit constants (yr, kyr, Myr, Gyr) so that time-valued
	// parameters can use expressions like "1.0*Myr" or "2.5*Gyr + 500*Myr".
	quokka::registerTimeUnitConstants();

	// ParmParse reads inputs from the *.inputs file
	const amrex::ParmParse pp;
	pp.query("do_tracers", do_tracers);

	EMFComputeScheme emf_compute_scheme = EMFComputeScheme::FelkerStone2018;
	EMFAvgScheme emf_avg_scheme = EMFAvgScheme::LondrilloDelZanna2004;
	if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
		amrex::ParmParse const mhd_pp("mhd");
		mhd_pp.query("emf_compute_scheme", emf_compute_scheme);
		mhd_pp.query("emf_averaging_scheme", emf_avg_scheme);
	}
	const int nghost_Riemann = MinimumHydroRiemannGhost(Physics_Traits<problem_t>::is_mhd_enabled, emf_compute_scheme, emf_avg_scheme, do_tracers != 0);
	nghost_cc_ = nghost_Riemann + 4;
	nghost_fc_ = nghost_cc_;
	setCustomGhostCells();

	// Default == true
	pp.query("show_performance_hints", showPerformanceHints_);

	// Default nsteps == INT_MAX
	pp.query("max_timesteps", maxTimesteps_);

	// Default CFL number == 0.3, set to whatever is in the file
	pp.query("cfl", cflNumber_);

	// Default CFL number for particles == 0.5, set to whatever is in the file
	pp.query("particle_cfl", particleCflNumber_);

	// Optional fixed timestep controls
	pp.queryWithParser("constant_dt", constantDt_);
	pp.queryWithParser("initial_dt", initDt_);
	pp.queryWithParser("max_dt", maxDt_);

	const int dt_override_count =
	    static_cast<int>(pp.contains("init_shrink")) + static_cast<int>(pp.contains("initial_dt")) + static_cast<int>(pp.contains("constant_dt"));
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(dt_override_count <= 1, "Specify at most one of init_shrink, initial_dt, or constant_dt in the inputs.");

	// Abort when signal speed exceeds this threshold (in code units)
	pp.query("signal_speed_abort", signalSpeedAbort_);
	pp.query("particle_speed_abort", particleSpeedAbort_);

	// Default AMR interpolation method == lincc_interp
	pp.query("amr_interpolation_method", amrInterpMethod_);

	// Default stopping time
	pp.queryWithParser("stop_time", stopTime_);

	// Default timestep cutoff (safety feature)
	pp.queryWithParser("dt_cutoff", dtCutoff_);

	// Default initial timestep shrink factor
	pp.query("init_shrink", initShrink_);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(initShrink_ > 0.0 && initShrink_ <= 1.0, "init_shrink must be in (0, 1].");

	// Default output interval
	pp.query("plotfile_interval", plotfileInterval_);

	if (pp.contains("projection_interval")) {
		amrex::Print() << "Warning: 'projection_interval' is deprecated and ignored. Use 'quokka.diagnostics' to configure projections.\n";
	}
	if (pp.contains("projection.dirs")) {
		amrex::Print() << "Warning: 'projection.dirs' is deprecated and ignored. Use 'quokka.diagnostics' to configure projections.\n";
	}

	// Default output interval
	// Default statistics interval
	pp.query("statistics_interval", statisticsInterval_);

	// Default Time interval
	pp.queryWithParser("plottime_interval", plotTimeInterval_);

	// Skip initial plotfile
	pp.query("skip_initial_plotfile", skipInitialPlotfile_);

	// Default Time interval
	pp.queryWithParser("checkpointtime_interval", checkpointTimeInterval_);

	// Default checkpoint interval
	pp.query("checkpoint_interval", checkpointInterval_);

	// Default plotfile prefix
	pp.query("plotfile_prefix", plot_file);

	// Default checkpoint prefix
	pp.query("checkpoint_prefix", chk_file);

	// Default statistics file name
	pp.query("statistics_file", stats_file);

	// Default do_reflux = 1
	pp.query("do_reflux", do_reflux);

	// Default do_subcycle = 1
	pp.query("do_subcycle", do_subcycle);

	// Default poisson_supercycle_interval = 1
	pp.query("poisson_supercycle_interval", poissonSupercycleInterval_);

	// Default Poisson solver tolerances
	pp.query("poisson_reltol", reltolPoisson_);
	pp.query("poisson_abstol", abstolPoisson_);
	pp.query("gravity_coarse_fine_order", gravityCoarseFineOrder_);
	pp.query("gravity_self_force_mode", gravitySelfForceMode_);
	pp.query("gravity_self_force_probe_file", selfForceProbeFile_);
	pp.query("gravity_self_force_probe_tol", selfForceProbeTol_);
	pp.query("gravity_self_force_remove_net_force", selfForceKernelRemoveNetForce_);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(selfForceKernelRemoveNetForce_ >= 0 && selfForceKernelRemoveNetForce_ <= 2,
					 "gravity_self_force_remove_net_force must be 0, 1 or 2");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
	    gravitySelfForceMode_ == "none" || gravitySelfForceMode_ == "exact" || gravitySelfForceMode_ == "symmetrized" ||
		gravitySelfForceMode_ == "check-symmetry" || gravitySelfForceMode_ == "probe" || gravitySelfForceMode_ == "kernel" ||
		gravitySelfForceMode_ == "kernel-check",
	    "quokka.gravity_self_force_mode must be one of: none, exact, symmetrized, check-symmetry, probe, kernel, kernel-check");
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gravityCoarseFineOrder_ >= 2 && gravityCoarseFineOrder_ <= 4, "quokka.gravity_coarse_fine_order must be 2, 3 or 4");

	// Default suppress_output = 0
	pp.query("suppress_output", suppress_output);

	// Default print_cycle_timing = 0
	pp.query("print_cycle_timing", printCycleTiming_);

	// specify this on the command-line in order to restart from a checkpoint
	// file
	pp.query("restartfile", restart_chkfile);

	// Specify derived variables to save to plotfiles
	pp.queryarr("derived_vars", derivedNames_);

	// Configure runtime-derived field providers (factory-based)
	createRuntimeDerivedFields();

	// re-grid interval
	pp.query("regrid_interval", regrid_int);

	// read density floor in g cm^-3
	pp.query("density_floor", densityFloor_);

	// a CGS hydro run without a density floor can drive the density to zero or below, so require one
	if constexpr (Physics_Traits<problem_t>::unit_system == UnitSystem::CGS && Physics_Traits<problem_t>::is_hydro_enabled) {
		if (!std::isfinite(densityFloor_) || densityFloor_ <= 0.0) {
			amrex::Abort("density_floor must be set to a finite, positive value (in g cm^-3) when hydro is enabled in CGS units!");
		}
	}

	// read temperature floor in K
	pp.query("temperature_floor", tempFloor_);

	// optional density floor expression (variables: x, y, z, base_density_floor)
	densityFloorExpr_.clear();
	pp.query("density_floor_expr", densityFloorExpr_);
	useDensityFloorParser_ = !densityFloorExpr_.empty();
	if (useDensityFloorParser_) {
		densityFloorParser_.emplace(densityFloorExpr_);
		densityFloorParser_->registerVariables({"x", "y", "z", "base_density_floor"});
		densityFloorParserExe_ = densityFloorParser_->compile<4>();
#ifdef AMREX_USE_GPU
		if (densityFloorParserExe_->m_device_executor == nullptr) {
			amrex::Abort("density_floor_expr: device parser executor is null after compile<4>()");
		}
#endif
	} else {
		densityFloorParser_.reset();
		densityFloorParserExe_.reset();
	}

	// optional external heating rate expression (variables: x, y, z, time, dt)
	heatingRateExternalExpr_.clear();
	pp.query("heating_rate_external", heatingRateExternalExpr_);
	useHeatingRateExternalParser_ = !heatingRateExternalExpr_.empty();
	if (useHeatingRateExternalParser_) {
		heatingRateExternalParser_.emplace(heatingRateExternalExpr_);
		auto symbols = heatingRateExternalParser_->symbols();
		if (!amrex::ParmParse::ParserPrefix.empty()) {
			amrex::ParmParse const parser_pp(amrex::ParmParse::ParserPrefix);
			for (auto const &symbol : symbols) {
				// `x`, `y`, `z`, `time` and `dt` are runtime parser inputs, not constants from ParmParse.
				// Available ParmParse constants are: `yr`, `kyr`, `Myr`, `Gyr`.
				if (symbol == "x" || symbol == "y" || symbol == "z" || symbol == "time" || symbol == "dt") {
					continue;
				}
				amrex::Real value = 0.0;
				if (parser_pp.query(symbol, value) != 0) {
					heatingRateExternalParser_->setConstant(symbol, value);
				}
			}
		} else {
			amrex::Abort("Internal error: ParserPrefix is empty while parsing `heating_rate_external` unit symbols (`yr`, `kyr`, `Myr`, `Gyr`). "
				     "This indicates a code regression. Please report this to Quokka maintainers and reference PR #1791. ");
		}
		heatingRateExternalParser_->registerVariables({"x", "y", "z", "time", "dt"});
		heatingRateExternalParserExe_ = heatingRateExternalParser_->compile<5>();
#ifdef AMREX_USE_GPU
		if (heatingRateExternalParserExe_->m_device_executor == nullptr) {
			amrex::Abort("heating_rate_external: device parser executor is null after compile<5>()");
		}
#endif
	} else {
		heatingRateExternalParser_.reset();
		heatingRateExternalParserExe_.reset();
	}

	// Optional debug output: spatially varying density floor
	pp.query("debug_density_floor_plot", debugDensityFloorPlot_);
	if (debugDensityFloorPlot_) {
		static constexpr char const *kDensityFloorDbgName = "density_floor_dbg";
		if (std::ranges::find(derivedNames_, kDensityFloorDbgName) == derivedNames_.end()) {
			derivedNames_.push_back(kDensityFloorDbgName);
		}
	}

	// specify maximum walltime in HH:MM:SS format
	std::string maxWalltimeInput;
	pp.query("max_walltime", maxWalltimeInput);
	// convert to seconds
	int hours = 0;
	int minutes = 0;
	int seconds = 0;
	int nargs = std::sscanf(maxWalltimeInput.c_str(), "%d:%d:%d", &hours, &minutes, &seconds); // NOLINT
	if (nargs == 3) {
		maxWalltime_ = 3600 * hours + 60 * minutes + seconds;
		amrex::Print() << std::format("Setting walltime limit to {} hours, {} minutes, {} seconds.\n", hours, minutes, seconds);
	}

	// SFH parameters
	pp.query("sfh_interval", sfh_interval_);
	pp.queryWithParser("sfh_time_interval", sfh_time_interval_);

	// IO settings (following the AMReX convention for the Amr class)
	// (Since we use AmrCore instead of Amr, we have to reimplement these.)
	amrex::ParmParse const pp_amr("amr");

	// Default max number of binary files per multifab when writing plotfiles
	pp_amr.query("plot_nfiles", plot_nfiles);

	// Default max number of binary files per multifab when writing checkpoints
	pp_amr.query("checkpoint_nfiles", checkpoint_nfiles);

	// set particle luminosity table parameters
	{
#if AMREX_SPACEDIM == 3
		amrex::ParmParse const ppp("particles");
		ppp.query("use_luminosity_table", useLuminosityTable_);
		ppp.query("rad_table", luminosityTableFilename_);
		ppp.query("rad_table_output_spacing", rad_table_output_transform_);   // legacy key (pre-rename)
		ppp.query("rad_table_output_transform", rad_table_output_transform_); // new key takes precedence
		ppp.query("split_particles_on_restart_refine", splitParticlesOnRestartRefine_);

		// if particle and radiation are enabled
		if (particleRegister_.HasRadiatingParticles() && Physics_Traits<problem_t>::is_radiation_enabled) {
			if (useLuminosityTable_) {
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!luminosityTableFilename_.empty(),
								 "When use_luminosity_table is set to true, rad_table must be specified");

				constexpr int nGroups = Physics_Traits<problem_t>::nGroups;
				amrex::Print() << "Loading luminosity table from: " << luminosityTableFilename_ << "\n";

				// Use specified spacing for luminosity values
				luminosityTables_.luminosity = quokka::DataTable<2, nGroups>::CSVReader(luminosityTableFilename_, rad_table_output_transform_);

				amrex::Print() << "Luminosity table loaded successfully.\n";
				amrex::Print() << std::format("\tTable dimensions: {} x {}\n", luminosityTables_.luminosity.size(0),
							      luminosityTables_.luminosity.size(1));
				amrex::Print() << std::format("\tNumber of outputs: {}\n", luminosityTables_.luminosity.num_outputs());

				// Validate table metadata matches expected hardcoded values
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
				    luminosityTables_.luminosity.input_name(0) == "age",
				    std::format("Luminosity table first input must be 'age', got '{}'", luminosityTables_.luminosity.input_name(0)));
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
				    luminosityTables_.luminosity.input_name(1) == "mass",
				    std::format("Luminosity table second input must be 'mass', got '{}'", luminosityTables_.luminosity.input_name(1)));
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
				    luminosityTables_.luminosity.input_unit(0) == "year",
				    std::format("Luminosity table first input unit must be 'year', got '{}'", luminosityTables_.luminosity.input_unit(0)));
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
				    luminosityTables_.luminosity.input_unit(1) == "Msun",
				    std::format("Luminosity table second input unit must be 'Msun', got '{}'", luminosityTables_.luminosity.input_unit(1)));

				// Validate all output units are "erg/s"
				for (int i = 0; i < nGroups; ++i) {
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(luminosityTables_.luminosity.output_unit(i) == "erg/s",
									 std::format("Luminosity table output unit {} must be 'erg/s', got '{}'", i,
										     luminosityTables_.luminosity.output_unit(i)));
				}

				// Stars below the lowest tabulated mass are assigned zero luminosity (see LuminosityUpdate)
				const amrex::Real table_min_mass = luminosityTables_.luminosity.coord_xlo()[1];
				amrex::Real min_mass_individual_stars = quokka::min_mass_individual_stars;
				ppp.query("min_mass_individual_stars", min_mass_individual_stars);
				if (min_mass_individual_stars < table_min_mass) {
					amrex::Print()
					    << std::format("[WARNING] particles.min_mass_individual_stars = {} Msun is below the lowest mass in the "
							   "luminosity table ({} Msun). Stars with masses below {} Msun will be assigned zero luminosity.\n",
							   min_mass_individual_stars, table_min_mass, table_min_mass);
				}

				// Set global pointer for access from particle update functions
				quokka::g_luminosity_tables_ptr<nGroups> = &luminosityTables_;
			}
		}
#endif // AMREX_SPACEDIM == 3
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::rereadRuntimeParameters()
{
	// Re-read runtime parameters to ensure they override any compile-time settings
	// This is called at the beginning of evolve() to ensure user input takes precedence
	readParameters();
}

template <typename problem_t> void AMRSimulation<problem_t>::setInitialConditions()
{
	BL_PROFILE("AMRSimulation::setInitialConditions()"); // NOLINT(misc-const-correctness)

	if (restart_chkfile.empty()) {
		// start simulation from the beginning
		const amrex::Real time = 0.0;
		InitFromScratch(time);
		AverageDown();

		postInitialization();
		if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			prepareGsdState();
		}

		if (do_tracers != 0) {
			InitParticles();
		}

#if AMREX_SPACEDIM == 3
		InitPhyParticles();
#endif // AMREX_SPACEDIM == 3

		if (checkpointInterval_ > 0) {
			WriteCheckpointFile();
		}
	} else {
		// restart from a checkpoint
		ReadCheckpointFile();
		if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			prepareGsdState();
		}
	}

#if AMREX_SPACEDIM == 3
	// Ensure consistency between particle radiation settings and luminosity data table configuration
	if constexpr (Physics_Traits<problem_t>::is_radiation_enabled) {
		if (particleRegister_.HasRadiatingParticles()) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(useLuminosityTable_ && luminosityTableFilename_.empty()),
							 "When use_luminosity_table is set to true, rad_table must be specified");
		}
	}

	calculateGpotAllLevels();
#endif // AMREX_SPACEDIM == 3

	// abort if amrex.async_out=1, it is currently broken
	if (amrex::AsyncOut::UseAsyncOut()) {
		amrex::Print() << "[ERROR] [FATAL] AsyncOut is currently broken! If you want to "
				  "run with AsyncOut anyway (THIS MAY CAUSE DATA CORRUPTION), comment "
				  "out this line in src/simulation.hpp. Aborting."
			       << std::endl; // NOLINT(performance-avoid-endl)
		amrex::Abort();
	}

	if ((plotfileInterval_ > 0 || plotTimeInterval_ > 0) && !skipInitialPlotfile_) {
		WritePlotFile();
	}

	if (statisticsInterval_ > 0) {
		WriteStatisticsFile();
	}

	// initialize diagnostics
	createDiagnostics();
	// output diagnostics
	doDiagnostics();

	// ensure that there are enough boxes per MPI rank
	if (showPerformanceHints_) {
		PerformanceHints();
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::computeTimestepAtLevel(int lev) -> amrex::ValLocPair<amrex::Real, amrex::IntVect>
{
	// compute CFL timestep on level 'lev'
	BL_PROFILE("AMRSimulation::computeTimestepAtLevel()"); // NOLINT(misc-const-correctness)

	using dtloc_t = amrex::ValLocPair<amrex::Real, amrex::IntVect>;

	// compute hydro timestep on level 'lev'
	computeMaxSignalLocal(lev);
	const amrex::Real domain_signal_max = max_signal_speed_[lev].norminf();
	const amrex::IntVect domain_signal_maxloc = max_signal_speed_[lev].maxIndex(0);
	if (signalSpeedAbort_ > 0.0 && domain_signal_max > signalSpeedAbort_) {
		const std::string abort_msg =
		    std::format("[FATAL] Maximum signal speed ({:.3e} code units) exceeded abort threshold ({:.3e} code units) on level {} at cell {}",
				domain_signal_max, signalSpeedAbort_, lev, formatIntVect(domain_signal_maxloc));
		printCellProperties(lev, domain_signal_maxloc);
		amrex::Abort(abort_msg.c_str());
	}
	const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> &dx = geom[lev].CellSizeArray();
	const amrex::Real dx_min = std::min({AMREX_D_DECL(dx[0], dx[1], dx[2])});
	// the signal speed is zero when no hyperbolic physics is enabled (e.g. self-gravity acting on
	// particles only), in which case the hydro timestep does not constrain the simulation
	dtloc_t hydro_dt{.value = std::numeric_limits<amrex::Real>::max(), .index = domain_signal_maxloc};
	if (domain_signal_max > 0.0) {
		hydro_dt.value = cflNumber_ * (dx_min / domain_signal_max);
	}

	if (verbose && domain_signal_max > 0.0) {
		amrex::Print() << std::format("...[level {}] estimated hydro timestep: {:e}\n", lev, hydro_dt.value);
		amrex::Print() << std::format("...[level {}] \thydro timestep limited at cell {} with signal speed = {:e}\n", lev,
					      formatIntVect(hydro_dt.index), domain_signal_max);
		printCellProperties(lev, hydro_dt.index);
	}

	// compute timestep based on conduction parameters
	amrex::ValLocPair<amrex::Real, amrex::IntVect> conduction_dt{.value = std::numeric_limits<amrex::Real>::max(),
								     .index = amrex::IntVect{AMREX_D_DECL(-1, -1, -1)}};
	if constexpr (Physics_Traits<problem_t>::conduction_model != ConductionModel::none) {
		if (enableConduction_ == 1) {
			auto const &state_mf = state_new_cc_[lev].const_arrays(); // MultiFab containing the cell-centered state
			quokka::conduction::FaceStateArrays const state_fc_in = quokka::conduction::MakeFaceStateArrays(state_new_fc_[lev]);

			const amrex::Real cfl = conductionCFL;
			const amrex::Real t_min = tempFloor_;
			const quokka::conduction::ConductivityParams conductivity_params = conductivityParams_;

			// Use amrex::ParReduce to find the minimum dt and its location across all GPU threads
			auto r = amrex::ParReduce(
			    amrex::TypeList<amrex::ReduceOpMin>{}, amrex::TypeList<amrex::ValLocPair<amrex::Real, amrex::IntVect>>{}, state_new_cc_[lev],
			    amrex::IntVect(0), [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) -> amrex::ValLocPair<amrex::Real, amrex::IntVect> {
				    auto const &cons = state_mf[bx];
				    auto local_state_fc = quokka::conduction::GatherFaceFields<problem_t>(state_fc_in, bx);

				    const amrex::Real rho = cons(i, j, k, HydroSystem<problem_t>::density_index);
				    const amrex::Real Eint = HydroSystem<problem_t>::ComputeInternalEnergy(cons, i, j, k, &local_state_fc);
				    auto const massScalars = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);
				    const amrex::Real T = amrex::max(t_min, quokka::EOS<problem_t>::ComputeTgasFromEint(rho, Eint, massScalars));

				    // kappa from the conductivity model; see conductivity.hpp
				    const auto kappa = quokka::conduction::EvaluateConductivity<problem_t>(rho, T, conductivity_params);
				    amrex::Real kappa_eff = kappa[0];
				    if constexpr (Physics_Traits<problem_t>::conduction_geometry == ConductionGeometry::anisotropic) {
					    // bound the largest eigenvalue of the conductivity tensor by kappa_par + kappa_perp, keeping the
					    // factor-of-2 safety margin previously used for the anisotropic scheme
					    kappa_eff = 2.0 * (kappa[0] + kappa[1]);
				    }
				    const amrex::Real heat_capacity = quokka::EOS<problem_t>::ComputeEintTempDerivative(rho, T, massScalars);
				    const amrex::Real diffusion_coefficient = kappa_eff / heat_capacity;

				    // Avoid division by zero for unphysical states
				    amrex::Real cell_dt = std::numeric_limits<amrex::Real>::max();
				    if (diffusion_coefficient > 0.0) {
					    cell_dt = cfl * (dx_min * dx_min) / diffusion_coefficient;
				    }

				    return {.value = cell_dt, .index = amrex::IntVect{AMREX_D_DECL(i, j, k)}};
			    });

			// Extract the global reduction results
			conduction_dt = r;
			amrex::ParallelAllReduce::Min(conduction_dt, amrex::ParallelContext::CommunicatorSub());

			if (verbose) {
				amrex::Print() << std::format("...[level {}] \testimated conduction timestep: {:e}\n", lev, conduction_dt.value);
				amrex::Print() << std::format("...[level {}] \tconduction timestep limited at cell {}\n", lev,
							      formatIntVect(conduction_dt.index));
			}
		}
	}

	// compute maximum particle speed on level 'lev'
	amrex::ValLocPair<amrex::Real, amrex::IntVect> particle_dt{.value = std::numeric_limits<amrex::Real>::max(),
								   .index = amrex::IntVect{AMREX_D_DECL(-1, -1, -1)}};
#if AMREX_SPACEDIM == 3
	if (particleRegister_.HasMassiveParticles()) {
		const amrex::ValLocPair<amrex::Real, amrex::RealVect> max_particle_speed = particleRegister_.computeMaxParticleSpeed(lev);
		AMREX_ALWAYS_ASSERT(!std::isnan(max_particle_speed.value));
		AMREX_ALWAYS_ASSERT(std::isfinite(max_particle_speed.value));
		if (particleSpeedAbort_ > 0.0 && max_particle_speed.value > particleSpeedAbort_) {
			const std::string abort_msg = std::format(
			    "[FATAL] Maximum particle speed ({:.3e} code units) exceeded abort threshold ({:.3e} code units) on level {} at position {}",
			    max_particle_speed.value, particleSpeedAbort_, lev, formatRealVect(max_particle_speed.index));
			amrex::Abort(abort_msg.c_str());
		}
		// avoid division by zero by only computing dt if max_particle_speed is not too small
		// (when no hyperbolic physics is enabled, hydro_dt is unconstrained and the cutoff is zero)
		if (max_particle_speed.value > 1e-5 * (dx_min / hydro_dt.value)) {
			particle_dt.value = particleCflNumber_ * (dx_min / max_particle_speed.value);
		}
		if (verbose) {
			amrex::Print() << std::format("...[level {}] estimated particle timestep: {:e}\n", lev, particle_dt.value);
			amrex::Print() << std::format("...[level {}] \tmax particle velocity: {:e}\n", lev, max_particle_speed.value);
			amrex::Print() << std::format("...[level {}] \tparticle timestep limited at position {}\n", lev,
						      formatRealVect(max_particle_speed.index));
		}
	}
#endif

	// compute minimum timestep
	std::vector<dtloc_t *> dts = {&hydro_dt, &conduction_dt, &particle_dt};
	auto *const dt_min_ptr = *std::min_element(dts.begin(), dts.end(), [](dtloc_t *const p1, dtloc_t *const p2) { return p1->value < p2->value; });

	// N.B. this must be checked here: computeTimestep() clips dt to 1.1 * dt_[lev], which turns an
	// unconstrained timestep into a large-but-finite one that no later check can recognise
	const bool timestep_is_constrained = dt_min_ptr->value < std::numeric_limits<amrex::Real>::max();
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(timestep_is_constrained || constantDt_ > 0.0 || maxDt_ < std::numeric_limits<amrex::Real>::max(),
					 "No enabled physics module constrains the timestep! Set constant_dt or max_dt in the inputs file.");

	if (verbose && timestep_is_constrained) {
		// print the physics that limits the timestep
		if (dt_min_ptr == &hydro_dt) {
			amrex::Print() << std::format("...[level {}] timestep limited by HYDRO\n", lev);
		} else if (dt_min_ptr == &particle_dt) {
			amrex::Print() << std::format("...[level {}] timestep limited by PARTICLES\n", lev);
		} else if (dt_min_ptr == &conduction_dt) {
			amrex::Print() << std::format("...[level {}] timestep limited by CONDUCTION\n", lev);
		}
	}

	return *dt_min_ptr;
}

template <typename problem_t> void AMRSimulation<problem_t>::computeTimestep()
{
	BL_PROFILE("AMRSimulation::computeTimestep()"); // NOLINT(misc-const-correctness)

	// compute candidate timestep dt_tmp on each level
	amrex::Vector<amrex::Real> dt_tmp(finest_level + 1);
	for (int level = 0; level <= finest_level; ++level) {
		dt_tmp[level] = computeTimestepAtLevel(level).value;
	}

	// limit change in timestep on each level
	constexpr amrex::Real change_max = 1.1;

	for (int level = 0; level <= finest_level; ++level) {
		dt_tmp[level] = std::min(dt_tmp[level], change_max * dt_[level]);
	}

	// set default subcycling pattern
	if (do_subcycle == 1) {
		for (int lev = 1; lev <= max_level; ++lev) {
			nsubsteps[lev] = MaxRefRatio(lev - 1);
		}
	}

	// compute root level timestep given nsubsteps
	amrex::Real dt_0 = dt_tmp[0];
	int level_that_sets_dt_0 = 0; // keep track of which level sets the min dt
	amrex::Long n_factor = 1;

	for (int level = 0; level <= finest_level; ++level) {
		n_factor *= nsubsteps[level];

		auto effective_factor = static_cast<amrex::Real>(n_factor);
		if (enableConduction_ == 1) {
			// Conduction timestep scales as dx^2, so we need to use n_factor^2 here instead of n_factor.
			effective_factor = static_cast<amrex::Real>(n_factor) * static_cast<amrex::Real>(n_factor);
		}

		const amrex::Real dt_0_old = dt_0; // save old dt_0
		dt_0 = std::min(dt_0, effective_factor * dt_tmp[level]);
		if (dt_0 < dt_0_old) {
			// level 'level' has now set the timestep
			level_that_sets_dt_0 = level;
		}

		dt_0 = std::min(dt_0, maxDt_); // limit to maxDt_

		if (tNew_[level] == 0.0) { // first timestep
			dt_0 = std::min(dt_0, initDt_);
		}
		if (constantDt_ > 0.0) { // use constant timestep if set
			dt_0 = constantDt_;
		}
	}

	if (tNew_[0] == 0.0) { // shrink the initial timestep if requested
		dt_0 *= initShrink_;
	}

	if (verbose) {
		amrex::Print() << "...coarse timestep set by level " << level_that_sets_dt_0 << "\n";
	}

	// Limit dt to avoid overshooting stop_time
	const amrex::Real eps = 1.e-3 * dt_0;

	if (tNew_[0] + dt_0 > stopTime_ - eps) {
		dt_0 = stopTime_ - tNew_[0];
	}

	// assign timesteps on each level
	dt_[0] = dt_0;

	for (int level = 1; level <= finest_level; ++level) {
		dt_[level] = dt_[level - 1] / nsubsteps[level];
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::getWalltime() -> amrex::Real
{
	const static amrex::Real start_time = amrex::ParallelDescriptor::second(); // initialized on first call
	const amrex::Real time = amrex::ParallelDescriptor::second();
	return time - start_time;
}

template <typename problem_t> auto AMRSimulation<problem_t>::getCycleWalltime() -> amrex::Real
{
	static amrex::Real start_time = amrex::ParallelDescriptor::second(); // initialized on first call
	const amrex::Real current_time = amrex::ParallelDescriptor::second();
	const amrex::Real elapsed_time = current_time - start_time;
	start_time = current_time;
	return elapsed_time;
}

template <typename problem_t> void AMRSimulation<problem_t>::evolve()
{
	BL_PROFILE("AMRSimulation::evolve()"); // NOLINT(misc-const-correctness)

	AMREX_ALWAYS_ASSERT(areInitialConditionsDefined_);

	// Re-read runtime parameters to ensure they override any compile-time settings
	// set in problem_main(). This ensures user input always takes precedence.
	rereadRuntimeParameters();

	amrex::Real cur_time = tNew_[0];
	int last_statistics_step = 0;
	int last_plot_file_step = 0;
	int last_chk_file_step = 0;

	double next_plot_file_time = 0;
	if (plotTimeInterval_ > 0) {
		// We have one plotfile at the start of the simulation, so we set next_plot_file_time to plotTimeInterval_
		next_plot_file_time = plotTimeInterval_;
		while (next_plot_file_time < cur_time) {
			// advance next_plot_file_time until it is >= cur_time
			// this is needed for restarts
			next_plot_file_time += plotTimeInterval_;
		}
	}
	double next_chk_file_time = 0;
	if (checkpointTimeInterval_ > 0) {
		while (next_chk_file_time < cur_time) {
			// advance next_chk_file_time until it is >= cur_time
			// this is needed for restarts
			next_chk_file_time += checkpointTimeInterval_;
		}
	}

	const int ncomp_cc = Physics_Indices<problem_t>::nvarTotal_cc;

	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &dx0 = geom[0].CellSizeArray();
	amrex::Real const vol = AMREX_D_TERM(dx0[0], *dx0[1], *dx0[2]);
	amrex::Vector<amrex::Real> init_sum_cons(ncomp_cc);
	for (int n = 0; n < ncomp_cc; ++n) {
		const int lev = 0;
		init_sum_cons[n] = state_new_cc_[lev].sum(n) * vol;
	}

	getWalltime(); // initialize start_time

	// Main time loop
	int step = istep[0];
	for (; step < maxTimesteps_ && cur_time < stopTime_; ++step) {

		if (suppress_output == 0) {
			amrex::Print() << "\nCoarse STEP " << step + 1 << " at t = " << cur_time << " (" << (cur_time / stopTime_) * 100. << "%) starts ";
		}

		amrex::ParallelDescriptor::Barrier(); // synchronize all MPI ranks

		if (suppress_output == 0) {
			// output per-cycle timing
			if (printCycleTiming_ == 1) {
				amrex::Real elapsed_sec = getCycleWalltime();
				amrex::Print() << "(cycle time: " << elapsed_sec << " s) ...\n";
			} else {
				amrex::Print() << "...\n";
			}
		}

		// With synchronized AMR timesteps, regrid before computing dt so newly
		// created fine levels participate in the timestep constraint.
		if (do_subcycle == 0) {
			regridIfNeeded(0, cur_time);
		}

		computeTimestep();

		// Check for timestep drop (safety feature)
		if (dtCutoff_ > 0.0) {
			const amrex::Real dt_min_allowed = dtCutoff_ * cur_time;
			if ((cur_time > 0.0) && (dt_[0] < dt_min_allowed)) {
				amrex::Print() << "ERROR: Timestep has dropped below cutoff threshold!\n";
				amrex::Print() << "Current time: " << cur_time << "\n";
				amrex::Print() << "Current timestep: " << dt_[0] << "\n";
				amrex::Print() << "Minimum allowed timestep: " << dt_min_allowed << "\n";
				amrex::Print() << "dt_cutoff parameter: " << dtCutoff_ << "\n";
				amrex::Print() << "This may indicate a stability issue in the simulation.\n";
				amrex::Abort("Timestep drop detected - aborting simulation for safety");
			}
		}

		// do user-specified calculations before the level update
		computeBeforeTimestep();

#if AMREX_SPACEDIM == 3
		if constexpr (Particle_Traits<problem_t>::particle_switch != ParticleSwitch::None) {
			// do particle leapfrog (first kick at time t)
			if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
				kickParticlesAllLevels(dt_[0]);
			}
		}
#endif

		// hyperbolic advance over all levels
		// (N.B. when AMR is enabled, regridding may happen during this function!)
		// Particle redistribution is done here.
		int lev = 0;		 // coarsest level
		const int iteration = 1; // this is the first call to advance level 'lev'
		timeStepWithSubcycling(lev, cur_time, iteration);

#if AMREX_SPACEDIM == 3
		if constexpr (Particle_Traits<problem_t>::particle_switch != ParticleSwitch::None) {
			if (particleRegister_.HasMassiveParticles()) {
				// drift particles from t to (t + dt)
				// N.B.: MUST be done *before* Poisson solve at new time!
				particleRegister_.driftParticlesAllLevels(dt_[0], finest_level);
			}
		}
#endif

		// elliptic solve over entire AMR grid (post-timestep)
		ellipticSolveAllLevels(dt_[0]);

		// do particle leapfrog (second kick at t + dt)
#if AMREX_SPACEDIM == 3
		if constexpr (Particle_Traits<problem_t>::particle_switch != ParticleSwitch::None) {
			if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
				kickParticlesAllLevels(dt_[0]);
			}

			// Stellar evolution and SN deposition; only apply to star particles
			// Update particle properties (e.g., luminosity) before particle-mesh interaction
			particleRegister_.updateParticleProperties(cur_time, dt_[0]);

			// TODO(cch): Need to take care of AMR subcycling
			particleMeshInteraction(cur_time, dt_[0]);

			// Use the new type-aware particle destruction method
			// TODO(cch): Need to take care of AMR subcycling
			particleRegister_.destroyParticles(0, cur_time, dt_[0]);
		}
#endif

		cur_time += dt_[0];
		++cycleCount_;
		computeAfterTimestep();

#if AMREX_SPACEDIM == 3
		// Compute SFH if interval is reached
		if ((sfh_interval_ > 0 && (step + 1) % sfh_interval_ == 0) || (sfh_time_interval_ > 0 && cur_time - last_sfh_time_ >= sfh_time_interval_)) {
			particleRegister_.updateSFH(step + 1, cur_time);
			last_sfh_time_ = cur_time;
		}
#endif // AMREX_SPACEDIM == 3

		// sync up time (to avoid roundoff error)
		for (lev = 0; lev <= finest_level; ++lev) {
			AMREX_ALWAYS_ASSERT(std::abs((tNew_[lev] - cur_time) / cur_time) < 1e-10);
			tNew_[lev] = cur_time;
		}

		if (statisticsInterval_ > 0 && (step + 1) % statisticsInterval_ == 0) {
			last_statistics_step = step + 1;
			WriteStatisticsFile();
		}

		if (plotfileInterval_ > 0 && (step + 1) % plotfileInterval_ == 0) {
			last_plot_file_step = step + 1;
			WritePlotFile();
		}

#if AMREX_SPACEDIM == 3
		// print particle statistics
		if constexpr (Particle_Traits<problem_t>::particle_switch != ParticleSwitch::None) {
			if (quokka::particle_verbose > 0) {
				particleRegister_.printParticleStatistics();
			}
		}
#endif // AMREX_SPACEDIM == 3

		// write diagnostics
		doDiagnostics();

		// Writing Plot files at time intervals
		if (plotTimeInterval_ > 0 && next_plot_file_time <= cur_time) {
			next_plot_file_time += plotTimeInterval_;
			if (last_plot_file_step != step + 1) {
				last_plot_file_step = step + 1;
				WritePlotFile();
			}
		}

		// Forced plotfile output via sentinel file
		const std::filesystem::path sentinel_path{"outputNow"};
		bool force_plotfile_now = false;
		if (amrex::ParallelDescriptor::IOProcessor()) {
			std::error_code exists_ec;
			force_plotfile_now = std::filesystem::exists(sentinel_path, exists_ec) && !exists_ec;
			if (exists_ec) {
				amrex::Print() << "[WARNING] Could not check for '" << sentinel_path.string() << "': " << exists_ec.message() << '\n';
				force_plotfile_now = false;
			}
		}
		int force_plotfile_flag = force_plotfile_now ? 1 : 0;
		amrex::ParallelDescriptor::Bcast(&force_plotfile_flag, 1, amrex::ParallelDescriptor::IOProcessorNumber());
		force_plotfile_now = (force_plotfile_flag == 1);

		if (force_plotfile_now) {
			if (last_plot_file_step != step + 1) {
				last_plot_file_step = step + 1;
				WritePlotFile();
			}
			if (amrex::ParallelDescriptor::IOProcessor()) {
				std::error_code remove_ec;
				if (!std::filesystem::remove(sentinel_path, remove_ec) && remove_ec) {
					amrex::Print()
					    << "[WARNING] Failed to remove sentinel '" << sentinel_path.string() << "': " << remove_ec.message() << '\n';
				}
			}
		}

		// IMPORTANT: this MUST be written *after* the plotfile to avoid corruption:
		// 	https://github.com/quokka-astro/quokka/issues/554
		if (checkpointTimeInterval_ > 0 && next_chk_file_time <= cur_time) {
			next_chk_file_time += checkpointTimeInterval_;
			if (last_chk_file_step != step + 1) {
				last_chk_file_step = step + 1;
				WriteCheckpointFile();
			}
		}

		// IMPORTANT: this MUST be written *after* the plotfile to avoid corruption:
		// 	https://github.com/quokka-astro/quokka/issues/554
		if (checkpointInterval_ > 0 && (step + 1) % checkpointInterval_ == 0) {
			if (last_chk_file_step != step + 1) {
				last_chk_file_step = step + 1;
				WriteCheckpointFile();
			}
		}

		// Forced checkpoint output via sentinel file
		const std::filesystem::path checkpoint_sentinel{"checkpointNow"};
		bool force_checkpoint_now = false;
		if (amrex::ParallelDescriptor::IOProcessor()) {
			std::error_code chk_exists_ec;
			force_checkpoint_now = std::filesystem::exists(checkpoint_sentinel, chk_exists_ec) && !chk_exists_ec;
			if (chk_exists_ec) {
				amrex::Print() << "[WARNING] Could not check for '" << checkpoint_sentinel.string() << "': " << chk_exists_ec.message() << '\n';
				force_checkpoint_now = false;
			}
		}
		int force_checkpoint_flag = force_checkpoint_now ? 1 : 0;
		amrex::ParallelDescriptor::Bcast(&force_checkpoint_flag, 1, amrex::ParallelDescriptor::IOProcessorNumber());
		force_checkpoint_now = (force_checkpoint_flag == 1);

		if (force_checkpoint_now && last_chk_file_step != step + 1) {
			last_chk_file_step = step + 1;
			WriteCheckpointFile();
			if (amrex::ParallelDescriptor::IOProcessor()) {
				std::error_code remove_ec;
				if (!std::filesystem::remove(checkpoint_sentinel, remove_ec) && remove_ec) {
					amrex::Print()
					    << "[WARNING] Failed to remove sentinel '" << checkpoint_sentinel.string() << "': " << remove_ec.message() << '\n';
				}
			}
		}

		if (cur_time >= stopTime_ - 1.e-6 * dt_[0]) {
			// we have reached stopTime_
			break;
		}

		if (maxWalltime_ > 0 && getWalltime() > std::max(0.9 * maxWalltime_, static_cast<double>(maxWalltime_ - 300))) {
			// we have exceeded the walltime limit
			break;
		}
	}

	// Print final simulation time
	if (suppress_output == 0) {
		if (stopTime_ > 0.0) {
			amrex::Print() << "\nSimulation ended at t = " << cur_time << " (" << (cur_time / stopTime_) * 100. << "%)\n";
		} else {
			amrex::Print() << "\nSimulation ended at t = " << cur_time << "\n";
		}
	}

	if (step == 0) {
		amrex::Print() << "No cell updates performed!\n";
		return;
	}

	amrex::Real elapsed_sec = getWalltime();

	// compute reference solution (if it's a test problem)
	computeAfterEvolve(init_sum_cons);

	// compute conservation error
	for (int n = 0; n < ncomp_cc; ++n) {
		amrex::Real const final_sum = state_new_cc_[0].sum(n) * vol;
		amrex::Real const abs_err = (final_sum - init_sum_cons[n]);
		if (suppress_output == 0) {
			amrex::Print() << "Initial " << componentNames_cc_[n] << " = " << init_sum_cons[n] << '\n';
			amrex::Print() << "\tabsolute conservation error = " << abs_err << '\n';
			if (init_sum_cons[n] != 0.0) {
				amrex::Real const rel_err = abs_err / init_sum_cons[n];
				amrex::Print() << "\trelative conservation error = " << rel_err << '\n';
			}
			amrex::Print() << '\n';
		}
	}

	// compute zone-cycles/sec
	const int IOProc = amrex::ParallelDescriptor::IOProcessorNumber();
	amrex::ParallelDescriptor::ReduceRealMax(elapsed_sec, IOProc);
	if (suppress_output == 0) {
		const double microseconds_per_update = 1.0e6 * elapsed_sec / cellUpdates_;
		const double megaupdates_per_second = 1.0 / microseconds_per_update;
		amrex::Print() << "Performance figure-of-merit: " << microseconds_per_update << " μs/zone-update [" << megaupdates_per_second
			       << " Mupdates/s]\n";
		for (int lev = 0; lev <= max_level; ++lev) {
			amrex::Print() << "Zone-updates on level " << lev << ": " << cellUpdatesEachLevel_[lev] << "\n";
		}
		amrex::Print() << '\n';
	}

	// write final plotfile
	if ((plotfileInterval_ > 0 || plotTimeInterval_ > 0) && istep[0] > last_plot_file_step) {
		WritePlotFile();
	}

	// write final statistics
	if (statisticsInterval_ > 0 && istep[0] > last_statistics_step) {
		WriteStatisticsFile();
	}

	// write final checkpoint
	if (checkpointInterval_ > 0 && istep[0] > last_chk_file_step) {
		WriteCheckpointFile();
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::calculateGpotAllLevels()
{
#if AMREX_SPACEDIM == 3
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		if (do_subcycle == 1) { // not supported
			amrex::Abort("Poisson solve is not support when AMR subcycling is enabled! You must set do_subcycle = 0.");
		}

		BL_PROFILE_REGION("GravitySolver"); // NOLINT(misc-const-correctness)

		phi.resize(finest_level + 1);
		amrex::Vector<amrex::MultiFab> rhs(finest_level + 1);
		constexpr int nghost_phi = 1;
		constexpr int nghost_deposit = 1; // CIC deposition requires 1 ghost cell
		constexpr int nghost_drift = 1;	  // particle can drift up to 1 cell
		constexpr int nghost_rhs = nghost_deposit + nghost_drift;
		constexpr int ncomp = 1;
		amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();

		for (int lev = 0; lev <= finest_level; ++lev) {
			phi[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			rhs[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			phi[lev].setVal(0); // set initial guess to zero
			rhs[lev].setVal(0);
		}

		for (int lev = 0; lev <= finest_level; ++lev) {
			fillPoissonRhsAtLevel(rhs[lev], lev);
			AMREX_ALWAYS_ASSERT(!rhs[lev].contains_nan());
			rhs_min = std::min(rhs_min, rhs[lev].min(0));
		}

		// deposit particle mass from all particles that have mass into rhs by accumulation
		if constexpr (Particle_Traits<problem_t>::particle_switch != ParticleSwitch::None) {
			if (particleRegister_.HasMassiveParticles()) {
				// create temporary buffer for mass deposition
				// The buffer needs an extra component for the count (last component)
				amrex::Vector<amrex::MultiFab> rhs_buffer(finest_level + 1);
				for (int lev = 0; lev <= finest_level; ++lev) {
					rhs_buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
					rhs_buffer[lev].setVal(0);
				}

				// deposit mass into temporary buffer
				particleRegister_.depositMass(amrex::GetVecOfPtrs(rhs_buffer), finest_level, Gconst_);

				// apply roundoff to buffer before adding to rhs
				for (int lev = 0; lev <= finest_level; ++lev) {
					quokka::ParticleUtils::roundoffMultiFab(rhs_buffer[lev]);
				}

				// add buffer to rhs
				for (int lev = 0; lev <= finest_level; ++lev) {
					amrex::MultiFab::Add(rhs[lev], rhs_buffer[lev], 0, 0, ncomp, 0);
				}
			}
		}

		// check for NaN
		for (int lev = 0; lev <= finest_level; ++lev) {
			AMREX_ALWAYS_ASSERT(!rhs[lev].contains_nan());
		}

		solvePoissonSystem(rhs, phi, rhs_min, verbose != 0);
	}
#endif // AMREX_SPACEDIM == 3
}

// Solve grad^2 phi = rhs on the AMR hierarchy with the problem's gravity boundary conditions.
// Factored out of calculateGpotAllLevels so that the self-force correction can reuse exactly
// the same discrete operator for its single-particle solves.
template <typename problem_t>
void AMRSimulation<problem_t>::solvePoissonSystem(amrex::Vector<amrex::MultiFab> &rhs, amrex::Vector<amrex::MultiFab> &phi_out, amrex::Real rhs_min,
						  bool verbose_solve)
{
#if AMREX_SPACEDIM == 3
	{
		// Analyze boundary conditions for each dimension
		amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> bc_lo;
		amrex::Array<amrex::LinOpBCType, AMREX_SPACEDIM> bc_hi;
		int num_periodic_dims = 0;
		std::string bc_description = "Gravity BCs: ";

		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			std::string dim_name;
			if (idim == 0) {
				dim_name = "x";
			} else if (idim == 1) {
				dim_name = "y";
			} else {
				dim_name = "z";
			}

			if (geom[0].isPeriodic(idim)) {
				bc_lo[idim] = amrex::LinOpBCType::Periodic;
				bc_hi[idim] = amrex::LinOpBCType::Periodic;
				num_periodic_dims++;
				bc_description += dim_name + ":periodic ";
			} else {
				// Use homogeneous Dirichlet (phi = 0) for non-periodic dimensions
				bc_lo[idim] = amrex::LinOpBCType::Dirichlet;
				bc_hi[idim] = amrex::LinOpBCType::Dirichlet;
				bc_description += dim_name + ":Dirichlet ";
			}
		}

		if (verbose_solve) {
			amrex::Print() << bc_description << "\n";
		}

		// Determine solver type: use MLMG if any dimension is periodic, otherwise OpenBCSolver
		const bool use_mlmg_solver = (num_periodic_dims > 0);

		if (use_mlmg_solver) {
			// Use MLMG solver with mixed/periodic boundary conditions
			if (verbose_solve) {
				if (num_periodic_dims == 3) {
					amrex::Print() << "Using MLMG solver with fully periodic boundaries...\n\n";
				} else {
					amrex::Print() << "Using MLMG solver with mixed periodic/Dirichlet boundaries...\n\n";
				}
			}

			// Create MLPoisson linear operator with proper LPInfo for AMR
			amrex::LPInfo info;
			info.setDeterministic(true); // Enable deterministic mode for bitwise reproducibility
			// For AMR problems, we need to ensure proper coarsening
			if (finest_level > 0) {
				info.setAgglomeration(false); // Disable agglomeration for AMR
				info.setConsolidation(false); // Disable consolidation for AMR
			}

			amrex::MLPoisson mlpoisson(Geom(0, finest_level), boxArray(0, finest_level), DistributionMap(0, finest_level), info);

			// Set the mixed boundary conditions (already computed above)
			mlpoisson.setDomainBC(bc_lo, bc_hi);

			// Order of the coarse/fine ghost-cell extrapolation (see gravityCoarseFineOrder_).
			mlpoisson.setMaxOrder(gravityCoarseFineOrder_);

			// Set level boundary conditions for each AMR level
			for (int lev = 0; lev <= finest_level; ++lev) {
				// For gravity problems with mixed BCs, we don't need to specify Dirichlet values
				// MLMG will automatically handle the gauge freedom and find a solution
				// The gravitational force F = -∇φ is gauge invariant (independent of φ + constant)
				mlpoisson.setLevelBC(lev, nullptr);
			}

			// Create MLMG solver
			amrex::MLMG mlmg(mlpoisson);
			if (verbose_solve) {
				mlmg.setVerbose(1);
				mlmg.setBottomVerbose(0);
			}

			// Set solver parameters optimized for gravity problems
			// mlmg.setMaxIter(200);
			// mlmg.setBottomMaxIter(200);

			// MLMG automatically handles solvability constraints for singular problems
			// (periodic boundaries with no Dirichlet conditions). The linear operator
			// automatically detects singular problems and applies the necessary corrections
			// through the getSolvabilityOffset() and fixSolvabilityByOffset() methods.
			// No manual RHS mean subtraction is needed.

			// Solve the system.
			// NOTE: Because phi[lev] has exactly nghost_phi=1 ghost cell (matching MLMG's
			// internal ng_sol=IntVect(1)), MLMG aliases its working solution directly to
			// phi[lev] rather than making a copy (AMReX_MLMG.H::prepareForSolve). MLMG
			// does fill phi ghost cells internally during V-cycle iterations via
			// MLLinOp::applyBC, but it does NOT perform an explicit ghost cell fill after
			// the solve completes:
			//   - MLPoisson does not override postSolve(), so it is a no-op.
			//   - final_fill_bc defaults to 0, giving ng_back = IntVect(0).
			//   - Since sol is aliased, the LocalCopy back to a_sol is skipped entirely.
			// Therefore, after mlmg.solve() returns, the physical-boundary ghost cells of
			// phi[lev] are in an undefined state and must be filled explicitly by the
			// caller before use (see kickParticlesAllLevels).
			amrex::Real abstol = abstolPoisson_ * std::abs(rhs_min);
			amrex::Real final_resnorm = mlmg.solve(amrex::GetVecOfPtrs(phi_out), amrex::GetVecOfConstPtrs(rhs), reltolPoisson_, abstol);

			// Check convergence
			if (verbose_solve) {
				amrex::Print() << "MLMG converged with final residual norm: " << final_resnorm << "\n";
			}
		} else {
			// Use OpenBC solver for open boundary conditions
			if (verbose_solve) {
				amrex::Print() << "Doing Poisson solve with open boundaries using OpenBCSolver...\n\n";
			}

			amrex::LPInfo openbc_info;
			openbc_info.setDeterministic(true); // Enable deterministic mode for bitwise reproducibility
			amrex::OpenBCSolver poissonSolver(Geom(0, finest_level), boxArray(0, finest_level), DistributionMap(0, finest_level), openbc_info);
			if (verbose_solve) {
				poissonSolver.setVerbose(1);
				poissonSolver.setBottomVerbose(0);
			}

			amrex::Real abstol = abstolPoisson_ * rhs_min;
			poissonSolver.solve(amrex::GetVecOfPtrs(phi_out), amrex::GetVecOfConstPtrs(rhs), reltolPoisson_, abstol);
		}

		if (verbose_solve) {
			amrex::Print() << "\n";
		}

		// check for NaN
		for (int lev = 0; lev <= finest_level; ++lev) {
			// NOTE: this fails when multiple levels are fully refined when open boundary condition is used.
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!phi_out[lev].contains_nan(), std::format("NaN detected in phi at level {} after Poisson solve", lev));
		}
	}
#endif // AMREX_SPACEDIM == 3
}

template <typename problem_t> void AMRSimulation<problem_t>::gravAccelAllLevels(const amrex::Real dt)
{
#if AMREX_SPACEDIM == 3
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {

		BL_PROFILE_REGION("GravitySolver"); // NOLINT(misc-const-correctness)

		// add gravitational acceleration to hydro state (using operator splitting)
		for (int lev = 0; lev <= finest_level; ++lev) {
			applyPoissonGravityAtLevel(phi[lev], lev, dt);
		}
	}
#endif
}

template <typename problem_t> void AMRSimulation<problem_t>::ellipticSolveAllLevels(const amrex::Real dt)
{
#if AMREX_SPACEDIM == 3
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		if (poissonSupercycleInterval_ > 1) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(regrid_int <= 0, "Poisson supercycling is only allowed for static meshes!");
		}
		if (istep[0] % poissonSupercycleInterval_ == 0) {
			// do Poisson solve every poissonSupercycleInterval_ coarse steps
			calculateGpotAllLevels();
		}
		// this must be done every step
		gravAccelAllLevels(dt);
	}
#endif
}

#if AMREX_SPACEDIM == 3
// GPU functor used by GpuBndryFuncFab to fill ghost cells of the gravitational potential phi
// at non-periodic physical domain boundaries.
//
// AMReX calling convention (AMReX_PhysBCFunct.H, GpuBndryFuncFab::ccfcdoit):
//   1. PhysBCFunct::operator() skips all FABs whose grown box lies entirely inside a "grown
//      domain" (gdomain) that is expanded in periodic dimensions. Only FABs that protrude
//      beyond a non-periodic face trigger the fill.
//   2. For each ghost cell in the non-periodic boundary region, FilccCell (AMReX_FilCC_3D_C.H)
//      is called first. FilccCell handles foextrap, hoextrap, reflect_even/odd automatically,
//      but falls through to default:{break;} for ext_dir — doing nothing.
//   3. This functor (f_user) is then called to provide the final value for ext_dir cells.
//
// Which cells are NOT touched by this functor:
//   - Interior ghost cells between neighboring boxes: filled by FillBoundary via MPI copy.
//   - Periodic-boundary ghost cells (x, y in TallBoxSf): filled by FillBoundary with periodicity.
//   - Edge/corner cells where a periodic face meets a non-periodic face: gdomain is already
//     grown in periodic dims, so these produce empty intersections and are never visited.
//   - Coarse-fine boundary ghost cells on fine levels: handled by FillPatchTwoLevels
//     interpolation, not by this functor.
//
// We set phi = 0 here, consistent with the homogeneous Dirichlet BC (phi = 0) that the MLMG
// Poisson solver enforces at non-periodic boundaries.
struct setFunctorParticleAccel {
	AMREX_GPU_DEVICE void operator()(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, const int &dcomp, const int &numcomp,
					 amrex::GeometryData const &geom, const amrex::Real &time, const amrex::BCRec *bcr, int bcomp,
					 const int &orig_comp) const
	{
		amrex::ignore_unused(geom, time, bcr, bcomp, orig_comp);
		for (int n = 0; n < numcomp; ++n) {
			dest(iv, dcomp + n) = 0.0;
		}
	}
};

// Build the cell-centred acceleration field accel = -grad(phi_src) on level lev, filling the
// ghost cells of phi_src the same way for every caller. Factored out of kickParticlesAllLevels
// so the self-force correction gathers its acceleration through an identical code path.
template <typename problem_t>
void AMRSimulation<problem_t>::computeAccelFromPhi(int lev, amrex::Vector<amrex::MultiFab> &phi_src, amrex::MultiFab &accel_cc, const int nghost_acc)
{
	{
		const int nghost_phi = nghost_acc + 1; // Need extra ghost cell for centered difference

		// Create potential MultiFab with sufficient ghost cells for gradient computation.
		// phi_extended has nghost_phi=3 ghost cells; phi_src[lev] only has 1 (from the Poisson
		// solve). We must fill all ghost cells of phi_extended ourselves — MLMG leaves the
		// physical-boundary ghost cells of phi_src[lev] in an undefined state after the solve
		// (see the comment in calculateGpotAllLevels for details).
		amrex::MultiFab phi_extended(boxArray(lev), DistributionMap(lev), 1, nghost_phi);

		// Use the hydro BCRec (ext_dir in non-periodic dimensions) so that PhysBCFunct
		// identifies which boundaries are non-periodic and routes them to our functor.
		amrex::Vector<amrex::BCRec> phiBC(1);
		for (int i = 0; i < AMREX_SPACEDIM; ++i) {
			phiBC[0].setLo(i, BCs_cc_[Physics_Indices<problem_t>::hydroFirstIndex].lo(i));
			phiBC[0].setHi(i, BCs_cc_[Physics_Indices<problem_t>::hydroFirstIndex].hi(i));
		}
		amrex::GpuBndryFuncFab<setFunctorParticleAccel> boundaryFunctor(setFunctorParticleAccel{});

		if (lev == 0) {
			// Step 1: copy valid cells from phi_src[lev] (0 ghost cells).
			//         Ghost cells of phi_extended are left uninitialized here.
			amrex::MultiFab::Copy(phi_extended, phi_src[lev], 0, 0, 1, 0);

			// Step 2: FillBoundary fills ghost cells that can be satisfied by neighboring data:
			//   - Interior ghost cells (between boxes on different MPI ranks): MPI copy.
			//   - Periodic-boundary ghost cells (e.g. x, y in TallBoxSf): periodic wrapping.
			//   - Non-periodic physical-boundary ghost cells (e.g. z): NOT filled here.
			phi_extended.FillBoundary(geom[lev].periodicity());

			// Step 3: PhysBCFunct fills the remaining ghost cells at non-periodic physical
			//         boundaries via setFunctorParticleAccel (phi = 0).
			//         PhysBCFunct skips all FABs that lie entirely inside a "grown domain"
			//         expanded in periodic dimensions — only FABs touching the non-periodic
			//         faces are processed (see setFunctorParticleAccel for full details).
			amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setFunctorParticleAccel>> phiBdryFunct(geom[lev], phiBC, boundaryFunctor);
			phiBdryFunct(phi_extended, 0, 1, phi_extended.nGrowVect(), 0., 0);
		} else {
			// Fine level: FillPatchTwoLevels handles all three ghost cell sources:
			//   1. Coarse-fine boundaries: interpolated from the coarse level via quadratic_interp.
			//      FillPatchSingleLevel is called internally on the coarse patch with
			//      phiCoarseBdryFunct, which applies the same ext_dir -> phi=0 rule at
			//      non-periodic physical boundaries of the coarser domain.
			//   2. Fine-level interior and periodic ghost cells: filled by FillBoundary.
			//   3. Fine-level non-periodic physical boundaries: phiBdryFunct calls
			//      setFunctorParticleAccel (phi = 0), same as the lev==0 case.
			amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setFunctorParticleAccel>> phiBdryFunct(geom[lev], phiBC, boundaryFunctor);
			amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setFunctorParticleAccel>> phiCoarseBdryFunct(geom[lev - 1], phiBC, boundaryFunctor);

			amrex::FillPatchTwoLevels(phi_extended, 0., {&phi_src[lev - 1]}, {0.}, {&phi_src[lev]}, {0.}, 0, 0, 1, geom[lev - 1], geom[lev],
						  phiCoarseBdryFunct, 0, phiBdryFunct, 0, refRatio(lev - 1), &amrex::quadratic_interp, phiBC, 0);
		}

		// check for NaN
		AMREX_ALWAYS_ASSERT(!phi_extended.contains_nan());

		// Compute acceleration directly from potential gradient at cell centers
		const auto &phi_arr = phi_extended.const_arrays();
		const auto dx_inv = geom[lev].InvCellSizeArray();
		auto accel_arr = accel_cc.arrays();

		amrex::ParallelFor(accel_cc, amrex::IntVect{nghost_acc}, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
			// Compute cell-centered acceleration using central differences of potential
			// accel = -grad(phi)
			accel_arr[bx](i, j, k, 0) = -0.5 * dx_inv[0] * (phi_arr[bx](i + 1, j, k) - phi_arr[bx](i - 1, j, k));
			accel_arr[bx](i, j, k, 1) = -0.5 * dx_inv[1] * (phi_arr[bx](i, j + 1, k) - phi_arr[bx](i, j - 1, k));
			accel_arr[bx](i, j, k, 2) = -0.5 * dx_inv[2] * (phi_arr[bx](i, j, k + 1) - phi_arr[bx](i, j, k - 1));
		});
		amrex::Gpu::streamSynchronize();

		// accel_cc is guaranteed to be free of NaN as long as phi_extended does not contain NaN.
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::kickParticlesAllLevels(const amrex::Real dt)
{
	const BL_PROFILE("AMRSimulation::kickParticlesAllLevels()");
	// kick particles (do: vel[i] += 0.5 * dt * accel[i])

	// skip if there are no massive particles
	if (!particleRegister_.HasMassiveParticles()) {
		return;
	}

	// NOTE: CIC interpolation requires 1, but particles may have drifted
	// 	into 1 ghost cell since last particle redistribute.
	const int nghost_acc = 2;

	// Compute accelerations and kick particles
	for (int lev = 0; lev <= finest_level; ++lev) {
		amrex::MultiFab accel_cc(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
		computeAccelFromPhi(lev, phi, accel_cc, nghost_acc);
		particleRegister_.kickParticlesAtLevel(lev, dt, accel_cc);
	}

	// Remove the force each particle exerts on itself through the refinement hierarchy.
	if (gravitySelfForceMode_ == "check-symmetry") {
		checkPoissonSymmetry();
		return;
	}
	if (gravitySelfForceMode_ == "probe") {
		probeSelfForceSweep();
		return;
	}
	if (gravitySelfForceMode_ == "exact") {
		subtractParticleSelfForceExact(dt);
	} else if (gravitySelfForceMode_ == "symmetrized") {
		applySymmetrizedParticleForce(dt);
	} else if (gravitySelfForceMode_ == "kernel") {
		subtractParticleSelfForceKernel(dt);
	} else if (gravitySelfForceMode_ == "kernel-check") {
		// Diagnostic: print the exact and tabulated self-force for every particle, then
		// follow the exact trajectory, so that the table is judged along the reference
		// orbit instead of along one it has already perturbed.
		diagnoseSelfForceKernel(dt);
		subtractParticleSelfForceExact(dt);
	}
}

// Remove the gravitational self-force that a coarse/fine boundary induces on each massive
// particle.
//
// On a uniform grid the cloud-in-cell deposition and gather are exact transposes of one
// another and the Laplacian commutes with the gradient, so a particle exerts no force on
// itself. On an AMR hierarchy they no longer commute, and a particle within a few cells of a
// refinement boundary feels a spurious force that scales as G M h^p / d^(p+2) with distance d
// and coarse/fine interpolation order p (Zhu & Gnedin 2021). Because this force does not come
// from any potential, it injects momentum and energy: a binary straddling a boundary is
// propelled sideways. Increasing p only steepens the falloff; it cannot remove the force at
// d -> 0, which is exactly the regime a particle crossing the boundary passes through.
//
// Poisson's equation is linear, so the self-force on particle p is precisely the acceleration
// p would feel if it were the only mass in the domain. We compute that with one extra solve
// per massive particle, using the same operator, deposition and gather as the main solve, and
// subtract it. What remains is the force from the *other* particles only, so linear momentum
// is conserved to solver tolerance regardless of where the particles sit.
//
// Cost: one additional Poisson solve per massive particle per kick, so this routine is a
// reference implementation rather than a production one. applySymmetrizedParticleForce below
// achieves the same thing at a cost independent of the number of particles.
template <typename problem_t> void AMRSimulation<problem_t>::subtractParticleSelfForceExact(const amrex::Real dt)
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		if (!particleRegister_.HasMassiveParticles()) {
			return;
		}

		// Every rank must issue the same sequence of (collective) solves, so agree on the
		// global list of massive particle ids first.
		const std::vector<amrex::Long> particle_ids = gatherGlobalMassiveParticleIds();

		constexpr int nghost_phi = 1;
		constexpr int nghost_rhs = 2; // 1 for CIC deposition + 1 for particle drift
		constexpr int ncomp = 1;
		const int nghost_acc = 2;

		amrex::Vector<amrex::MultiFab> rhs_self(finest_level + 1);
		amrex::Vector<amrex::MultiFab> phi_self(finest_level + 1);
		amrex::Vector<amrex::MultiFab> buffer(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			rhs_self[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			phi_self[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
		}

		// Net spurious force that the particle set exerts on itself. Removing the self-force
		// alone does not restore Newton's third law: F_ij = -F_ji requires grad L^-1 to be
		// antisymmetric, which fails on an AMR hierarchy for the same reason the self-force
		// is non-zero. We therefore also accumulate sum_i m_i a_i over the particle-particle
		// interaction and remove its mean below, which enforces momentum conservation for the
		// particle subsystem without touching the (physical) force the gas exerts on it.
		amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> net_pp_force{AMREX_D_DECL(0.0, 0.0, 0.0)};

		for (const amrex::Long pkey : particle_ids) {
			const amrex::Long pid = quokka::ParticleUtils::unpackParticleId(pkey);
			const int pcpu = quokka::ParticleUtils::unpackParticleCpu(pkey);
			// Density of this particle alone. No gas contribution: we want only the field
			// that this particle sources.
			for (int lev = 0; lev <= finest_level; ++lev) {
				rhs_self[lev].setVal(0);
				phi_self[lev].setVal(0);
				buffer[lev].setVal(0);
			}
			particleRegister_.depositMass(amrex::GetVecOfPtrs(buffer), finest_level, Gconst_, pid, pcpu);
			for (int lev = 0; lev <= finest_level; ++lev) {
				quokka::ParticleUtils::roundoffMultiFab(buffer[lev]);
				amrex::MultiFab::Add(rhs_self[lev], buffer[lev], 0, 0, ncomp, 0);
			}

			amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();
			for (int lev = 0; lev <= finest_level; ++lev) {
				rhs_min = std::min(rhs_min, rhs_self[lev].min(0));
			}
			solvePoissonSystem(rhs_self, phi_self, rhs_min, false);

			// Gather this particle's own acceleration and undo it. At the same time
			// accumulate the force this particle exerts on all the others, so that the
			// net particle-particle force can be measured.
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab accel_self(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				computeAccelFromPhi(lev, phi_self, accel_self, nghost_acc);

				const auto sum_all = particleRegister_.sumMassWeightedAccelAtLevel(lev, accel_self, -1);
				const auto sum_self = particleRegister_.sumMassWeightedAccelAtLevel(lev, accel_self, pid, pcpu);
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					net_pp_force[n] += sum_all[n] - sum_self[n];
				}

				accel_self.mult(-1.0, 0, AMREX_SPACEDIM, nghost_acc);
				particleRegister_.kickParticlesAtLevel(lev, dt, accel_self, pid, pcpu);
			}
		}

		// Enforce sum_i m_i a_i = 0 over the particle subsystem by removing the mean spurious
		// acceleration. For two particles this is exactly the pairwise symmetrization
		// F_ij -> (F_ij - F_ji)/2, and it leaves the relative motion (and hence the orbit)
		// untouched while making the centre of mass drift-free.
		amrex::ParallelDescriptor::ReduceRealSum(net_pp_force.data(), AMREX_SPACEDIM);
		amrex::Real total_mass = particleRegister_.getLocalMassiveParticleMass();
		amrex::ParallelDescriptor::ReduceRealSum(total_mass);

		if (total_mass > 0.0) {
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab accel_mean(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					accel_mean.setVal(-net_pp_force[n] / total_mass, n, 1, nghost_acc);
				}
				particleRegister_.kickParticlesAtLevel(lev, dt, accel_mean);
			}
		}
	}
}

// Upload the generated kernel table to the device once, and hand out a pointer view that is
// safe to capture inside a GPU lambda.
template <typename problem_t> auto AMRSimulation<problem_t>::selfForceTableView() -> quokka::SelfForceKernel::TableView
{
	if (selfForceTableFine_.empty()) {
		auto upload = [](auto const &table, amrex::Gpu::DeviceVector<amrex::Real> &device_table) {
			device_table.resize(std::size(table));
			amrex::Gpu::copy(amrex::Gpu::hostToDevice, std::begin(table), std::end(table), device_table.begin());
		};
		upload(quokka::SelfForceKernel::fine_table, selfForceTableFine_);
		upload(quokka::SelfForceKernel::coarse_table, selfForceTableCoarse_);
		upload(quokka::SelfForceKernel::fine_edge_table, selfForceTableFineEdge_);
		upload(quokka::SelfForceKernel::fine_corner_table, selfForceTableFineCorner_);
		upload(quokka::SelfForceKernel::coarse_edge_table, selfForceTableCoarseEdge_);
		upload(quokka::SelfForceKernel::coarse_corner_table, selfForceTableCoarseCorner_);
	}
	return quokka::SelfForceKernel::TableView{.fine = selfForceTableFine_.dataPtr(),
						  .coarse = selfForceTableCoarse_.dataPtr(),
						  .fine_edge = selfForceTableFineEdge_.dataPtr(),
						  .fine_corner = selfForceTableFineCorner_.dataPtr(),
						  .coarse_edge = selfForceTableCoarseEdge_.dataPtr(),
						  .coarse_corner = selfForceTableCoarseCorner_.dataPtr()};
}

// Build the two integer masks the kernel lookup walks over on level lev.
//
//   mask_self : 1 where level lev has valid cells, or where the cell lies outside the physical
//               domain in a non-periodic direction (there is no coarse/fine interface at a
//               physical boundary); 0 where a coarser level is the finest. Undefined, and
//               unused, on level 0.
//   mask_fine : 1 where level lev+1 covers the cell, 0 otherwise. Unused on the finest level.
//
// Both carry mask_ghost ghost cells so that the per-particle walk never leaves the array.
// This is O(cells) integer work, done once per kick; no Poisson solve is involved.
template <typename problem_t> void AMRSimulation<problem_t>::buildSelfForceMasks(int lev, amrex::iMultiFab &mask_self, amrex::iMultiFab &mask_fine)
{
	const amrex::IntVect ng{quokka::SelfForceKernel::mask_ghost};

	if (lev > 0) {
		mask_self.define(grids[lev], dmap[lev], 1, ng);
		mask_self.setVal(0);				 // ghost cells included
		mask_self.setVal(1, 0, 1, 0);			 // valid cells of this level
		mask_self.FillBoundary(geom[lev].periodicity()); // ghost cells owned by other boxes of this level

		// Ghost cells that lie outside the physical domain are not coarse cells. Periodic
		// directions were already filled by wrapping, so only grow the domain there.
		amrex::Box gdomain = geom[lev].Domain();
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			if (geom[lev].isPeriodic(idim)) {
				gdomain.grow(idim, ng[idim]);
			}
		}
		for (amrex::MFIter mfi(mask_self); mfi.isValid(); ++mfi) {
			const amrex::Box gbx = amrex::grow(mfi.validbox(), ng);
			const auto arr = mask_self.array(mfi);
			amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				if (!gdomain.contains(amrex::IntVect{AMREX_D_DECL(i, j, k)})) {
					arr(i, j, k) = 1;
				}
			});
		}
		amrex::Gpu::streamSynchronize();
	}

	if (lev < finest_level) {
		mask_fine = amrex::makeFineMask(grids[lev], dmap[lev], ng, boxArray(lev + 1), refRatio(lev), geom[lev].periodicity(), 0, 1);
	}
}

// Remove the coarse/fine gravitational self-force from every massive particle by table lookup,
// at zero Poisson-solve cost.
//
// MECHANISM. The self-force is -G m_p W_p^T D G W_p. It is exactly linear in m_p, is
// (G m_p / h^2) times a dimensionless function of the geometry in cells, and -- because the
// cloud-in-cell deposit and gather weights are both linear in the particle's sub-cell offset --
// is exactly a degree-2 polynomial in each of the three offsets. For a planar coarse/fine
// interface the remaining geometry is the side the particle is on, the normal base-cell index
// relative to the interface, and the tangential base-cell parities relative to the coarse grid.
// scripts/selfforce_kernel_gen.py measures that function at three Lagrange nodes per offset
// with 621 offline single-particle solves, and self_force_tables.tar.gz stores the result.
// At runtime each particle costs an integer scan of a cached mask to find the interfaces near it
// (up to about a thousand reads, 1 to 3 microseconds on a CPU core) plus one 27-node polynomial
// evaluation per face, edge and corner in range. Nothing solves anything.
//
// RANGE. The scan and the tables stop at 6 fine cells from an interface, where the self-force is
// down to 1e-3 of the physical force (that of two equal masses 8 fine cells apart). That is the
// tolerance on the self-force left uncorrected.
//
// ACCURACY, measured against `exact` mode (which computes precisely this quantity with one
// solve per particle). Mode "kernel-check" prints both, particle by particle, along the
// trajectory `exact` produces:
//   * BinaryOrbitCross, 480 per-particle records over 120 steps, self-force reaching 10.3x the
//     binary's physical force: worst disagreement 1.8e-4 of the physical force, median
//     relative disagreement 2.5e-4 right at the interface. The reconstruction is exact; what
//     is left is the Poisson solver's own noise.
//   * planar interface, random static positions: worst residual 6.2e-4 of the physical force
//     within 6 fine cells, and 9.5e-4 beyond, where nothing is subtracted.
//   * two parallel interfaces 4 cells apart (a thin refined slab), superposed: worst residual
//     9.4e-5 of the physical force, i.e. superposition of parallel interfaces is exact.
//   * convex EDGE and CORNER of a refined box, where two or three faces meet. The sum of planar
//     kernels is not exact there: it misses 16% of the local self-force 0.5 cells from an edge
//     and 29% from a corner, and close to one face the error stays above 1e-3 of the physical
//     force until about 5 cells from the other face. Two more tables, made by
//     scripts/selfforce_edge_corner_gen.py, hold the difference. With them, the worst residual
//     at 400 random positions per case is 1.3e-3 of the physical force on the fine side, where
//     two faces are both just out of range, and 3.7e-4 on the coarse side
//     (scripts/selfforce_edge_corner_check.py). It reaches 1.5e-3 in a box only 8 fine cells
//     thick.
//   * CONCAVE edges and any other refined region that is not locally a box have no table. The
//     sum of faces is used there and a warning is printed once per rank.
//   * the self-force a particle feels from its own image in a non-periodic (Dirichlet)
//     physical boundary is NOT removed. It is not a coarse/fine effect -- it is present on a
//     uniform grid, where it does no harm -- and is not a function of the local refinement
//     geometry, so a local kernel cannot carry it. Measured: 0.058 cm/s^2 one cell off the
//     midplane of the BinaryOrbit domain, rising to 10 cm/s^2 two cells from the boundary.
//
// Removing the self-force does not by itself conserve momentum, because Newton's third law
// also fails at a coarse/fine interface. gravity_self_force_remove_net_force adds that step:
// 1 measures the residual from the particle-only potential (one extra solve per kick, but a
// cost that does not scale with the particle count), 2 measures it from the potential the main
// solve already produced (zero extra solves, valid only when the gas contributes negligible
// self-gravity, since it also cancels the physical net force the gas exerts on the particles).
template <typename problem_t> void AMRSimulation<problem_t>::subtractParticleSelfForceKernel(const amrex::Real dt)
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		if (!particleRegister_.HasMassiveParticles()) {
			return;
		}
		if (finest_level == 0) {
			// No refinement, so no coarse/fine interface: the self-force is zero and
			// Newton's third law holds exactly. Returning here keeps a single-level run
			// bitwise identical to gravity_self_force_mode = "none".
			return;
		}
		// The table is tied to the discrete operator it was calibrated against: coarse/fine
		// order 3 (the AMReX/Quokka default) and a refinement ratio of 2. Anything else needs
		// a regenerated table, so refuse rather than apply the wrong numbers. The default
		// amrex.mlmg_cf_interp_order is also assumed and is not checkable from here.
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(gravityCoarseFineOrder_ == 3, "gravity_self_force_mode=kernel is calibrated for gravity_coarse_fine_order=3; "
									       "regenerate the table with scripts/selfforce_kernel_gen.py for any other order");
		for (int lev = 0; lev < finest_level; ++lev) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(refRatio(lev) == amrex::IntVect(2),
							 "gravity_self_force_mode=kernel is calibrated for a refinement ratio of 2");
		}
		const auto tab = selfForceTableView();

		amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> net_self_force{AMREX_D_DECL(0.0, 0.0, 0.0)};
		for (int lev = 0; lev <= finest_level; ++lev) {
			amrex::iMultiFab mask_self;
			amrex::iMultiFab mask_fine;
			buildSelfForceMasks(lev, mask_self, mask_fine);
			const auto partial = particleRegister_.applySelfForceKernelAtLevel(lev, dt, lev > 0 ? &mask_self : nullptr,
											   lev < finest_level ? &mask_fine : nullptr, tab, Gconst_);
			for (int n = 0; n < AMREX_SPACEDIM; ++n) {
				net_self_force[n] += partial[n];
			}
		}

		if (selfForceKernelRemoveNetForce_ == 0) {
			return;
		}

		// Newton's third law fails at a coarse/fine interface for the same reason the
		// self-force is non-zero: D and G do not commute. Removing the diagonal therefore
		// leaves sum_i m_i a_i non-zero over the particle subsystem. Measure that residual
		// and remove its mass-weighted mean, which makes the centre of mass drift-free while
		// leaving the relative motion (and hence the orbit) untouched.
		constexpr int nghost_phi = 1;
		constexpr int nghost_rhs = 2;
		constexpr int ncomp = 1;
		const int nghost_acc = 2;

		// net_force = sum_i m_i a_i gathered from a potential that the particles source.
		amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> net_force{AMREX_D_DECL(0.0, 0.0, 0.0)};

		if (selfForceKernelRemoveNetForce_ == 1) {
			// The particle-only potential: one extra solve, independent of how many
			// particles there are. This isolates the particle-particle force, so the
			// (physical) force the gas exerts on the particles is left alone.
			amrex::Vector<amrex::MultiFab> rhs_part(finest_level + 1);
			amrex::Vector<amrex::MultiFab> phi_part(finest_level + 1);
			amrex::Vector<amrex::MultiFab> buffer(finest_level + 1);
			for (int lev = 0; lev <= finest_level; ++lev) {
				rhs_part[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
				phi_part[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
				buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
				rhs_part[lev].setVal(0);
				phi_part[lev].setVal(0);
				buffer[lev].setVal(0);
			}
			particleRegister_.depositMass(amrex::GetVecOfPtrs(buffer), finest_level, Gconst_, -1);
			amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();
			for (int lev = 0; lev <= finest_level; ++lev) {
				quokka::ParticleUtils::roundoffMultiFab(buffer[lev]);
				amrex::MultiFab::Add(rhs_part[lev], buffer[lev], 0, 0, ncomp, 0);
				rhs_min = std::min(rhs_min, rhs_part[lev].min(0));
			}
			solvePoissonSystem(rhs_part, phi_part, rhs_min, false);

			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab accel_part(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				computeAccelFromPhi(lev, phi_part, accel_part, nghost_acc);
				const auto sum = particleRegister_.sumMassWeightedAccelAtLevel(lev, accel_part, -1);
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					net_force[n] += sum[n];
				}
			}
		} else {
			// Zero extra solves: gather from the potential the main solve already produced.
			// That potential is sourced by the gas as well as the particles, so what comes
			// out is the particle-particle force plus the force the gas exerts on the
			// particle set. Removing all of it therefore also removes the latter, which is
			// physical -- acceptable only when the gas contributes negligible self-gravity.
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab accel_tot(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				computeAccelFromPhi(lev, phi, accel_tot, nghost_acc);
				const auto sum = particleRegister_.sumMassWeightedAccelAtLevel(lev, accel_tot, -1);
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					net_force[n] += sum[n];
				}
			}
		}
		amrex::ParallelDescriptor::ReduceRealSum(net_force.data(), AMREX_SPACEDIM);
		amrex::ParallelDescriptor::ReduceRealSum(net_self_force.data(), AMREX_SPACEDIM);

		amrex::Real total_mass = particleRegister_.getLocalMassiveParticleMass();
		amrex::ParallelDescriptor::ReduceRealSum(total_mass);
		if (total_mass <= 0.0) {
			return;
		}
		for (int lev = 0; lev <= finest_level; ++lev) {
			amrex::MultiFab accel_mean(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
			for (int n = 0; n < AMREX_SPACEDIM; ++n) {
				accel_mean.setVal(-(net_force[n] - net_self_force[n]) / total_mass, n, 1, nghost_acc);
			}
			particleRegister_.kickParticlesAtLevel(lev, dt, accel_mean);
		}
	}
}

// Diagnostic (mode "kernel-check"): for every massive particle, print the exact self-force
// (one Poisson solve each) beside the zero-solve table prediction, together with the particle's
// position and the AMR level it is registered on.
//
// This is the decisive test of the tabulated kernel, because it judges the table along the
// reference trajectory: the caller applies the exact correction afterwards, so the particles
// stay on the orbit `exact` mode produces and any disagreement is the table's, not a
// consequence of an orbit the table has already spoiled.
//
// Costs one solve per particle per kick and is for diagnosis only.
template <typename problem_t> void AMRSimulation<problem_t>::diagnoseSelfForceKernel(const amrex::Real /*dt*/)
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		const std::vector<amrex::Long> keys = gatherGlobalMassiveParticleIds();
		const auto tab = selfForceTableView();
		const int nghost_acc = 2;

		for (const amrex::Long key : keys) {
			const amrex::Long pid = quokka::ParticleUtils::unpackParticleId(key);
			const int pcpu = quokka::ParticleUtils::unpackParticleCpu(key);

			const auto exact = measureSelfAccel(pid, pcpu);

			// Mass, position and registered level, all read through the same cloud-in-cell
			// gather the kick uses: interpolating the constant field 1 returns the mass,
			// and interpolating the cell-centre coordinates returns m * position exactly,
			// because cloud-in-cell reproduces linear functions.
			amrex::Real pmass = 0.0;
			amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> mpos{AMREX_D_DECL(0.0, 0.0, 0.0)};
			amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> kern{AMREX_D_DECL(0.0, 0.0, 0.0)};
			int plev = -1;
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab ones(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				ones.setVal(1.0);
				const auto sum_m = particleRegister_.sumMassWeightedAccelAtLevel(lev, ones, pid, pcpu);

				amrex::MultiFab coord(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
				const auto plo = geom[lev].ProbLoArray();
				const auto dx = geom[lev].CellSizeArray();
				auto coord_arr = coord.arrays();
				amrex::ParallelFor(coord, amrex::IntVect{nghost_acc}, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
					coord_arr[bx](i, j, k, 0) = plo[0] + ((static_cast<amrex::Real>(i) + 0.5) * dx[0]);
					coord_arr[bx](i, j, k, 1) = plo[1] + ((static_cast<amrex::Real>(j) + 0.5) * dx[1]);
					coord_arr[bx](i, j, k, 2) = plo[2] + ((static_cast<amrex::Real>(k) + 0.5) * dx[2]);
				});
				amrex::Gpu::streamSynchronize();
				const auto sum_x = particleRegister_.sumMassWeightedAccelAtLevel(lev, coord, pid, pcpu);

				amrex::iMultiFab mask_self;
				amrex::iMultiFab mask_fine;
				buildSelfForceMasks(lev, mask_self, mask_fine);
				const auto sum_k = particleRegister_.applySelfForceKernelAtLevel(
				    lev, 0.0, lev > 0 ? &mask_self : nullptr, lev < finest_level ? &mask_fine : nullptr, tab, Gconst_, pid, pcpu);

				if (sum_m[0] > 0.0) {
					plev = lev;
				}
				pmass += sum_m[0];
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					mpos[n] += sum_x[n];
					kern[n] += sum_k[n];
				}
			}
			amrex::ParallelDescriptor::ReduceRealSum(pmass);
			amrex::ParallelDescriptor::ReduceRealSum(mpos.data(), AMREX_SPACEDIM);
			amrex::ParallelDescriptor::ReduceRealSum(kern.data(), AMREX_SPACEDIM);
			amrex::ParallelDescriptor::ReduceIntMax(plev);
			if (pmass <= 0.0) {
				continue;
			}
			amrex::Print() << std::format("[SFCHK] t={:.10e} id={} cpu={} lev={} pos=({:.10e},{:.10e},{:.10e}) "
						      "exact=({:.10e},{:.10e},{:.10e}) table=({:.10e},{:.10e},{:.10e})\n",
						      tNew_[0], pid, pcpu, plev, mpos[0] / pmass, mpos[1] / pmass, mpos[2] / pmass, exact[0], exact[1],
						      exact[2], kern[0] / pmass, kern[1] / pmass, kern[2] / pmass);
		}
	}
}

// Measure the exact gravitational self-acceleration of one massive particle, with one Poisson
// solve, through exactly the same deposition / solve / gather path as the production kick.
//
// This is the same quantity subtractParticleSelfForceExact removes, returned instead of
// applied. It is the ground truth every cheaper scheme has to reproduce, and the primitive the
// offline kernel calibration is built on. Collective: every rank must call it.
template <typename problem_t>
auto AMRSimulation<problem_t>::measureSelfAccel(const amrex::Long pid, const int pcpu) -> amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>
{
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> a_self{AMREX_D_DECL(0.0, 0.0, 0.0)};
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		constexpr int nghost_phi = 1;
		constexpr int nghost_rhs = 2; // 1 for CIC deposition + 1 for particle drift
		constexpr int ncomp = 1;
		const int nghost_acc = 2;

		amrex::Vector<amrex::MultiFab> rhs_self(finest_level + 1);
		amrex::Vector<amrex::MultiFab> phi_self(finest_level + 1);
		amrex::Vector<amrex::MultiFab> buffer(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			rhs_self[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			phi_self[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
			rhs_self[lev].setVal(0);
			phi_self[lev].setVal(0);
			buffer[lev].setVal(0);
		}

		particleRegister_.depositMass(amrex::GetVecOfPtrs(buffer), finest_level, Gconst_, pid, pcpu);
		amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();
		for (int lev = 0; lev <= finest_level; ++lev) {
			quokka::ParticleUtils::roundoffMultiFab(buffer[lev]);
			amrex::MultiFab::Add(rhs_self[lev], buffer[lev], 0, 0, ncomp, 0);
			rhs_min = std::min(rhs_min, rhs_self[lev].min(0));
		}
		solvePoissonSystem(rhs_self, phi_self, rhs_min, false);

		// m * a_self, summed over levels (the particle lives on exactly one of them), then a
		// unit gather to recover m itself. Dividing gives the acceleration, which by linearity
		// of Poisson's equation is independent of m.
		amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> ma{AMREX_D_DECL(0.0, 0.0, 0.0)};
		amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> mm{AMREX_D_DECL(0.0, 0.0, 0.0)};
		for (int lev = 0; lev <= finest_level; ++lev) {
			amrex::MultiFab accel_self(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
			computeAccelFromPhi(lev, phi_self, accel_self, nghost_acc);
			const auto sum_self = particleRegister_.sumMassWeightedAccelAtLevel(lev, accel_self, pid, pcpu);

			amrex::MultiFab ones(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
			ones.setVal(1.0);
			const auto sum_mass = particleRegister_.sumMassWeightedAccelAtLevel(lev, ones, pid, pcpu);
			for (int n = 0; n < AMREX_SPACEDIM; ++n) {
				ma[n] += sum_self[n];
				mm[n] += sum_mass[n];
			}
		}
		amrex::ParallelDescriptor::ReduceRealSum(ma.data(), AMREX_SPACEDIM);
		amrex::ParallelDescriptor::ReduceRealSum(mm.data(), AMREX_SPACEDIM);
		for (int n = 0; n < AMREX_SPACEDIM; ++n) {
			a_self[n] = (mm[n] != 0.0) ? ma[n] / mm[n] : 0.0;
		}
	}
	return a_self;
}

// Calibration harness for the tabulated self-force kernel (mode "probe").
//
// Teleports the single massive particle to each position listed in
// gravity_self_force_probe_file and prints the exact self-acceleration there. The premise of
// the tabulated kernel is that this acceleration, made dimensionless as a h^2 / (G m), is a
// function of local coarse/fine geometry only; this routine is what measures whether that is
// true. It mutates particle positions, so it must only be used in a throwaway diagnostic run.
template <typename problem_t> void AMRSimulation<problem_t>::probeSelfForceSweep()
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		// The sweep is a one-shot diagnostic; a Kick-Drift-Kick step would otherwise run it
		// twice and teleporting the particle makes any later sweep meaningless anyway.
		static bool already_swept = false;
		if (already_swept) {
			return;
		}
		already_swept = true;

		const std::vector<amrex::Long> keys = gatherGlobalMassiveParticleIds();
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(keys.size() == 1, "gravity_self_force_mode=probe requires exactly one massive particle");
		const amrex::Long pid = quokka::ParticleUtils::unpackParticleId(keys[0]);
		const int pcpu = quokka::ParticleUtils::unpackParticleCpu(keys[0]);

		amrex::Real pmass = particleRegister_.getLocalMassiveParticleMass();
		amrex::ParallelDescriptor::ReduceRealSum(pmass);

		// Probe list: read on the IO rank, broadcast, so every rank issues the same solves.
		std::vector<amrex::Real> pos_list;
		if (amrex::ParallelDescriptor::IOProcessor()) {
			std::ifstream ifs(selfForceProbeFile_);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ifs.good(), "cannot open gravity_self_force_probe_file");
			std::string line;
			while (std::getline(ifs, line)) {
				if (line.empty() || line[0] == '#') {
					continue;
				}
				std::istringstream iss(line);
				amrex::Real x = 0.0;
				amrex::Real y = 0.0;
				amrex::Real z = 0.0;
				if (iss >> x >> y >> z) {
					pos_list.push_back(x);
					pos_list.push_back(y);
					pos_list.push_back(z);
				}
			}
		}
		int n_real = static_cast<int>(pos_list.size());
		amrex::ParallelDescriptor::Bcast(&n_real, 1, amrex::ParallelDescriptor::IOProcessorNumber());
		pos_list.resize(static_cast<size_t>(n_real));
		amrex::ParallelDescriptor::Bcast(pos_list.data(), static_cast<size_t>(n_real), amrex::ParallelDescriptor::IOProcessorNumber());

		const auto dx0 = geom[0].CellSizeArray();
		const auto dxf = geom[finest_level].CellSizeArray();
		amrex::Print() << std::format("[PROBE_META] G = {:.14e} m = {:.14e} dx_coarse = {:.14e} dx_fine = {:.14e} finest_level = {} cf_order = {}\n",
					      Gconst_, pmass, dx0[0], dxf[0], finest_level, gravityCoarseFineOrder_);

		const auto tab = selfForceTableView();
		amrex::Real worst = 0.0;

		for (int ip = 0; ip < n_real / 3; ++ip) {
			const auto ip3 = static_cast<std::size_t>(ip) * 3;
			const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> pos{pos_list[ip3], pos_list[ip3 + 1], pos_list[ip3 + 2]};
			particleRegister_.teleportMassiveParticle(pid, pcpu, pos);
			const auto a = measureSelfAccel(pid, pcpu);

			// What the zero-solve table lookup predicts at the same position, evaluated
			// through the production code path. dt = 0 makes the call a pure measurement:
			// it returns sum_i m_i a_i without changing any velocity.
			amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> k{AMREX_D_DECL(0.0, 0.0, 0.0)};
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::iMultiFab mask_self;
				amrex::iMultiFab mask_fine;
				buildSelfForceMasks(lev, mask_self, mask_fine);
				const auto partial = particleRegister_.applySelfForceKernelAtLevel(lev, 0.0, lev > 0 ? &mask_self : nullptr,
												   lev < finest_level ? &mask_fine : nullptr, tab, Gconst_);
				for (int n = 0; n < AMREX_SPACEDIM; ++n) {
					k[n] += partial[n];
				}
			}
			amrex::ParallelDescriptor::ReduceRealSum(k.data(), AMREX_SPACEDIM);
			for (int n = 0; n < AMREX_SPACEDIM; ++n) {
				k[n] /= pmass;
			}

			amrex::Print() << std::format("[PROBE] {:.14e} {:.14e} {:.14e} {:.14e} {:.14e} {:.14e} {:.14e} {:.14e} {:.14e}\n", pos[0], pos[1],
						      pos[2], a[0], a[1], a[2], k[0], k[1], k[2]);
			worst = std::max(worst, std::hypot(a[0] - k[0], a[1] - k[1], a[2] - k[2]));
		}
		worst *= dxf[0] * dxf[0] / (Gconst_ * pmass);
		amrex::Print() << std::format("[PROBE_WORST] |exact - table| = {:.4e} G m / dx_fine^2\n", worst);
		if (selfForceProbeTol_ > 0.0) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(worst <= selfForceProbeTol_,
							 "the tabulated self-force differs from the exact one by more than gravity_self_force_probe_tol");
		}
	}
}

// Composite inner product <u,v> over the AMR hierarchy: volume-weighted, counting each point
// in space once by skipping coarse cells that a finer level covers.
template <typename problem_t> auto AMRSimulation<problem_t>::compositeDot(amrex::Vector<amrex::MultiFab> &u, amrex::Vector<amrex::MultiFab> &v) -> amrex::Real
{
	amrex::Real total = 0.0;
	for (int lev = 0; lev <= finest_level; ++lev) {
		const auto dx = geom[lev].CellSizeArray();
		const amrex::Real dV = AMREX_D_TERM(dx[0], *dx[1], *dx[2]);

		amrex::iMultiFab mask;
		if (lev < finest_level) {
			// 1 where this level is the finest, 0 where a finer level covers it
			mask = amrex::makeFineMask(grids[lev], dmap[lev], boxArray(lev + 1), refRatio(lev), 1, 0);
		} else {
			mask.define(grids[lev], dmap[lev], 1, 0);
			mask.setVal(1);
		}

		amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
		amrex::ReduceData<amrex::Real> reduce_data(reduce_op);
		using ReduceTuple = typename decltype(reduce_data)::Type;

		for (amrex::MFIter mfi(u[lev]); mfi.isValid(); ++mfi) {
			const amrex::Box &bx = mfi.validbox();
			const auto ua = u[lev].const_array(mfi);
			const auto va = v[lev].const_array(mfi);
			const auto ma = mask.const_array(mfi);
			reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> ReduceTuple {
				return {ma(i, j, k) == 1 ? ua(i, j, k) * va(i, j, k) * dV : 0.0};
			});
		}
		total += amrex::get<0>(reduce_data.value(reduce_op));
	}
	amrex::ParallelDescriptor::ReduceRealSum(total);
	return total;
}

// Diagnostic: is the composite AMR Poisson solve self-adjoint?
//
// The O(1) symmetrized correction below needs G^T = G. This measures it directly: for two
// single-particle sources rho_A and rho_B, symmetry of G is equivalent to
// <rho_B, G rho_A> = <rho_A, G rho_B>. Any difference beyond solver tolerance means no
// choice of adjoint-consistent deposition or gradient can make the particle force
// antisymmetric, because the solve in the middle is not symmetric to begin with.
template <typename problem_t> void AMRSimulation<problem_t>::checkPoissonSymmetry()
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		const std::vector<amrex::Long> ids = gatherGlobalMassiveParticleIds();
		if (ids.size() < 2) {
			amrex::Print() << "[SYMMETRY] need at least two massive particles\n";
			return;
		}

		constexpr int nghost_phi = 1;
		constexpr int nghost_rhs = 2;
		constexpr int ncomp = 1;

		amrex::Vector<amrex::MultiFab> rhs_a(finest_level + 1);
		amrex::Vector<amrex::MultiFab> rhs_b(finest_level + 1);
		amrex::Vector<amrex::MultiFab> phi_a(finest_level + 1);
		amrex::Vector<amrex::MultiFab> phi_b(finest_level + 1);
		amrex::Vector<amrex::MultiFab> buffer(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			rhs_a[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			rhs_b[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			phi_a[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			phi_b[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
		}

		auto build = [&](amrex::Long pkey, amrex::Vector<amrex::MultiFab> &rhs, amrex::Vector<amrex::MultiFab> &phi_out) {
			const amrex::Long pid = quokka::ParticleUtils::unpackParticleId(pkey);
			const int pcpu = quokka::ParticleUtils::unpackParticleCpu(pkey);
			amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();
			for (int lev = 0; lev <= finest_level; ++lev) {
				rhs[lev].setVal(0);
				phi_out[lev].setVal(0);
				buffer[lev].setVal(0);
			}
			particleRegister_.depositMass(amrex::GetVecOfPtrs(buffer), finest_level, Gconst_, pid, pcpu);
			for (int lev = 0; lev <= finest_level; ++lev) {
				quokka::ParticleUtils::roundoffMultiFab(buffer[lev]);
				amrex::MultiFab::Add(rhs[lev], buffer[lev], 0, 0, ncomp, 0);
				rhs_min = std::min(rhs_min, rhs[lev].min(0));
			}
			solvePoissonSystem(rhs, phi_out, rhs_min, false);
		};

		build(ids[0], rhs_a, phi_a);
		build(ids[1], rhs_b, phi_b);

		const amrex::Real i1 = compositeDot(rhs_b, phi_a);
		const amrex::Real i2 = compositeDot(rhs_a, phi_b);
		const amrex::Real denom = 0.5 * (std::abs(i1) + std::abs(i2));
		amrex::Print() << std::format("[SYMMETRY] <rho_B, G rho_A> = {:.14e}\n", i1);
		amrex::Print() << std::format("[SYMMETRY] <rho_A, G rho_B> = {:.14e}\n", i2);
		amrex::Print() << std::format("[SYMMETRY] relative asymmetry = {:.6e}\n", denom > 0.0 ? std::abs(i1 - i2) / denom : 0.0);
	}
}

// Remove the self-force, and restore Newton's third law, at a cost independent of the number
// of particles.
//
// Write the force between two particles as the matrix
//
//     M_pq = W_p^T D G W_q,
//
// where W_p is the cloud-in-cell kernel of particle p, G = L^-1 the discrete Poisson solve and
// D the centred-difference gradient. Because G is symmetric and D is antisymmetric,
//
//     M_pq + M_qp = W_p^T (D G - G D) W_q,
//
// so M is antisymmetric exactly when D and G commute. They do on a uniform grid, which is why
// a uniform particle-mesh scheme has no self-force and obeys Newton's third law; an AMR
// hierarchy breaks the commutation and both properties fail together.
//
// The remedy is to use the antisymmetric part of M directly, M^A = (M - M^T)/2, which has zero
// diagonal (no self-force) and satisfies F_pq = -F_qp by construction. The first half is the
// force the code already computes. The second half is
//
//     sum_q m_q M_qp = -W_p^T G D w,      w_c = sum_q m_q W_qc = V rho_c,
//
// i.e. the potential sourced by the *gradient* of the deposited particle mass, gathered at the
// particle. That is three scalar Poisson solves (one per component of D w) plus one solve for
// the particle-only potential -- four in total, whatever the number of particles.
//
// The correction added to each particle's acceleration is therefore
//
//     C = -(1/2) [ a_pp + chi ],   a_pp = -D phi_pp,   chi_i = L^-1 (D_i rhs_part),
//
// which vanishes identically on a uniform grid, where chi = D phi_pp.
//
// STATUS: this does not work near a coarse/fine interface, and it must not be used when
// particles come within about two cells of one. Measured on a stationary particle it removes
// the self-force to 1 part in 10^4 at distances >= 2.5 cells (3.60 -> -2.6e-4 cm/s^2 at 2.5h),
// but at 1.5h it makes the error three times worse (52.5 -> 150), and on the binary-orbit
// tests it is worse than applying no correction at all (separation error 13.98 vs 0.278 cell
// widths at d_s = 2h; 25.57 vs 17.85 for the crossing orbit).
//
// The reason is that the derivation needs G^T = G and D^T = -D for the *composite* AMR
// operators, and neither holds near an interface. The coarse/fine ghost value is a one-sided
// extrapolation, which makes the composite Laplacian non-symmetric, and the force gather fills
// its ghost cells with FillPatchTwoLevels, whose adjoint is a scatter onto the coarse level
// rather than the same interpolation. Both effects are confined to the interface, which is
// exactly why the method is excellent far from it and harmful at it. On a uniform grid, where
// both identities hold, the correction is measured to be 2e-10 cm/s^2, i.e. zero.
//
// Making this work would require an adjoint-consistent pair: the transpose of the multi-level
// deposition for the gather, and the transpose of the ghost-cell prolongation in the chi term.
// Until then, subtractParticleSelfForceExact is the method that actually works.
template <typename problem_t> void AMRSimulation<problem_t>::applySymmetrizedParticleForce(const amrex::Real dt)
{
	if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
		if (!particleRegister_.HasMassiveParticles()) {
			return;
		}

		constexpr int nghost_phi = 1;
		constexpr int nghost_rhs = 2; // 1 for CIC deposition + 1 for particle drift
		constexpr int ncomp = 1;
		const int nghost_acc = 2;

		// Source containing the particles only. The gas contribution is left alone: only the
		// particle-particle interaction is symmetrized here.
		amrex::Vector<amrex::MultiFab> rhs_part(finest_level + 1);
		amrex::Vector<amrex::MultiFab> phi_pp(finest_level + 1);
		amrex::Vector<amrex::MultiFab> buffer(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			rhs_part[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			phi_pp[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
			buffer[lev].define(grids[lev], dmap[lev], ncomp + 1, nghost_rhs);
			rhs_part[lev].setVal(0);
			phi_pp[lev].setVal(0);
			buffer[lev].setVal(0);
		}
		particleRegister_.depositMass(amrex::GetVecOfPtrs(buffer), finest_level, Gconst_, -1);
		amrex::Real rhs_min = std::numeric_limits<amrex::Real>::max();
		for (int lev = 0; lev <= finest_level; ++lev) {
			quokka::ParticleUtils::roundoffMultiFab(buffer[lev]);
			amrex::MultiFab::Add(rhs_part[lev], buffer[lev], 0, 0, ncomp, 0);
			rhs_min = std::min(rhs_min, rhs_part[lev].min(0));
		}

		// phi_pp: the potential of the particles alone.
		solvePoissonSystem(rhs_part, phi_pp, rhs_min, false);

		// grad_rhs = D rhs_part. computeAccelFromPhi returns -D of its argument, so negate.
		amrex::Vector<amrex::MultiFab> grad_rhs(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			grad_rhs[lev].define(grids[lev], dmap[lev], AMREX_SPACEDIM, nghost_acc);
			computeAccelFromPhi(lev, rhs_part, grad_rhs[lev], nghost_acc);
			grad_rhs[lev].mult(-1.0, 0, AMREX_SPACEDIM, nghost_acc);
		}

		// chi_i = L^-1 (D_i rhs_part), one scalar solve per component.
		amrex::Vector<amrex::MultiFab> chi(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			chi[lev].define(grids[lev], dmap[lev], AMREX_SPACEDIM, nghost_acc);
			chi[lev].setVal(0);
		}
		amrex::Vector<amrex::MultiFab> src(finest_level + 1);
		amrex::Vector<amrex::MultiFab> sol(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			src[lev].define(grids[lev], dmap[lev], ncomp, nghost_rhs);
			sol[lev].define(grids[lev], dmap[lev], ncomp, nghost_phi);
		}
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			amrex::Real src_min = std::numeric_limits<amrex::Real>::max();
			for (int lev = 0; lev <= finest_level; ++lev) {
				src[lev].setVal(0);
				sol[lev].setVal(0);
				amrex::MultiFab::Copy(src[lev], grad_rhs[lev], idim, 0, 1, 0);
				src_min = std::min(src_min, src[lev].min(0));
			}
			solvePoissonSystem(src, sol, src_min, false);
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab::Copy(chi[lev], sol[lev], 0, idim, 1, 0);
			}
		}

		// C = -(1/2)(a_pp + chi), then kick every particle with it in one pass.
		for (int lev = 0; lev <= finest_level; ++lev) {
			amrex::MultiFab correction(boxArray(lev), DistributionMap(lev), AMREX_SPACEDIM, nghost_acc);
			computeAccelFromPhi(lev, phi_pp, correction, nghost_acc); // correction = a_pp
			amrex::MultiFab::Add(correction, chi[lev], 0, 0, AMREX_SPACEDIM, 0);
			correction.mult(-0.5, 0, AMREX_SPACEDIM, 0);
			particleRegister_.kickParticlesAtLevel(lev, dt, correction);
		}
	}
}

// Collect packed (id, cpu) keys for every massive particle on every rank, so that all ranks
// agree on the order of the collective single-particle solves in subtractParticleSelfForceExact.
// The cpu half matters: ids are assigned per rank, so id alone is not globally unique and
// filtering on it merges distinct particles.
template <typename problem_t> auto AMRSimulation<problem_t>::gatherGlobalMassiveParticleIds() -> std::vector<amrex::Long>
{
	const std::vector<amrex::Long> local_ids = particleRegister_.getLocalMassiveParticleIds();

	const int nprocs = amrex::ParallelDescriptor::NProcs();
	const int ioproc = amrex::ParallelDescriptor::IOProcessorNumber();
	const auto n_local = static_cast<int>(local_ids.size());

	amrex::Vector<int> counts(nprocs, 0);
	amrex::ParallelDescriptor::Gather(&n_local, 1, counts.data(), 1, ioproc);

	int n_total = 0;
	amrex::Vector<int> offsets(nprocs, 0);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		for (int i = 0; i < nprocs; ++i) {
			offsets[i] = n_total;
			n_total += counts[i];
		}
	}
	amrex::ParallelDescriptor::Bcast(&n_total, 1, ioproc);

	std::vector<amrex::Long> all_ids(static_cast<size_t>(n_total), 0);
	amrex::ParallelDescriptor::Gatherv(local_ids.data(), n_local, all_ids.data(), counts, offsets, ioproc);
	if (n_total > 0) {
		amrex::ParallelDescriptor::Bcast(all_ids.data(), static_cast<size_t>(n_total), ioproc);
	}

	// A deterministic order keeps the sequence of collective solves identical on every rank.
	std::sort(all_ids.begin(), all_ids.end());
	return all_ids;
}

template <typename problem_t> void AMRSimulation<problem_t>::particleMeshInteraction(amrex::Real time, amrex::Real dt)
{
	const BL_PROFILE("AMRSimulation::particleMeshInteraction()");
	// Need 4 ghost cells for SN deposition with a SNR radius of 3 dx.
	const int nghost = 4;

	// Assume all SN progenitors are at the finest level
	const int lev = finest_level;

	particleRegister_.updateChemicalFeedback(state_new_cc_[lev], lev, time, dt);

	// Enforce floors and limits on hydro state to ensure we have valid hydro states
	FixupState(lev);

	// Fill ghost zones before computing accretion rate. This is necessary because the computation of accretion rate uses 3 ghost cells, but the
	// boundaries are not filled at this point.
	// TODO(cch): fill the hydro variables but not radiation variables, since radiation variables are used in accretion
	fillBoundaryConditions(state_new_cc_[lev], state_new_cc_[lev], lev, time, quokka::centering::cc, quokka::direction::na, InterpHookNone, InterpHookNone,
			       FillPatchType::fillpatch_function);

	std::array<amrex::MultiFab, AMREX_SPACEDIM> const *state_fc_ptr = nullptr;
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			fillBoundaryConditions(state_new_fc_[lev][idim], state_new_fc_[lev][idim], lev, time, quokka::centering::fc,
					       static_cast<quokka::direction>(idim), InterpHookNone, InterpHookNone, FillPatchType::fillpatch_function);
		}

		state_fc_ptr = &state_new_fc_[lev];

		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state_fc_ptr != nullptr, "MHD is enabled but state_fc_ptr is nullptr in particleMeshInteraction");
	}

	// Create a MultiFab to hold the change of states (density, 3 x momentum, internal energy, energy) during particle-mesh interaction
	// The extra component is for the particle counts in cells
	amrex::MultiFab accretion_rate_at_level(grids[lev], dmap[lev], Physics_NumVars::numHydroVars + 1, nghost);

	// Evaluate the configured density floor cell-by-cell so sink accretion uses
	// the same spatially varying floor as the hydro state fixup.
	amrex::MultiFab density_floor_at_level(grids[lev], dmap[lev], 1, 0);
	ComputeDensityFloor(lev, density_floor_at_level, 0);

	accretion_rate_at_level.setVal(0.0);

	// Sink accretion, stage 1: compute the accretion rate
	particleRegister_.computeSinkAccretion(state_new_cc_[lev], accretion_rate_at_level, state_fc_ptr, lev, time, dt);

	// Apply roundoff to accretion_rate_at_level
	// TODO(cch): compute accumulative errors and pass it to roundoffMultiFab
	quokka::ParticleUtils::roundoffMultiFab(accretion_rate_at_level);

	// Sink accretion, stage 2: update the particle states -- compute scale_down, apply to particle, apply to cells
	particleRegister_.applySinkAccretion(state_new_cc_[lev], accretion_rate_at_level, state_fc_ptr, geom[lev], lev, time, dt, density_floor_at_level);

	// Only create particles when the AMR hierarchy has fully refined to max_level.
	// Creating a ForceFinestLevel particle at a sub-max level violates the invariant
	// that sink particles always reside on the finest level of the AMR hierarchy.
	if (finest_level == max_level) {
		particleRegister_.createParticlesFromState(state_new_cc_[lev], accretion_rate_at_level, lev, time, dt, state_fc_ptr, verbose);
	}

	// Match the existing SN feedback AMR policy: deposit only particles stored on the finest level. There is no explicit coarse-fine source
	// synchronization when a feedback stencil crosses a refinement boundary.
	const auto early_feedback_stats = particleRegister_.depositEarlyFeedback(state_new_cc_[lev], state_fc_ptr, lev, time, dt);
	if (verbose && early_feedback_stats.active_particles > 0) {
		amrex::Print() << std::format("[PARTICLES] Early feedback: Time: {} - {} active particles requested {} g cm/s at level {}\n", time,
					      early_feedback_stats.active_particles, early_feedback_stats.scalar_momentum, lev);
	}
	if (verbose && early_feedback_stats.clipped_cells > 0) {
		amrex::Print() << std::format("[PARTICLES] Early feedback limited in {} cells at level {} (minimum velocity scale = {}).\n",
					      early_feedback_stats.clipped_cells, lev, early_feedback_stats.min_velocity_scale);
	}
	constexpr amrex::Real v_over_c_threshold = 0.03;
	if (early_feedback_stats.max_velocity > v_over_c_threshold * C::c_light) {
		amrex::Print() << "[WARNING] Early-feedback net velocity (" << early_feedback_stats.max_velocity / C::c_light << " c) greater than "
			       << v_over_c_threshold << " c threshold!\n";
	}

	// Early feedback updates valid cells only; SN deposition reads stencil momenta from ghost cells.
	if (early_feedback_stats.active_particles > 0) {
		fillBoundaryConditions(state_new_cc_[lev], state_new_cc_[lev], lev, tNew_[lev], quokka::centering::cc, quokka::direction::na, InterpHookNone,
				       InterpHookNone, FillPatchType::fillpatch_function);
	}

	// SNII and AGB yields are injected at death; continuous WR feedback precedes accretion and particle creation.
	particleRegister_.depositChemicalFeedback(state_new_cc_[lev], lev, time, dt);

	// Deposit the SN particles into the MultiFab
	const auto [num_sn_explosions, max_velocity] = particleRegister_.depositSN(state_new_cc_[lev], state_fc_ptr, lev, time, dt);
	sn_count_ = num_sn_explosions;
	sn_count_cumulative_ += num_sn_explosions;

	// Print SN explosion count if verbose and non-zero
	if (verbose && num_sn_explosions > 0) {
		amrex::Print() << std::format("[PARTICLES] SN explosions: Time: {} - {} stars went supernova at level {}\n", time, num_sn_explosions, lev);
	}

	// Check if the maximum velocity is greater than the threshold
	if (max_velocity > v_over_c_threshold * C::c_light) {
		amrex::Print() << "[WARNING] SN remnant net velocity (" << max_velocity / C::c_light << " c) greater than " << v_over_c_threshold
			       << " c threshold!" << "\n";
	}
}
#endif // AMREX_SPACEDIM == 3

// N.B.  The ForceFinestLevel regrid guarantee lives in timeStepWithSubcycling, where a
// level-0 regrid is forced at the start of the first coarse step.  The bare override here
// keeps the virtual method available for future diagnostics.
template <typename problem_t> void AMRSimulation<problem_t>::regrid(int lbase, amrex::Real time, bool initial) { amrex::AmrCore::regrid(lbase, time, initial); }

template <typename problem_t> void AMRSimulation<problem_t>::regridIfNeeded(int lev, amrex::Real time)
{
	BL_PROFILE("AMRSimulation::regridIfNeeded()"); // NOLINT(misc-const-correctness)

	if (regrid_int <= 0) {
		return;
	}

	// help keep track of whether a level was already regridded
	// from a coarser level call to regrid
	static amrex::Vector<int> last_regrid_step(max_level + 1, 0);

	// regrid changes level "lev+1" so we don't regrid on max_level
	// also make sure we don't regrid fine levels again if
	// it was taken care of during a coarser regrid
	bool force_finest_regrid = false;
#if AMREX_SPACEDIM == 3
	// When ForceFinestLevel particles exist (e.g., sink particles), a level-0 regrid is
	// forced at the start of every coarse step (istep[0] == 0), regardless of regrid_interval.
	// This ensures the AMR hierarchy is fully rebuilt around sink particles before any level
	// advance occurs, preventing the subcycled regrid from losing finest-level coverage.
	force_finest_regrid = (lev == 0 && lev < max_level && istep[lev] == 0 && particleRegister_.anyParticleRequiresFinestLevel());
#endif
	if ((lev < max_level && istep[lev] > last_regrid_step[lev]) || force_finest_regrid) {
		if (istep[lev] % regrid_int == 0 || force_finest_regrid) {
			// regrid could add newly refined levels (if finest_level < max_level)
			// so we save the previous finest level index
			int old_finest = finest_level;
			regrid(lev, time, false);

			// mark that we have regridded this level already
			for (int k = lev; k <= finest_level; ++k) {
				last_regrid_step[k] = istep[k];
			}

			// if there are newly created levels, set the time step
			for (int k = old_finest + 1; k <= finest_level; ++k) {
				if (do_subcycle != 0) {
					dt_[k] = dt_[k - 1] / nsubsteps[k];
				} else {
					dt_[k] = dt_[k - 1];
				}
			}

			// redistribute particles
			if (do_tracers != 0) {
				TracerPC->Redistribute(lev);
			}

#if AMREX_SPACEDIM == 3
			// redistribute all particles in particleRegister_
			particleRegister_.redistribute(lev);
#endif // AMREX_SPACEDIM == 3

			// do fix-up on all levels that have been re-gridded
			for (int k = lev; k <= finest_level; ++k) {
				FixupState(k);
			}

			// Regridding changes the AMR hierarchy, so rebuild the gravitational
			// potential before the pre-advance particle kick accesses phi on a
			// newly created or remade level.
			if constexpr (Physics_Traits<problem_t>::is_self_gravity_enabled) {
				calculateGpotAllLevels();
			}
		}
	}
}

// N.B.: This function actually works for subcycled or not subcycled, as long as
// nsubsteps[lev] is set correctly.
template <typename problem_t> void AMRSimulation<problem_t>::timeStepWithSubcycling(int lev, amrex::Real time, int iteration)
{
	BL_PROFILE("AMRSimulation::timeStepWithSubcycling()"); // NOLINT(misc-const-correctness)

	// For synchronized timesteps, regridding already happened before computeTimestep().
	if (do_subcycle != 0) {
		regridIfNeeded(lev, time);
	}

	if (Verbose()) {
		amrex::Print() << "[Level " << lev << " step " << istep[lev] + 1 << "] ";
		amrex::Print() << "ADVANCE with time = " << std::scientific << tNew_[lev] << " dt = " << std::scientific << dt_[lev] << '\n';
	}

	// Advance a single level for a single time step, and update flux registers
	tOld_[lev] = tNew_[lev];
	tNew_[lev] += dt_[lev]; // critical that this is done *before* advanceAtLevel

	// do hyperbolic advance over all levels
	advanceSingleTimestepAtLevel(lev, time, dt_[lev], nsubsteps[lev]);

	++istep[lev];
	cellUpdates_ += CountCells(lev); // keep track of total number of cell updates
	cellUpdatesEachLevel_[lev] += CountCells(lev);

	if (Verbose()) {
		amrex::Print() << "[Level " << lev << " step " << istep[lev] << "] ";
		amrex::Print() << "Advanced " << CountCells(lev) << " cells" << std::endl;
	}

	// advance finer levels

	if (lev < finest_level) {

		// recursive call for next-finer level
		for (int i = 1; i <= nsubsteps[lev + 1]; ++i) {
			if (lev < finest_level) { // this may change during a regrid!
				timeStepWithSubcycling(lev + 1, time + (i - 1) * dt_[lev + 1], i);
			}
		}

		// do post-timestep operations

		if (do_reflux != 0) {
			if (flux_reg_[lev + 1] != nullptr) {
				preRefluxHook(lev);
				flux_reg_[lev + 1]->Reflux(state_new_cc_[lev], 1.0, 0, 0, state_new_cc_[lev].nComp(), geom[lev]);
				postRefluxHook(lev);
			}
			if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
				if (emf_reg_[lev + 1] != nullptr) {
					// NOLINTNEXTLINE(readability-container-data-pointer)
					emf_reg_[lev + 1]->Reflux({AMREX_D_DECL(&state_new_fc_[lev][0], &state_new_fc_[lev][1], &state_new_fc_[lev][2])});
				}
			}
		}

		AverageDownTo(lev); // average lev+1 down to lev
		FixupState(lev);    // fix any unphysical states created by reflux or averaging

		fillpatcher_[lev + 1].reset(); // because the data on lev have changed.
	}

	// redistribute tracer particles
	if (do_tracers != 0) {
		int redistribute_ngrow = 0;
		if ((iteration < nsubsteps[lev]) || (lev == 0)) {
			if (lev == 0) {
				redistribute_ngrow = 0;
			} else {
				redistribute_ngrow = iteration;
			}
			TracerPC->Redistribute(lev, TracerPC->finestLevel(), redistribute_ngrow);
		}
	}

#if AMREX_SPACEDIM == 3
	// redistribute all particles in particleRegister_
	int redistribute_ngrow = 0;
	if ((iteration < nsubsteps[lev]) || (lev == 0)) {
		if (lev == 0) {
			redistribute_ngrow = 0;
		} else {
			redistribute_ngrow = iteration;
		}
		// redistribute all particles in particleRegister_
		particleRegister_.redistribute(lev, redistribute_ngrow);
	}
#endif // AMREX_SPACEDIM == 3
}

template <typename problem_t>
void AMRSimulation<problem_t>::incrementFluxRegisters(amrex::FluxRegister *fr_as_crse, amrex::FluxRegister *fr_as_fine,
						      std::array<amrex::MultiFab, AMREX_SPACEDIM> &fluxArrays, int const lev, amrex::Real const dt_lev)
{
	BL_PROFILE("AMRSimulation::incrementFluxRegisters()"); // NOLINT(misc-const-correctness)

	if ((fr_as_crse == nullptr) && (fr_as_fine == nullptr)) {
		return;
	}
	const auto dx = geom[lev].CellSizeArray();
	amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> face_area{};

	if constexpr (AMREX_SPACEDIM == 1) {
		face_area[0] = 1.0;
	} else if constexpr (AMREX_SPACEDIM == 2) {
		face_area[0] = dx[1];
		face_area[1] = dx[0];
	} else {
		face_area[0] = dx[1] * dx[2];
		face_area[1] = dx[0] * dx[2];
		face_area[2] = dx[0] * dx[1];
	}

	if (fr_as_crse != nullptr) {
		AMREX_ASSERT(lev < finestLevel());
		AMREX_ASSERT(fr_as_crse == flux_reg_[lev + 1].get());
		for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
			int const ncomp = fluxArrays[dir].nComp();
			if (ncomp == 0) {
				continue;
			}
			fr_as_crse->CrseInit(fluxArrays[dir], dir, 0, 0, ncomp, -dt_lev * face_area[dir], amrex::FluxRegister::ADD);
		}
	}

	if (fr_as_fine != nullptr) {
		AMREX_ASSERT(lev > 0);
		AMREX_ASSERT(fr_as_fine == flux_reg_[lev].get());
		for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
			int const ncomp = fluxArrays[dir].nComp();
			if (ncomp == 0) {
				continue;
			}
			fr_as_fine->FineAdd(fluxArrays[dir], dir, 0, 0, ncomp, dt_lev * face_area[dir]);
		}
	}
}

template <typename problem_t>
void AMRSimulation<problem_t>::incrementEMFRegisters(amrex::EdgeFluxRegister *emf_as_crse, amrex::EdgeFluxRegister *emf_as_fine,
						     std::array<amrex::MultiFab, AMREX_SPACEDIM> &ec_emf_components, int const lev, amrex::Real const dt_lev)
{
	BL_PROFILE("AMRSimulation::incrementEMFRegisters()"); // NOLINT(misc-const-correctness)

#if (AMREX_SPACEDIM == 3)
	for (amrex::MFIter mfi(state_new_cc_[lev]); mfi.isValid(); ++mfi) {
		if (emf_as_crse != nullptr) {
			AMREX_ASSERT(lev < finestLevel());
			AMREX_ASSERT(emf_as_crse == emf_reg_[lev + 1].get());
			emf_as_crse->CrseAdd(mfi, {ec_emf_components[0].fabPtr(mfi), ec_emf_components[1].fabPtr(mfi), ec_emf_components[2].fabPtr(mfi)},
					     dt_lev);
		}

		if (emf_as_fine != nullptr) {
			AMREX_ASSERT(lev > 0);
			AMREX_ASSERT(emf_as_fine == emf_reg_[lev].get());
			emf_as_fine->FineAdd(mfi, {ec_emf_components[0].fabPtr(mfi), ec_emf_components[1].fabPtr(mfi), ec_emf_components[2].fabPtr(mfi)},
					     dt_lev);
		}
	}
#else
	amrex::ignore_unused(emf_as_crse, emf_as_fine, ec_emf_components, lev, dt_lev);
#endif
}

template <typename problem_t> auto AMRSimulation<problem_t>::getAmrInterpolaterCellCentered() -> amrex::MFInterpolater *
{
	if (amrInterpMethod_ == 0) { // piecewise-constant interpolation
		return &amrex::mf_pc_interp;
	}
	if (amrInterpMethod_ == 1) { // slope-limited linear interpolation
		//  It has the following important properties:
		// 1. should NOT produce new extrema
		//    (will revert to piecewise constant if any component has a local min/max
		//     -- including in directions where the field is exactly flat, e.g. y/z for a 1D-in-3D problem)
		// 2. should be conservative
		// 3. preserves linear combinations of variables in each cell
		return &amrex::mf_linear_slope_minmax_interp;
	}
	if (amrInterpMethod_ == 2) { // linear conservative interpolation (gentler limiter, no min/max reversion)
		// preserves linear combinations of variables in each cell, without the no-new-extrema
		// reversion to piecewise-constant that mf_linear_slope_minmax_interp applies whenever
		// any direction (including an exactly-flat one) contains a local extremum.
		return &amrex::mf_lincc_interp;
	}
	if (amrInterpMethod_ == 3) { // pure linear conservative interpolation, no limiting at all
		return &amrex::mf_cell_cons_interp;
	}

	amrex::Abort("Invalid AMR interpolation method specified!");
	return nullptr;
}

template <typename problem_t> auto AMRSimulation<problem_t>::getAmrInterpolaterFaceCentered() -> amrex::Interpolater *
{
	// Use linear interpolation for generic face-centered operations (e.g., ghost fills).
	return &amrex::face_linear_interp;
}

// Make a new level using provided BoxArray and DistributionMapping and fill
// with interpolated coarse level data. Overrides the pure virtual function in
// AmrCore
template <typename problem_t>
void AMRSimulation<problem_t>::MakeNewLevelFromCoarse(int level, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm)
{
	BL_PROFILE("AMRSimulation::MakeNewLevelFromCoarse()"); // NOLINT(misc-const-correctness)

	// cell-centred
	const int ncomp_cc = state_new_cc_[level - 1].nComp();
	const int nghost_cc = state_new_cc_[level - 1].nGrow();
	state_new_cc_[level].define(ba, dm, ncomp_cc, nghost_cc);
	state_old_cc_[level].define(ba, dm, ncomp_cc, nghost_cc);
	FillCoarsePatch(level, time, state_new_cc_[level], 0, ncomp_cc, BCs_cc_, quokka::centering::cc, quokka::direction::na);
	FillCoarsePatch(level, time, state_old_cc_[level], 0, ncomp_cc, BCs_cc_, quokka::centering::cc, quokka::direction::na); // also necessary

	max_signal_speed_[level].define(ba, dm, 1, nghost_cc);
	tNew_[level] = time;
	tOld_[level] = time - 1.e200;

	if (level > 0 && (do_reflux != 0)) {
		flux_reg_[level] = std::make_unique<amrex::FluxRegister>(ba, dm, refRatio(level - 1), level, ncomp_cc);
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			const int nemf_vars = 1;
			emf_reg_[level] = std::make_unique<amrex::EdgeFluxRegister>(ba, boxArray(level - 1), dm, DistributionMap(level - 1), Geom(level),
										    Geom(level - 1), nemf_vars);
		}
	}

	// face-centred
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		const int ncomp_per_dim_fc = state_new_fc_[level - 1][0].nComp();
		const int nghost_fc = state_new_fc_[level - 1][0].nGrow();
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			state_new_fc_[level][idim] =
			    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
			state_old_fc_[level][idim] =
			    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
		}
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> new_mf_array;
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> old_mf_array;
		amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> BCs_array;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			new_mf_array[idim] = &state_new_fc_[level][idim];
			old_mf_array[idim] = &state_old_fc_[level][idim];
			BCs_array[idim] = BCs_fc_;
		}
		FillCoarsePatchFaceArray(level, time, new_mf_array, 0, ncomp_per_dim_fc, BCs_array);
		FillCoarsePatchFaceArray(level, time, old_mf_array, 0, ncomp_per_dim_fc, BCs_array);
	}
}

// Remake an existing level using provided BoxArray and DistributionMapping and
// fill with existing fine and coarse data. Overrides the pure virtual function
// in AmrCore
template <typename problem_t>
void AMRSimulation<problem_t>::RemakeLevel(int level, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm)
{
	BL_PROFILE("AMRSimulation::RemakeLevel()"); // NOLINT(misc-const-correctness)

	// cell-centred
	const int ncomp_cc = state_new_cc_[level].nComp();
	const int nghost_cc = state_new_cc_[level].nGrow();
	amrex::MultiFab int_state_new_cc(ba, dm, ncomp_cc, nghost_cc);
	amrex::MultiFab int_state_old_cc(ba, dm, ncomp_cc, nghost_cc);
	FillPatch(level, time, int_state_new_cc, 0, ncomp_cc, quokka::centering::cc, quokka::direction::na, FillPatchType::fillpatch_function);
	std::swap(int_state_new_cc, state_new_cc_[level]);
	std::swap(int_state_old_cc, state_old_cc_[level]);

	amrex::MultiFab max_signal_speed(ba, dm, 1, nghost_cc);
	std::swap(max_signal_speed, max_signal_speed_[level]);

	tNew_[level] = time;
	tOld_[level] = time - 1.e200;

	if (level > 0 && (do_reflux != 0)) {
		flux_reg_[level] = std::make_unique<amrex::FluxRegister>(ba, dm, refRatio(level - 1), level, ncomp_cc);
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			const int nemf_vars = 1;
			emf_reg_[level] = std::make_unique<amrex::EdgeFluxRegister>(ba, boxArray(level - 1), dm, DistributionMap(level - 1), Geom(level),
										    Geom(level - 1), nemf_vars);
		}
	}

	// face-centred
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		const int ncomp_per_dim_fc = state_new_fc_[level][0].nComp();
		const int nghost_fc = state_new_fc_[level][0].nGrow();
		amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> int_state_new_fc;
		amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> int_state_old_fc;
		amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> BCs_array;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			int_state_new_fc[idim] = amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
			int_state_old_fc[idim] = amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
			BCs_array[idim] = BCs_fc_;
		}
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> int_state_new_fc_ptr;
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> int_state_old_fc_ptr;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			int_state_new_fc_ptr[idim] = &int_state_new_fc[idim];
			int_state_old_fc_ptr[idim] = &int_state_old_fc[idim];
		}
		// preserves the existing fine field on overlapping coverage; see FillPatchFaceArray
		FillPatchFaceArray(level, time, int_state_new_fc_ptr, 0, ncomp_per_dim_fc, BCs_array);
		// old-time data is invalidated by the tOld_ sentinel set above, so a coarse-only fill suffices
		FillCoarsePatchFaceArray(level, time, int_state_old_fc_ptr, 0, ncomp_per_dim_fc, BCs_array);
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			std::swap(int_state_new_fc[idim], state_new_fc_[level][idim]);
			std::swap(int_state_old_fc[idim], state_old_fc_[level][idim]);
		}
	}
}

// Delete level data. Overrides the pure virtual function in AmrCore
template <typename problem_t> void AMRSimulation<problem_t>::ClearLevel(int level)
{
	BL_PROFILE("AMRSimulation::ClearLevel()"); // NOLINT(misc-const-correctness)

	state_new_cc_[level].clear();
	state_old_cc_[level].clear();
	max_signal_speed_[level].clear();

	flux_reg_[level].reset(nullptr);
	emf_reg_[level].reset(nullptr);
	fillpatcher_[level].reset(nullptr);

	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			state_new_fc_[level][idim].clear();
			state_old_fc_[level][idim].clear();
		}
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::InterpHookNone(amrex::MultiFab &mf, int scomp, int ncomp)
{
	// do nothing
}

template <typename problem_t> struct setBoundaryFunctor {
	AMREX_GPU_DEVICE void operator()(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, const int &dcomp, const int &numcomp,
					 amrex::GeometryData const &geom, const amrex::Real &time, const amrex::BCRec *bcr, int bcomp,
					 const int &orig_comp) const
	{
		AMRSimulation<problem_t>::setCustomBoundaryConditions(iv, dest, dcomp, numcomp, geom, time, bcr, bcomp, orig_comp);
	}
};

template <typename problem_t> struct setBoundaryFunctorFaceVar {
	quokka::direction dir_;

	// Constructor to store the direction
	AMREX_GPU_HOST_DEVICE explicit setBoundaryFunctorFaceVar(quokka::direction dir) : dir_(dir) {}

	// Default constructor (if needed for compatibility)
	AMREX_GPU_HOST_DEVICE setBoundaryFunctorFaceVar() : dir_(quokka::direction::na) {}

	AMREX_GPU_DEVICE void operator()(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, const int &dcomp, const int &numcomp,
					 amrex::GeometryData const &geom, const amrex::Real &time, const amrex::BCRec *bcr, int bcomp,
					 const int &orig_comp) const
	{
		// Now pass the stored direction to the function
		if (dir_ == quokka::direction::x) {
			AMRSimulation<problem_t>::template setCustomBoundaryConditionsFaceVar<quokka::direction::x>(iv, dest, dcomp, numcomp, geom, time, bcr,
														    bcomp, orig_comp);
		} else if (dir_ == quokka::direction::y) {
			AMRSimulation<problem_t>::template setCustomBoundaryConditionsFaceVar<quokka::direction::y>(iv, dest, dcomp, numcomp, geom, time, bcr,
														    bcomp, orig_comp);
		} else if (dir_ == quokka::direction::z) {
			AMRSimulation<problem_t>::template setCustomBoundaryConditionsFaceVar<quokka::direction::z>(iv, dest, dcomp, numcomp, geom, time, bcr,
														    bcomp, orig_comp);
		}
	}
};

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void AMRSimulation<problem_t>::setCustomBoundaryConditions(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest,
											       int dcomp, int numcomp, amrex::GeometryData const &geom,
											       const amrex::Real time, const amrex::BCRec *bcr, int bcomp,
											       int orig_comp)
{
	// user should implement if needed using template specialization
	// (This is only called when amrex::BCType::ext_dir is set for a given
	// boundary.)

	// set boundary condition for cell 'iv'
}

template <typename problem_t>
template <quokka::direction dir>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<problem_t>::setCustomBoundaryConditionsFaceVar(const amrex::IntVect &iv, amrex::Array4<amrex::Real> const &dest, int dcomp, int numcomp,
							     amrex::GeometryData const &geom, const amrex::Real time, const amrex::BCRec *bcr, int bcomp,
							     int orig_comp)
{
	// user should implement if needed using template specialization
	// (This is only called when amrex::BCType::ext_dir is set for a given
	// boundary.)

	// set boundary condition for cell 'iv'
}

template <typename problem_t>
template <int dir, auto N> // 'auto N' is required because GpuArray's size type varies by platform (unsigned int vs std::size_t)
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void AMRSimulation<problem_t>::setConstantDirichletBCLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
											    amrex::GeometryData const &geom,
											    amrex::GpuArray<amrex::Real, N> const &values)
{
	static_assert(dir >= 0 && dir < AMREX_SPACEDIM, "dir must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> lo = box.loVect3d();

	// Get the cell index for the specified direction
	int cellIdx = 0;
	if constexpr (dir == 0) {
		cellIdx = i;
	} else if constexpr (dir == 1) {
		cellIdx = j;
	} else if constexpr (dir == 2) {
		cellIdx = k;
	}

	// Check if on lower boundary in the specified dimension and set values
	if (cellIdx < lo[dir]) {
		for (int n = 0; n < static_cast<int>(N); ++n) {
			consVar(i, j, k, n) = values[n];
		}
	}
}

template <typename problem_t>
template <int dir, auto N> // 'auto N' is required because GpuArray's size type varies by platform (unsigned int vs std::size_t)
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void AMRSimulation<problem_t>::setConstantDirichletBCHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
											    amrex::GeometryData const &geom,
											    amrex::GpuArray<amrex::Real, N> const &values)
{
	static_assert(dir >= 0 && dir < AMREX_SPACEDIM, "dir must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> hi = box.hiVect3d();

	// Get the cell index for the specified direction
	int cellIdx = 0;
	if constexpr (dir == 0) {
		cellIdx = i;
	} else if constexpr (dir == 1) {
		cellIdx = j;
	} else if constexpr (dir == 2) {
		cellIdx = k;
	}

	// Check if on upper boundary in the specified dimension and set values
	// Note that both lo and hi are inclusive bounds, i.e. for a dimension with 8 cells, the bounds are 0 and 7.
	if (cellIdx > hi[dir]) {
		for (int n = 0; n < static_cast<int>(N); ++n) {
			consVar(i, j, k, n) = values[n];
		}
	}
}

template <typename problem_t>
template <int dir>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void AMRSimulation<problem_t>::setDiodeBCLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
										amrex::GeometryData const &geom)
{
	static_assert(dir >= 0 && dir < AMREX_SPACEDIM, "dir must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> lo = box.loVect3d();

	// Get the cell index for the specified direction
	int cellIdx = 0;
	if constexpr (dir == 0) {
		cellIdx = i;
	} else if constexpr (dir == 1) {
		cellIdx = j;
	} else if constexpr (dir == 2) {
		cellIdx = k;
	}

	// Check if on lower boundary in the specified dimension
	if (cellIdx < lo[dir]) {
		// First, get the nearest interior cell for first-order extrapolation
		int i_interior = i;
		int j_interior = j;
		int k_interior = k;
		if constexpr (dir == 0) {
			i_interior = lo[dir];
		} else if constexpr (dir == 1) {
			j_interior = lo[dir];
		} else if constexpr (dir == 2) {
			k_interior = lo[dir];
		}

		// Read momentum from interior cell to determine flow direction
		double mom_normal_interior = 0.0;
		if constexpr (dir == 0) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x1Momentum_index);
		} else if constexpr (dir == 1) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x2Momentum_index);
		} else if constexpr (dir == 2) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x3Momentum_index);
		}

		// Mirror cell for reflection: reflect around lower boundary face
		// cellIdx = lo[dir]-1 mirrors lo[dir], cellIdx = lo[dir]-2 mirrors lo[dir]+1, etc.
		int const cellIdx_mirror = 2 * lo[dir] - 1 - cellIdx;
		int i_mirror = i;
		int j_mirror = j;
		int k_mirror = k;
		if constexpr (dir == 0) {
			i_mirror = cellIdx_mirror;
		} else if constexpr (dir == 1) {
			j_mirror = cellIdx_mirror;
		} else if constexpr (dir == 2) {
			k_mirror = cellIdx_mirror;
		}

		// Diode BC: at lower boundary, outward normal points in -dir direction
		// Outflow: mom_normal < 0 (gas moving away from domain) → first-order extrapolation
		// Inflow: mom_normal > 0 (gas moving into domain) → reflection with flipped momentum
		if (mom_normal_interior < 0.0) {
			// Outflow: use first-order extrapolation (copy from nearest interior cell)
			consVar(i, j, k, HydroSystem<problem_t>::density_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::density_index);
			consVar(i, j, k, HydroSystem<problem_t>::x1Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x1Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::x2Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x2Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::x3Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x3Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::energy_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::energy_index);
			consVar(i, j, k, HydroSystem<problem_t>::internalEnergy_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::internalEnergy_index);
			// copy passive scalars
			for (int n = 0; n < HydroSystem<problem_t>::nscalars_; ++n) {
				consVar(i, j, k, HydroSystem<problem_t>::scalar0_index + n) =
				    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::scalar0_index + n);
			}
		} else {
			// Inflow: use reflection from mirror cell with flipped normal momentum
			// Read values from mirror cell
			const double rho = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::density_index);
			const double x1Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x1Momentum_index);
			const double x2Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x2Momentum_index);
			const double x3Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x3Momentum_index);
			const double etot = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::energy_index);
			const double eint = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::internalEnergy_index);

			// Get normal momentum and flip it
			double mom_normal = 0.0;
			if constexpr (dir == 0) {
				mom_normal = -x1Mom;
			} else if constexpr (dir == 1) {
				mom_normal = -x2Mom;
			} else if constexpr (dir == 2) {
				mom_normal = -x3Mom;
			}

			// Write to ghost cell with reflected values
			consVar(i, j, k, HydroSystem<problem_t>::density_index) = rho;
			consVar(i, j, k, HydroSystem<problem_t>::x1Momentum_index) = (dir == 0) ? mom_normal : x1Mom;
			consVar(i, j, k, HydroSystem<problem_t>::x2Momentum_index) = (dir == 1) ? mom_normal : x2Mom;
			consVar(i, j, k, HydroSystem<problem_t>::x3Momentum_index) = (dir == 2) ? mom_normal : x3Mom;
			consVar(i, j, k, HydroSystem<problem_t>::energy_index) = etot;
			consVar(i, j, k, HydroSystem<problem_t>::internalEnergy_index) = eint;
			// copy passive scalars from mirror cell
			for (int n = 0; n < HydroSystem<problem_t>::nscalars_; ++n) {
				consVar(i, j, k, HydroSystem<problem_t>::scalar0_index + n) =
				    consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::scalar0_index + n);
			}
		}

		// Radiation: the same diode rule as for the gas, applied to each group's radiation flux, since radiation
		// propagates independently of the gas velocity. An outward normal flux (-dir direction) is extrapolated
		// from the nearest interior cell. An inward normal flux is reflected from the mirror cell with the normal
		// flux flipped, so that the flux at the boundary face vanishes and no radiation enters the domain.
		if constexpr (Physics_Traits<problem_t>::is_radiation_enabled) {
			constexpr int radFirst = Physics_Indices<problem_t>::radFirstIndex;
			constexpr int nRadVars = Physics_NumVars::numRadVarsPerGroup;
			for (int g = 0; g < Physics_Traits<problem_t>::nGroups; ++g) {
				const int normalFluxComp = radFirst + nRadVars * g + 1 + dir;
				const bool outflow = consVar(i_interior, j_interior, k_interior, normalFluxComp) < 0.0;
				const int i_src = outflow ? i_interior : i_mirror;
				const int j_src = outflow ? j_interior : j_mirror;
				const int k_src = outflow ? k_interior : k_mirror;
				for (int n = 0; n < nRadVars; ++n) {
					const int comp = radFirst + nRadVars * g + n;
					consVar(i, j, k, comp) = consVar(i_src, j_src, k_src, comp);
				}
				if (!outflow) {
					consVar(i, j, k, normalFluxComp) = -consVar(i, j, k, normalFluxComp);
				}
			}
		}
	}
}

template <typename problem_t>
template <int dir>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void AMRSimulation<problem_t>::setDiodeBCHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar,
										amrex::GeometryData const &geom)
{
	static_assert(dir >= 0 && dir < AMREX_SPACEDIM, "dir must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> hi = box.hiVect3d();

	// Get the cell index for the specified direction
	int cellIdx = 0;
	if constexpr (dir == 0) {
		cellIdx = i;
	} else if constexpr (dir == 1) {
		cellIdx = j;
	} else if constexpr (dir == 2) {
		cellIdx = k;
	}

	// Check if on upper boundary in the specified dimension
	// Note that both lo and hi are inclusive bounds, i.e. for a dimension with 8 cells, the bounds are 0 and 7.
	if (cellIdx > hi[dir]) {
		// First, get the nearest interior cell for first-order extrapolation
		int i_interior = i;
		int j_interior = j;
		int k_interior = k;
		if constexpr (dir == 0) {
			i_interior = hi[dir];
		} else if constexpr (dir == 1) {
			j_interior = hi[dir];
		} else if constexpr (dir == 2) {
			k_interior = hi[dir];
		}

		// Read momentum from interior cell to determine flow direction
		double mom_normal_interior = 0.0;
		if constexpr (dir == 0) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x1Momentum_index);
		} else if constexpr (dir == 1) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x2Momentum_index);
		} else if constexpr (dir == 2) {
			mom_normal_interior = consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x3Momentum_index);
		}

		// Mirror cell for reflection: reflect around upper boundary face
		// cellIdx = hi[dir]+1 mirrors hi[dir], cellIdx = hi[dir]+2 mirrors hi[dir]-1, etc.
		int const cellIdx_mirror = 2 * hi[dir] + 1 - cellIdx;
		int i_mirror = i;
		int j_mirror = j;
		int k_mirror = k;
		if constexpr (dir == 0) {
			i_mirror = cellIdx_mirror;
		} else if constexpr (dir == 1) {
			j_mirror = cellIdx_mirror;
		} else if constexpr (dir == 2) {
			k_mirror = cellIdx_mirror;
		}

		// Diode BC: at upper boundary, outward normal points in +dir direction
		// Outflow: mom_normal > 0 (gas moving away from domain) → first-order extrapolation
		// Inflow: mom_normal < 0 (gas moving into domain) → reflection with flipped momentum
		if (mom_normal_interior > 0.0) {
			// Outflow: use first-order extrapolation (copy from nearest interior cell)
			consVar(i, j, k, HydroSystem<problem_t>::density_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::density_index);
			consVar(i, j, k, HydroSystem<problem_t>::x1Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x1Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::x2Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x2Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::x3Momentum_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::x3Momentum_index);
			consVar(i, j, k, HydroSystem<problem_t>::energy_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::energy_index);
			consVar(i, j, k, HydroSystem<problem_t>::internalEnergy_index) =
			    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::internalEnergy_index);
			// copy passive scalars
			for (int n = 0; n < HydroSystem<problem_t>::nscalars_; ++n) {
				consVar(i, j, k, HydroSystem<problem_t>::scalar0_index + n) =
				    consVar(i_interior, j_interior, k_interior, HydroSystem<problem_t>::scalar0_index + n);
			}
		} else {
			// Inflow: use reflection from mirror cell with flipped normal momentum
			// Read values from mirror cell
			const double rho = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::density_index);
			const double x1Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x1Momentum_index);
			const double x2Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x2Momentum_index);
			const double x3Mom = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::x3Momentum_index);
			const double etot = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::energy_index);
			const double eint = consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::internalEnergy_index);

			// Get normal momentum and flip it
			double mom_normal = 0.0;
			if constexpr (dir == 0) {
				mom_normal = -x1Mom;
			} else if constexpr (dir == 1) {
				mom_normal = -x2Mom;
			} else if constexpr (dir == 2) {
				mom_normal = -x3Mom;
			}

			// Write to ghost cell with reflected values
			consVar(i, j, k, HydroSystem<problem_t>::density_index) = rho;
			consVar(i, j, k, HydroSystem<problem_t>::x1Momentum_index) = (dir == 0) ? mom_normal : x1Mom;
			consVar(i, j, k, HydroSystem<problem_t>::x2Momentum_index) = (dir == 1) ? mom_normal : x2Mom;
			consVar(i, j, k, HydroSystem<problem_t>::x3Momentum_index) = (dir == 2) ? mom_normal : x3Mom;
			consVar(i, j, k, HydroSystem<problem_t>::energy_index) = etot;
			consVar(i, j, k, HydroSystem<problem_t>::internalEnergy_index) = eint;
			// copy passive scalars from mirror cell
			for (int n = 0; n < HydroSystem<problem_t>::nscalars_; ++n) {
				consVar(i, j, k, HydroSystem<problem_t>::scalar0_index + n) =
				    consVar(i_mirror, j_mirror, k_mirror, HydroSystem<problem_t>::scalar0_index + n);
			}
		}

		// Radiation: the same diode rule as for the gas, applied to each group's radiation flux, since radiation
		// propagates independently of the gas velocity. An outward normal flux (+dir direction) is extrapolated
		// from the nearest interior cell. An inward normal flux is reflected from the mirror cell with the normal
		// flux flipped, so that the flux at the boundary face vanishes and no radiation enters the domain.
		if constexpr (Physics_Traits<problem_t>::is_radiation_enabled) {
			constexpr int radFirst = Physics_Indices<problem_t>::radFirstIndex;
			constexpr int nRadVars = Physics_NumVars::numRadVarsPerGroup;
			for (int g = 0; g < Physics_Traits<problem_t>::nGroups; ++g) {
				const int normalFluxComp = radFirst + nRadVars * g + 1 + dir;
				const bool outflow = consVar(i_interior, j_interior, k_interior, normalFluxComp) > 0.0;
				const int i_src = outflow ? i_interior : i_mirror;
				const int j_src = outflow ? j_interior : j_mirror;
				const int k_src = outflow ? k_interior : k_mirror;
				for (int n = 0; n < nRadVars; ++n) {
					const int comp = radFirst + nRadVars * g + n;
					consVar(i, j, k, comp) = consVar(i_src, j_src, k_src, comp);
				}
				if (!outflow) {
					consVar(i, j, k, normalFluxComp) = -consVar(i, j, k, normalFluxComp);
				}
			}
		}
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::isMHDDiodeBoundary(int /*dir*/, int /*side*/) -> bool
{
	// user should implement if needed using template specialization
	return false;
}

template <typename problem_t>
void AMRSimulation<problem_t>::applyMHDDiodeBC(amrex::MultiFab &state_cc, std::array<amrex::MultiFab, AMREX_SPACEDIM> &state_fc, int lev)
{
#if (AMREX_SPACEDIM == 3)
	if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
		constexpr int bIdx = Physics_Indices<problem_t>::mhdFirstIndex;
		amrex::Box const &domain = geom[lev].Domain();
		auto const dx = geom[lev].CellSizeArray();

		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			for (int side = 0; side < 2; ++side) {
				if (!isMHDDiodeBoundary(d, side)) {
					continue;
				}
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!geom[lev].isPeriodic(d), "MHD diode boundary set on a periodic dimension!");

				// outward normal sign, and index of the first valid cell next to the boundary
				int const sgn = (side == 0) ? -1 : 1;
				int const icell = (side == 0) ? domain.smallEnd(d) : domain.bigEnd(d);
				int const momIdx = HydroSystem<problem_t>::x1Momentum_index + d;
				amrex::GpuArray<int, 2> const tdirs = {(d + 1) % 3, (d + 2) % 3};

				for (amrex::MFIter mfi(state_cc); mfi.isValid(); ++mfi) {
					// ghost cells of this fab that lie outside the domain on this boundary
					amrex::Box const ccbox = state_cc[mfi].box();
					amrex::Box slab = ccbox;
					if (side == 0) {
						slab.setBig(d, domain.smallEnd(d) - 1);
					} else {
						slab.setSmall(d, domain.bigEnd(d) + 1);
					}
					if (!slab.ok()) {
						continue;
					}
					int const ng = slab.length(d);

					auto const &cc = state_cc.array(mfi);
					std::array<amrex::Array4<amrex::Real>, 3> const fc = {state_fc[0].array(mfi), state_fc[1].array(mfi),
											      state_fc[2].array(mfi)};

					// the same inflow/outflow rule as setDiodeBCLo/Hi, evaluated on the first valid cell of the column
					auto const isInflow = [=] AMREX_GPU_DEVICE(amrex::IntVect col) -> bool {
						col[d] = icell;
						amrex::Real const mom = cc(col, momIdx);
						return (side == 0) ? !(mom < 0.0) : !(mom > 0.0);
					};

					// 1. transverse B on ghost faces: copy (outflow) or mirror with the same sign (inflow)
					for (int n = 0; n < 2; ++n) {
						int const t = tdirs[n];
						amrex::Box const tbox = amrex::surroundingNodes(slab, t) & state_fc[t][mfi].box();
						auto const &bt = fc[t];
						amrex::ParallelFor(tbox, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
							amrex::IntVect const iv(i, j, k);
							amrex::IntVect col_lo = iv;
							col_lo[t] -= 1;
							// a face shared by an inflow and an outflow column is treated as inflow
							bool const inflow =
							    (ccbox.contains(iv) && isInflow(iv)) || (ccbox.contains(col_lo) && isInflow(col_lo));
							int const m = sgn * (iv[d] - icell);
							amrex::IntVect src = iv;
							src[d] = inflow ? (icell - sgn * (m - 1)) : icell;
							bt(iv, bIdx) = bt(src, bIdx);
						});
					}

					// 2. normal B on ghost faces: integrate div B = 0 outward, starting from the boundary face
					amrex::Box tslab = slab;
					tslab.setRange(d, icell);
					auto const &bn = fc[d];
					amrex::ParallelFor(tslab, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
						amrex::IntVect c(i, j, k);
						for (int m = 1; m <= ng; ++m) {
							c[d] = icell + sgn * m;
							amrex::Real div_t = 0.0;
							for (int n = 0; n < 2; ++n) {
								int const t = tdirs[n];
								amrex::IntVect cp = c;
								cp[t] += 1;
								div_t += (fc[t](cp, bIdx) - fc[t](c, bIdx)) / dx[t];
							}
							// lower side: new face is the left face of c; upper side: new face is the right face of c
							amrex::IntVect f_new = c;
							amrex::IntVect f_known = c;
							if (side == 0) {
								f_known[d] += 1;
							} else {
								f_new[d] += 1;
							}
							bn(f_new, bIdx) = bn(f_known, bIdx) - sgn * dx[d] * div_t;
						}
					});

					// 3. keep the ghost pressure equal to the source-cell pressure: replace the source magnetic energy
					//    contained in the copied/mirrored total energy by the magnetic energy of the ghost cell
					std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const fc_const = {
					    state_fc[0].const_array(mfi), state_fc[1].const_array(mfi), state_fc[2].const_array(mfi)};
					amrex::ParallelFor(slab, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
						amrex::IntVect const c(i, j, k);
						int const m = sgn * (c[d] - icell);
						amrex::IntVect src = c;
						src[d] = isInflow(c) ? (icell - sgn * (m - 1)) : icell;
						amrex::Real const eb_ghost = ComputeCellCenteredMagneticEnergy<problem_t>(c[0], c[1], c[2], fc_const);
						amrex::Real const eb_src = ComputeCellCenteredMagneticEnergy<problem_t>(src[0], src[1], src[2], fc_const);
						cc(c, HydroSystem<problem_t>::energy_index) += eb_ghost - eb_src;
					});
				}
			}
		}
	}
#else
	amrex::ignore_unused(state_cc, state_fc, lev);
#endif
}

template <typename problem_t>
template <int boundary_dim, quokka::direction face_dir, int ncomp>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<problem_t>::setConstantDirichletBCFaceVarLo(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar_fc,
							  amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, ncomp> const &values)
{
	static_assert(boundary_dim >= 0 && boundary_dim < AMREX_SPACEDIM, "boundary_dim must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> lo = box.loVect3d();

	// Get the cell index for the specified boundary dimension
	int cellIdx = 0;
	if constexpr (boundary_dim == 0) {
		cellIdx = i;
	} else if constexpr (boundary_dim == 1) {
		cellIdx = j;
	} else if constexpr (boundary_dim == 2) {
		cellIdx = k;
	}

	// Check if on lower boundary in the specified dimension and set value based on face direction
	// For face variables: the face normal to the boundary uses inclusive comparison (<=),
	// while tangent faces use exclusive comparison (<).
	// This is because for N cells, there are N+1 face variables in the normal direction.
	const bool is_on_boundary = [&]() {
		if (face_dir == quokka::direction::x && boundary_dim == 0) {
			return cellIdx <= lo[boundary_dim]; // inclusive for x-faces on x-boundary
		}
		if (face_dir == quokka::direction::y && boundary_dim == 1) {
			return cellIdx <= lo[boundary_dim]; // inclusive for y-faces on y-boundary
		}
		if (face_dir == quokka::direction::z && boundary_dim == 2) {
			return cellIdx <= lo[boundary_dim]; // inclusive for z-faces on z-boundary
		}
		return cellIdx < lo[boundary_dim]; // exclusive for tangent faces
	}();

	if (is_on_boundary) {
		// Select the appropriate value based on face direction
		amrex::Real value = 0.0;
		switch (face_dir) {
			case quokka::direction::x:
				value = values[0];
				break;
			case quokka::direction::y:
				value = values[1];
				break;
			case quokka::direction::z:
				value = values[2];
				break;
			case quokka::direction::na:
				break; // do nothing
		}

		// Set the first component (mhdFirstIndex) with the selected value
		if (face_dir != quokka::direction::na) {
			consVar_fc(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) = value;
		}
	}
}

template <typename problem_t>
template <int boundary_dim, quokka::direction face_dir, int ncomp>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AMRSimulation<problem_t>::setConstantDirichletBCFaceVarHi(amrex::IntVect const &iv, amrex::Array4<amrex::Real> const &consVar_fc,
							  amrex::GeometryData const &geom, amrex::GpuArray<amrex::Real, ncomp> const &values)
{
	static_assert(boundary_dim >= 0 && boundary_dim < AMREX_SPACEDIM, "boundary_dim must be in range [0, AMREX_SPACEDIM)");

	// Get cell indices
	auto const [i, j, k] = iv.dim3();

	// Get domain bounds
	amrex::Box const &box = geom.Domain();
	const amrex::GpuArray<int, 3> hi = box.hiVect3d();

	// Get the cell index for the specified boundary dimension
	int cellIdx = 0;
	if constexpr (boundary_dim == 0) {
		cellIdx = i;
	} else if constexpr (boundary_dim == 1) {
		cellIdx = j;
	} else if constexpr (boundary_dim == 2) {
		cellIdx = k;
	}

	// Check if on upper boundary in the specified dimension and set value based on face direction
	// Note that both lo and hi are inclusive bounds, i.e. for a dimension with 8 cells, the bounds are 0 and 7.
	if (cellIdx > hi[boundary_dim]) {
		// Select the appropriate value based on face direction
		amrex::Real value = 0.0;
		switch (face_dir) {
			case quokka::direction::x:
				value = values[0];
				break;
			case quokka::direction::y:
				value = values[1];
				break;
			case quokka::direction::z:
				value = values[2];
				break;
			case quokka::direction::na:
				break; // do nothing
		}

		// Set the first component (mhdFirstIndex) with the selected value
		if (face_dir != quokka::direction::na) {
			consVar_fc(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex) = value;
		}
	}
}

// Compute a new multifab 'mf' by copying in state from valid region and filling
// ghost cells
// NOTE: This implementation is only used by AdvectionSimulation.
//  QuokkaSimulation provides its own implementation.
template <typename problem_t>
void AMRSimulation<problem_t>::FillPatch(int lev, amrex::Real time, amrex::MultiFab &mf, int icomp, int ncomp, quokka::centering cen, quokka::direction dir,
					 FillPatchType fptype)
{
	BL_PROFILE("AMRSimulation::FillPatch()"); // NOLINT(misc-const-correctness)

	amrex::Vector<amrex::MultiFab *> cmf;
	amrex::Vector<amrex::MultiFab *> fmf;
	amrex::Vector<amrex::Real> ctime;
	amrex::Vector<amrex::Real> ftime;

	if (lev == 0) {
		// in this case, should return either state_new_[lev] or state_old_[lev]
		GetData(lev, time, fmf, ftime, cen, dir);
	} else {
		// in this case, should return either state_new_[lev] or state_old_[lev]
		// returns old state, new state, or both depending on 'time'
		GetData(lev, time, fmf, ftime, cen, dir);
		GetData(lev - 1, time, cmf, ctime, cen, dir);
	}

	if (cen == quokka::centering::cc) {
		FillPatchWithData(lev, time, mf, cmf, ctime, fmf, ftime, icomp, ncomp, BCs_cc_, cen, dir, fptype, InterpHookNone, InterpHookNone);
	} else if (cen == quokka::centering::fc) {
		FillPatchWithData(lev, time, mf, cmf, ctime, fmf, ftime, icomp, ncomp, BCs_fc_, cen, dir, fptype, InterpHookNone, InterpHookNone);
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::setInitialConditionsAtLevel_cc(int level, amrex::Real time)
{
	const int ncomp_cc = Physics_Indices<problem_t>::nvarTotal_cc;
	const int nghost_cc = nghost_cc_;
	// iterate over the domain
	for (amrex::MFIter iter(state_new_cc_[level]); iter.isValid(); ++iter) {
		quokka::grid grid_elem(state_new_cc_[level].array(iter), iter.validbox(), geom[level].CellSizeArray(), geom[level].ProbLoArray(),
				       geom[level].ProbHiArray(), quokka::centering::cc, quokka::direction::na);
		// set initial conditions defined by the user
		setInitialConditionsOnGrid(grid_elem);
	}
	// check that the valid state_new_cc_[level] is properly filled
	AMREX_ALWAYS_ASSERT(!state_new_cc_[level].contains_nan(0, ncomp_cc));
	// fill ghost zones
	fillBoundaryConditions(state_new_cc_[level], state_new_cc_[level], level, time, quokka::centering::cc, quokka::direction::na, InterpHookNone,
			       InterpHookNone, FillPatchType::fillpatch_function);
	// copy to state_old_cc_ (including ghost zones)
	state_old_cc_[level].ParallelCopy(state_new_cc_[level], 0, 0, ncomp_cc, nghost_cc, nghost_cc);
}

template <typename problem_t> void AMRSimulation<problem_t>::setInitialConditionsAtLevel_fc(int level, amrex::Real time)
{
	const int ncomp_per_dim_fc = Physics_Indices<problem_t>::nvarPerDim_fc;
	const int nghost_fc = nghost_fc_;
	// for each face-centering
	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		// initialize to zero
		state_new_fc_[level][idim].setVal(0.);
		// iterate over the domain and re-initialise data
		for (amrex::MFIter iter(state_new_fc_[level][idim]); iter.isValid(); ++iter) {
			quokka::grid grid_elem(state_new_fc_[level][idim].array(iter), iter.validbox(), geom[level].CellSizeArray(), geom[level].ProbLoArray(),
					       geom[level].ProbHiArray(), quokka::centering::fc, static_cast<quokka::direction>(idim));
			// set initial conditions defined by the user
			setInitialConditionsOnGridFaceVars(grid_elem);
		}
		{
			// sync overlapping face-centred data
			const auto &periodicity = geom[level].periodicity();
			auto owner_mask = amrex::OwnerMask(state_new_fc_[level][idim], periodicity);
			state_new_fc_[level][idim].OverrideSync(*owner_mask, periodicity);
		}
		// check that the valid state_new_fc_[level][idim] data is filled properly
		AMREX_ALWAYS_ASSERT(!state_new_fc_[level][idim].contains_nan(0, ncomp_per_dim_fc));
		// fill ghost zones
		// N.B. for face-centered fields, we must use FillPatchType::fillpatch_function
		fillBoundaryConditions(state_new_fc_[level][idim], state_new_fc_[level][idim], level, time, quokka::centering::fc,
				       static_cast<quokka::direction>(idim), InterpHookNone, InterpHookNone, FillPatchType::fillpatch_function);
		state_old_fc_[level][idim].ParallelCopy(state_new_fc_[level][idim], 0, 0, ncomp_per_dim_fc, nghost_fc, nghost_fc);
	}
}

// Make a new level from scratch using provided BoxArray and
// DistributionMapping. Only used during initialization. Overrides the pure
// virtual function in AmrCore
template <typename problem_t>
void AMRSimulation<problem_t>::MakeNewLevelFromScratch(int level, amrex::Real time, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm)
{
	BL_PROFILE("AMRSimulation::MakeNewLevelFromScratch()"); // NOLINT(misc-const-correctness)

	// define empty MultiFab containers with the right number of components and ghost-zones

	// cell-centred
	const int ncomp_cc = Physics_Indices<problem_t>::nvarTotal_cc;
	const int nghost_cc = nghost_cc_;
	state_new_cc_[level].define(ba, dm, ncomp_cc, nghost_cc);
	state_old_cc_[level].define(ba, dm, ncomp_cc, nghost_cc);
	max_signal_speed_[level].define(ba, dm, 1, nghost_cc);

	tNew_[level] = time;
	tOld_[level] = time - 1.e200;

	if (level > 0 && (do_reflux != 0)) {
		flux_reg_[level] = std::make_unique<amrex::FluxRegister>(ba, dm, refRatio(level - 1), level, ncomp_cc);
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			const int nemf_vars = 1;
			emf_reg_[level] = std::make_unique<amrex::EdgeFluxRegister>(ba, boxArray(level - 1), dm, DistributionMap(level - 1), Geom(level),
										    Geom(level - 1), nemf_vars);
		}
	}

	// face-centred
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		const int ncomp_per_dim_fc = Physics_Indices<problem_t>::nvarPerDim_fc;
		const int nghost_fc = nghost_fc_;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			state_new_fc_[level][idim] =
			    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
			state_old_fc_[level][idim] =
			    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
		}
	}

	// precalculate any required data (e.g., data table; as implemented by the
	// user) before initialising state variables
	preCalculateInitialConditions();

	// initial state variables
	setInitialConditionsAtLevel_cc(level, time);
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		setInitialConditionsAtLevel_fc(level, time);
	}

	// set flag
	areInitialConditionsDefined_ = true;
}

template <typename problem_t>
template <typename PreInterpHook, typename PostInterpHook>
void AMRSimulation<problem_t>::fillBoundaryConditions(amrex::MultiFab &S_filled, amrex::MultiFab &state, int const lev, amrex::Real const time,
						      quokka::centering cen, quokka::direction dir, PreInterpHook const &pre_interp,
						      PostInterpHook const &post_interp, FillPatchType fptype)
{
	BL_PROFILE("AMRSimulation::fillBoundaryConditions()"); // NOLINT(misc-const-correctness)

	// On a single level, any periodic boundaries are filled first
	// 	then built-in boundary conditions are filled (with amrex::FilccCell()),
	//	then user-defined Dirichlet boundary conditions are filled.
	// (N.B.: The user-defined boundary function is called for *all* ghost cells.)

	// [NOTE: If user-defined and periodic boundaries are both used
	//  (for different coordinate dimensions), the edge/corner cells *will* be
	//  filled by amrex::FilccCell(). Remember to fill *all* variables in the
	//  MultiFab, e.g., both hydro and radiation).

	if ((cen != quokka::centering::cc) && (cen != quokka::centering::fc)) {
		amrex::Print() << "Centering passed to fillBoundaryConditions(): " << static_cast<int>(cen) << "\n";
		throw std::runtime_error("Only cell-centred (cc) and face-centred (fc) variables are supported, thus far.");
	}

	amrex::Vector<amrex::BCRec> BCs;
	if (cen == quokka::centering::cc) {
		BCs = BCs_cc_;
	} else if (cen == quokka::centering::fc) {
		BCs = BCs_fc_;
	}

	if (lev > 0) { // refined level
		amrex::Vector<amrex::MultiFab *> fineData{&state};
		amrex::Vector<amrex::Real> fineTime = {time};
		amrex::Vector<amrex::MultiFab *> coarseData;
		amrex::Vector<amrex::Real> coarseTime;

		// returns old state, new state, or both depending on 'time'
		GetData(lev - 1, time, coarseData, coarseTime, cen, dir);
		AMREX_ASSERT(!state.contains_nan(0, state.nComp()));

		for (auto &i : coarseData) {
			AMREX_ASSERT(!i->contains_nan(0, state.nComp()));
			AMREX_ASSERT(!i->contains_nan()); // check ghost zones
			amrex::ignore_unused(i);
		}

		FillPatchWithData(lev, time, S_filled, coarseData, coarseTime, fineData, fineTime, 0, S_filled.nComp(), BCs, cen, dir, fptype, pre_interp,
				  post_interp);
	} else { // level 0
		// fill internal and periodic boundaries, ignoring corners (cross=true)
		// (there is no performance benefit for this in practice)
		// state.FillBoundary(geom[lev].periodicity(), true);
		state.FillBoundary(geom[lev].periodicity());

		if (!geom[lev].isAllPeriodic()) {
			if (cen == quokka::centering::cc) {
				// create cell-centered boundary functor
				amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>> boundaryFunctor =
				    amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>{setBoundaryFunctor<problem_t>{}};
				amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>> physicalBoundaryFunctor(geom[lev], BCs,
																  boundaryFunctor);
				// fill physical boundaries
				physicalBoundaryFunctor(state, 0, state.nComp(), state.nGrowVect(), time, 0);
			} else if (cen == quokka::centering::fc) {
				// create face-centered boundary functor using the passed direction
				amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>> boundaryFunctor =
				    amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>{setBoundaryFunctorFaceVar<problem_t>{dir}};
				amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>> physicalBoundaryFunctor(geom[lev], BCs,
																	 boundaryFunctor);
				// fill physical boundaries
				physicalBoundaryFunctor(state, 0, state.nComp(), state.nGrowVect(), time, 0);
			}
		}
	}

	// ensure that there are no NaNs (can happen when domain boundary filling is
	// unimplemented or malfunctioning)
	AMREX_ASSERT(!S_filled.contains_nan(0, S_filled.nComp()));
	AMREX_ASSERT(!S_filled.contains_nan()); // check ghost zones (usually this is caused by
						// forgetting to fill some components when
						// using custom Dirichlet BCs, e.g., radiation
						// variables in a hydro-only problem)
}

// Compute a new multifab 'mf' by copying in state from given data and filling
// ghost cells
template <typename problem_t>
template <typename PreInterpHook, typename PostInterpHook>
void AMRSimulation<problem_t>::FillPatchWithData(int lev, amrex::Real time, amrex::MultiFab &mf, amrex::Vector<amrex::MultiFab *> &coarseData,
						 amrex::Vector<amrex::Real> &coarseTime, amrex::Vector<amrex::MultiFab *> &fineData,
						 amrex::Vector<amrex::Real> &fineTime, int icomp, int ncomp, amrex::Vector<amrex::BCRec> &BCs,
						 quokka::centering &cen, quokka::direction dir, FillPatchType fptype, PreInterpHook const &pre_interp,
						 PostInterpHook const &post_interp)
{
	BL_PROFILE("AMRSimulation::FillPatchWithData()"); // NOLINT(misc-const-correctness)

	amrex::MFInterpolater *mapper_cc = getAmrInterpolaterCellCentered();

	if (fptype == FillPatchType::fillpatch_class) {
		if (fillpatcher_[lev] == nullptr) {
			fillpatcher_[lev] = std::make_unique<amrex::FillPatcher<amrex::MultiFab>>(
			    grids[lev], dmap[lev], geom[lev], grids[lev - 1], dmap[lev - 1], geom[lev - 1], mf.nGrowVect(), mf.nComp(), mapper_cc);
		}
	}

	// create functor to fill ghost zones at domain boundaries
	// (note that domain boundaries may be present at any refinement level)
	amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>> boundaryFunctor_cc(setBoundaryFunctor<problem_t>{});
	amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>> finePhysicalBoundaryFunctor_cc(geom[lev], BCs, boundaryFunctor_cc);

	amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>> boundaryFunctor_fc(setBoundaryFunctorFaceVar<problem_t>{dir});
	amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>> finePhysicalBoundaryFunctor_fc(geom[lev], BCs, boundaryFunctor_fc);

	if (lev == 0) { // NOTE: used by RemakeLevel
		// copies interior zones, fills ghost zones
		if (cen == quokka::centering::cc) {
			amrex::FillPatchSingleLevel(mf, time, fineData, fineTime, 0, icomp, ncomp, geom[lev], finePhysicalBoundaryFunctor_cc, 0);
		} else if (cen == quokka::centering::fc) {
			amrex::FillPatchSingleLevel(mf, time, fineData, fineTime, 0, icomp, ncomp, geom[lev], finePhysicalBoundaryFunctor_fc, 0);
		}
	} else {
		amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>> coarsePhysicalBoundaryFunctor_cc(geom[lev - 1], BCs,
															   boundaryFunctor_cc);
		amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>> coarsePhysicalBoundaryFunctor_fc(geom[lev - 1], BCs,
																  boundaryFunctor_fc);

		// copies interior zones, fills ghost zones with space-time interpolated
		// data
		if (fptype == FillPatchType::fillpatch_class) {
			if (cen == quokka::centering::cc) {
				// N.B.: this only works for cell-centered data
				fillpatcher_[lev]->fill(mf, mf.nGrowVect(), time, coarseData, coarseTime, fineData, fineTime, 0, icomp, ncomp,
							coarsePhysicalBoundaryFunctor_cc, 0, finePhysicalBoundaryFunctor_cc, 0, BCs, 0, pre_interp,
							post_interp);
			} else {
				// AMReX only implements FillPatch class for cell-centered data
				// See extern/amrex/Src/AmrCore/AMReX_FillPatcher.H
				// AMReX PR with explanation: https://github.com/AMReX-Codes/amrex/pull/2972
				amrex::Abort("FillPatchType::fillpatch_class is not implemented for non-cell-centered data! Use "
					     "FillPatchType::fillpatch_function instead.");
			}
		} else {
			if (cen == quokka::centering::cc) {
				amrex::FillPatchTwoLevels(mf, time, coarseData, coarseTime, fineData, fineTime, 0, icomp, ncomp, geom[lev - 1], geom[lev],
							  coarsePhysicalBoundaryFunctor_cc, 0, finePhysicalBoundaryFunctor_cc, 0, refRatio(lev - 1),
							  getAmrInterpolaterCellCentered(), BCs, 0, pre_interp, post_interp);
			} else if (cen == quokka::centering::fc) {
				amrex::FillPatchTwoLevels(mf, time, coarseData, coarseTime, fineData, fineTime, 0, icomp, ncomp, geom[lev - 1], geom[lev],
							  coarsePhysicalBoundaryFunctor_fc, 0, finePhysicalBoundaryFunctor_fc, 0, refRatio(lev - 1),
							  getAmrInterpolaterFaceCentered(), BCs, 0, pre_interp, post_interp);
			} else {
				amrex::Abort("AMR interpolation is not implemented for this zone centering!");
			}
		}
	}
}

// Fill an entire multifab by interpolating from the coarser level
// this comes into play when a new level of refinement appears
template <typename problem_t>
void AMRSimulation<problem_t>::FillCoarsePatch(int lev, amrex::Real time, amrex::MultiFab &mf, int icomp, int ncomp, amrex::Vector<amrex::BCRec> &BCs,
					       quokka::centering cen, quokka::direction dir)
{							// here neco
	BL_PROFILE("AMRSimulation::FillCoarsePatch()"); // NOLINT(misc-const-correctness)

	AMREX_ASSERT(lev > 0);

	amrex::Vector<amrex::MultiFab *> cmf;
	amrex::Vector<amrex::Real> ctime;
	GetData(lev - 1, time, cmf, ctime, cen, dir);

	if (cmf.size() != 1) {
		amrex::Abort("FillCoarsePatch: how did this happen?");
	}

	amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>> boundaryFunctor(setBoundaryFunctor<problem_t>{});
	amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>> finePhysicalBoundaryFunctor(geom[lev], BCs, boundaryFunctor);
	amrex::PhysBCFunct<amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>> coarsePhysicalBoundaryFunctor(geom[lev - 1], BCs, boundaryFunctor);

	if (cen == quokka::centering::cc) {
		amrex::InterpFromCoarseLevel(mf, time, *cmf[0], 0, icomp, ncomp, geom[lev - 1], geom[lev], coarsePhysicalBoundaryFunctor, 0,
					     finePhysicalBoundaryFunctor, 0, refRatio(lev - 1), getAmrInterpolaterCellCentered(), BCs, 0);
	} else if (cen == quokka::centering::fc) {
		amrex::Interpolater *face_mapper = &amrex::face_divfree_interp;
		amrex::InterpFromCoarseLevel(mf, time, *cmf[0], 0, icomp, ncomp, geom[lev - 1], geom[lev], coarsePhysicalBoundaryFunctor, 0,
					     finePhysicalBoundaryFunctor, 0, refRatio(lev - 1), face_mapper, BCs, 0);
	} else {
		amrex::Abort("AMR interpolation is not implemented for this zone centering!");
	}
}

// Fill face-centred data for all directions simultaneously using divergence-free interpolation
template <typename problem_t>
void AMRSimulation<problem_t>::FillCoarsePatchFaceArray(int lev, amrex::Real time, amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> &mf_array, int icomp,
							int ncomp, amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> &BCs_array)
{
	BL_PROFILE("AMRSimulation::FillCoarsePatchFaceArray()"); // NOLINT(misc-const-correctness)

	AMREX_ASSERT(lev > 0);

	amrex::Array<amrex::Vector<amrex::MultiFab *>, AMREX_SPACEDIM> cmf_array;
	amrex::Vector<amrex::Real> ctime;
	GetDataFaceArray(lev - 1, time, cmf_array, ctime);

	if (ctime.size() != 1) {
		amrex::Abort("FillCoarsePatchFaceArray: time interpolation not yet implemented for face arrays");
	}

	amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> cmf_ptrs;
	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		if (cmf_array[idim].size() != 1) {
			amrex::Abort("FillCoarsePatchFaceArray: unexpected number of face-centred MultiFabs");
		}
		cmf_ptrs[idim] = cmf_array[idim][0];
	}

	using BndryFunc = amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>;
	amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> finePhysicalBoundaryFunctor;
	amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> coarsePhysicalBoundaryFunctor;

	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		const auto dir = static_cast<quokka::direction>(idim);
		BndryFunc boundaryFunctor(setBoundaryFunctorFaceVar<problem_t>{dir});
		finePhysicalBoundaryFunctor[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev], BCs_array[idim], boundaryFunctor);
		coarsePhysicalBoundaryFunctor[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev - 1], BCs_array[idim], boundaryFunctor);
	}

	amrex::InterpFromCoarseLevel(mf_array, time, cmf_ptrs, 0, icomp, ncomp, geom[lev - 1], geom[lev], coarsePhysicalBoundaryFunctor, 0,
				     finePhysicalBoundaryFunctor, 0, refRatio(lev - 1), &amrex::face_divfree_interp, BCs_array, 0);
}

// Fill face-centred data for all directions simultaneously, preserving existing fine data on
// overlapping coverage and divergence-preservingly interpolating from coarse elsewhere.
template <typename problem_t>
void AMRSimulation<problem_t>::FillPatchFaceArray(int lev, amrex::Real time, amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> &mf_array, int icomp, int ncomp,
						  amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> &BCs_array)
{
	BL_PROFILE("AMRSimulation::FillPatchFaceArray()"); // NOLINT(misc-const-correctness)

	AMREX_ASSERT(lev > 0);

	amrex::Array<amrex::Vector<amrex::MultiFab *>, AMREX_SPACEDIM> cmf_array;
	amrex::Array<amrex::Vector<amrex::MultiFab *>, AMREX_SPACEDIM> fmf_array;
	amrex::Vector<amrex::Real> ctime;
	amrex::Vector<amrex::Real> ftime;
	GetDataFaceArray(lev - 1, time, cmf_array, ctime);
	GetDataFaceArray(lev, time, fmf_array, ftime);

	amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cmf;
	for (int itime = 0; itime < static_cast<int>(ctime.size()); ++itime) {
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> level_mfs;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			level_mfs[idim] = cmf_array[idim][itime];
		}
		cmf.push_back(level_mfs);
	}
	amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fmf;
	for (int itime = 0; itime < static_cast<int>(ftime.size()); ++itime) {
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> level_mfs;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			level_mfs[idim] = fmf_array[idim][itime];
		}
		fmf.push_back(level_mfs);
	}

	using BndryFunc = amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>;
	amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> finePhysicalBoundaryFunctor;
	amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> coarsePhysicalBoundaryFunctor;

	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		const auto dir = static_cast<quokka::direction>(idim);
		BndryFunc boundaryFunctor(setBoundaryFunctorFaceVar<problem_t>{dir});
		finePhysicalBoundaryFunctor[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev], BCs_array[idim], boundaryFunctor);
		coarsePhysicalBoundaryFunctor[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev - 1], BCs_array[idim], boundaryFunctor);
	}

	amrex::FillPatchTwoLevels(mf_array, time, cmf, ctime, fmf, ftime, 0, icomp, ncomp, geom[lev - 1], geom[lev], coarsePhysicalBoundaryFunctor, 0,
				  finePhysicalBoundaryFunctor, 0, refRatio(lev - 1), &amrex::face_divfree_interp, BCs_array, 0);
}

// utility to copy in data from state_old_cc_[lev] and/or state_new_cc_[lev]
// into another multifab
template <typename problem_t>
void AMRSimulation<problem_t>::GetData(int lev, amrex::Real time, amrex::Vector<amrex::MultiFab *> &data, amrex::Vector<amrex::Real> &datatime,
				       quokka::centering cen, quokka::direction dir)
{
	BL_PROFILE("AMRSimulation::GetData()"); // NOLINT(misc-const-correctness)

	if ((cen != quokka::centering::cc) && (cen != quokka::centering::fc)) {
		amrex::Print() << "Centering passed to GetData(): " << static_cast<int>(cen) << "\n";
		throw std::runtime_error("Only cell-centred (cc) and face-centred (fc) variables are supported, thus far.");
	}

	data.clear();
	datatime.clear();

	const int dim = static_cast<int>(dir);

	if (amrex::almostEqual(time, tNew_[lev], 5)) { // if time == tNew_[lev] within roundoff
		datatime.push_back(tNew_[lev]);
		if (cen == quokka::centering::cc) {
			data.push_back(&state_new_cc_[lev]);
		} else if (cen == quokka::centering::fc) {
			data.push_back(&state_new_fc_[lev][dim]);
		}
	} else if (amrex::almostEqual(time, tOld_[lev], 5)) { // if time == tOld_[lev] within roundoff
		datatime.push_back(tOld_[lev]);
		if (cen == quokka::centering::cc) {
			data.push_back(&state_old_cc_[lev]);
		} else if (cen == quokka::centering::fc) {
			data.push_back(&state_old_fc_[lev][dim]);
		}
	} else { // otherwise return both old and new states for interpolation
		datatime.push_back(tOld_[lev]);
		datatime.push_back(tNew_[lev]);
		if (cen == quokka::centering::cc) {
			data.push_back(&state_old_cc_[lev]);
			data.push_back(&state_new_cc_[lev]);
		} else if (cen == quokka::centering::fc) {
			data.push_back(&state_old_fc_[lev][dim]);
			data.push_back(&state_new_fc_[lev][dim]);
		}
	}
}

// Retrieve face-centred data for all spatial directions at the requested time
template <typename problem_t>
void AMRSimulation<problem_t>::GetDataFaceArray(int lev, amrex::Real time, amrex::Array<amrex::Vector<amrex::MultiFab *>, AMREX_SPACEDIM> &data_array,
						amrex::Vector<amrex::Real> &datatime)
{
	BL_PROFILE("AMRSimulation::GetDataFaceArray()"); // NOLINT(misc-const-correctness)

	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		data_array[idim].clear();
	}
	datatime.clear();

	if (amrex::almostEqual(time, tNew_[lev], 5)) {
		datatime.push_back(tNew_[lev]);
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			data_array[idim].push_back(&state_new_fc_[lev][idim]);
		}
	} else if (amrex::almostEqual(time, tOld_[lev], 5)) {
		datatime.push_back(tOld_[lev]);
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			data_array[idim].push_back(&state_old_fc_[lev][idim]);
		}
	} else {
		datatime.push_back(tOld_[lev]);
		datatime.push_back(tNew_[lev]);
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			data_array[idim].push_back(&state_old_fc_[lev][idim]);
			data_array[idim].push_back(&state_new_fc_[lev][idim]);
		}
	}
}

// average down on all levels
template <typename problem_t> void AMRSimulation<problem_t>::AverageDown()
{
	BL_PROFILE("AMRSimulation::AverageDown()"); // NOLINT(misc-const-correctness)

	for (int lev = finest_level - 1; lev >= 0; --lev) {
		AverageDownTo(lev);
	}
}

// set covered coarse cells to be the average of overlying fine cells
template <typename problem_t> void AMRSimulation<problem_t>::AverageDownTo(int crse_lev)
{
	BL_PROFILE("AMRSimulation::AverageDownTo()"); // NOLINT(misc-const-correctness)

	// cell-centred
	amrex::average_down(state_new_cc_[crse_lev + 1], state_new_cc_[crse_lev], geom[crse_lev + 1], geom[crse_lev], 0, state_new_cc_[crse_lev].nComp(),
			    refRatio(crse_lev));

	// face-centred
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		// for each face-centering (number of dimensions)
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			amrex::average_down_faces(state_new_fc_[crse_lev + 1][idim], state_new_fc_[crse_lev][idim], refRatio(crse_lev), geom[crse_lev]);
		}
	}
}

template <typename problem_t> template <typename F> auto AMRSimulation<problem_t>::computeVolumeIntegral(F const &user_f) -> amrex::Real
{
	return quokka::computeVolumeIntegral<problem_t>(finest_level, state_new_cc_, state_new_fc_, Geom(), refRatio(), user_f);
}

template <typename problem_t> void AMRSimulation<problem_t>::InitParticles()
{
	const BL_PROFILE("AMRSimulation::InitParticles()");
	if (do_tracers != 0) {
		AMREX_ASSERT(TracerPC == nullptr);
		TracerPC = std::make_unique<amrex::AmrTracerParticleContainer>(this);

		const amrex::AmrTracerParticleContainer::ParticleInitData pdata = {
		    .real_struct_data = {AMREX_D_DECL(0.0, 0.0, 0.0)},
		    .int_struct_data = {},
		    .real_array_data = {},
		    .int_array_data = {},
		};

		TracerPC->SetVerbose(0);
		TracerPC->InitOnePerCell(0.5, 0.5, 0.5, pdata);
		TracerPC->Redistribute();
	}
}

#if AMREX_SPACEDIM == 3
template <typename problem_t> void AMRSimulation<problem_t>::InitPhyParticles(amrex::Vector<amrex::BoxArray> const *header_box_arrays)
{
	const BL_PROFILE("AMRSimulation::InitPhyParticles()");
	// Verify that particle_switch is of the correct type
	detail::verify_particle_switch_type<problem_t>();

	// Read particle parameters from input file
	quokka::particleParmParse<problem_t>();

	// Sink and Star both accrete via the same accretion-rate buffer (see particleMeshInteraction).
	// Enabling both would double-apply gas removal: computeSinkAccretion accumulates into the shared
	// buffer once per accreting type, then applySinkAccretion applies UpdateHydroState once per type.
	// To support multiple accreting particle types in the future, the accretion dispatch would need
	// to be refactored: buffer all accretion rates first, compute a combined rate with a single
	// limiting factor, and apply accretion on all types using that shared limit.
	static_assert(!(Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Sink) ||
			  !(Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Star),
		      "Sink and Star particles cannot both be enabled. "
		      "Both accrete via the same accretion-rate buffer and would double-apply gas removal. "
		      "See the comment above for how to fix this if combined Sink+Star accretion is needed.");

	const bool is_restart = (header_box_arrays != nullptr);

	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Rad) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::Rad>(RadParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(RadParticles == nullptr);

			// Create particle container
			RadParticles = std::make_unique<quokka::RadParticleContainer<problem_t>>(this);
			RadParticles->SetVerbose(0);

			// Register with particle register - Rad particles do not allow creation
			particleRegister_.template registerParticleType<quokka::ParticleType::Rad>(RadParticles.get());

			// Initialize particles through user-defined function
			createInitialRadParticles();
		}
	}

	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::CIC) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::CIC>(CICParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(CICParticles == nullptr);

			// Create particle container
			CICParticles = std::make_unique<quokka::CICParticleContainer>(this);
			CICParticles->SetVerbose(0);

			// Register with particle register - CIC particles allow creation
			particleRegister_.template registerParticleType<quokka::ParticleType::CIC>(CICParticles.get());

			// Initialize particles through user-defined function
			createInitialCICParticles();
		}
	}

	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::CICRad) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::CICRad>(CICRadParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(CICRadParticles == nullptr);

			// Create particle container
			CICRadParticles = std::make_unique<quokka::CICRadParticleContainer<problem_t>>(this);
			CICRadParticles->SetVerbose(0);

			// Register with particle register - CICRad particles do not allow creation
			particleRegister_.template registerParticleType<quokka::ParticleType::CICRad>(CICRadParticles.get());

			// Initialize particles through user-defined function
			createInitialCICRadParticles();
		}
	}

	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::StochasticStellarPop) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::StochasticStellarPop>(StochasticStellarPopParticles,
													      *header_box_arrays);
		} else {
			AMREX_ASSERT(StochasticStellarPopParticles == nullptr);

			static_assert(Physics_Traits<problem_t>::unit_system == UnitSystem::CGS, "UnitSystem must be CGS for StochasticStellarPop particles");

			// Create particle container
			StochasticStellarPopParticles = std::make_unique<quokka::StochasticStellarPopParticleContainer<problem_t>>(this);
			StochasticStellarPopParticles->SetVerbose(0);

			// Register with particle register - StochasticStellarPop particles allow creation
			particleRegister_.template registerParticleType<quokka::ParticleType::StochasticStellarPop>(StochasticStellarPopParticles.get());

			// Initialize particles through user-defined function
			createInitialStochasticStellarPopParticles();
		}
	}

	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Star) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::Star>(StarParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(StarParticles == nullptr);
			static_assert(Physics_Traits<problem_t>::unit_system == UnitSystem::CGS, "UnitSystem must be CGS for Star particles");

			StarParticles = std::make_unique<quokka::StarParticleContainer<problem_t>>(this);
			StarParticles->SetVerbose(0);

			particleRegister_.template registerParticleType<quokka::ParticleType::Star>(StarParticles.get());

			createInitialStarParticles();
		}
	}
	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Sink) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::Sink>(SinkParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(SinkParticles == nullptr);

			// Create particle container
			SinkParticles = std::make_unique<quokka::SinkParticleContainer>(this);
			SinkParticles->SetVerbose(0);

			// Register with particle register - Sink particles allow creation
			particleRegister_.template registerParticleType<quokka::ParticleType::Sink>(SinkParticles.get());

			// Initialize particles through user-defined function
			createInitialSinkParticles();

			// The accretion accumulators (mdot, Lx, Ly, Lz) belong to the accretion machinery, not to
			// the problem generator: ComputeAccretionInBox() updates the angular momentum with +=, so it
			// must start from zero. Problem generators typically seed sinks with InitFromAsciiFile(),
			// which only writes the components present in the file and leaves the rest indeterminate.
			// Zero them here so every problem gets this for free. Not needed on restart, where the
			// checkpoint restores every component.
			quokka::ParticleUtils::zeroRealComponentsFrom(SinkParticles.get(), quokka::SinkParticleMdotIdx);
		}
	}
	if constexpr (Particle_Traits<problem_t>::particle_switch & ParticleSwitch::Test) {
		if (is_restart) {
			initializeParticleContainerFromCheckpoint<quokka::ParticleType::Test>(TestParticles, *header_box_arrays);
		} else {
			AMREX_ASSERT(TestParticles == nullptr);

			// Create particle container
			TestParticles = std::make_unique<quokka::TestParticleContainer<problem_t>>(this);
			TestParticles->SetVerbose(0);

			// Register with particle register - Test particles have all features enabled
			particleRegister_.template registerParticleType<quokka::ParticleType::Test>(TestParticles.get());

			// Initialize particles through user-defined function
			createInitialTestParticles();
		}
	}

	particleRegister_.redistribute(0);
}
#endif // AMREX_SPACEDIM == 3

// get plotfile name
template <typename problem_t> auto AMRSimulation<problem_t>::PlotFileName(int lev) const -> std::string { return amrex::Concatenate(plot_file, lev, 7); }

// get plotfile name
template <typename problem_t> auto AMRSimulation<problem_t>::CustomPlotFileName(const char *base, int lev) const -> std::string
{
	const std::string base_str(base);
	return amrex::Concatenate(base_str, lev, 7);
}

template <typename problem_t>
void AMRSimulation<problem_t>::AverageFCToCC(amrex::MultiFab &mf_cc, const amrex::MultiFab &mf_fc, int idim, int dstcomp_start, int srccomp_start,
					     int srccomp_total) const
{
	int di = 0;
	int dj = 0;
	int dk = 0;
	if (idim == 0) {
		di = 1;
	} else if (idim == 1) {
		dj = 1;
	} else if (idim == 2) {
		dk = 1;
	}
	// iterate over the domain
	auto const &state_cc = mf_cc.arrays();
	auto const &state_fc = mf_fc.const_arrays();
	int const ng_cc = mf_cc.nGrow();
	int const ng_fc = mf_fc.nGrow();
	AMREX_ALWAYS_ASSERT(ng_cc <= ng_fc); // if this is false, we can't fill the ghost cells!
	amrex::ParallelFor(mf_cc, amrex::IntVect(AMREX_D_DECL(ng_cc, ng_cc, ng_cc)), [=] AMREX_GPU_DEVICE(int boxidx, int i, int j, int k) {
		for (int icomp = 0; icomp < srccomp_total; ++icomp) {
			state_cc[boxidx](i, j, k, dstcomp_start + icomp) =
			    0.5 * (state_fc[boxidx](i, j, k, srccomp_start + icomp) + state_fc[boxidx](i + di, j + dj, k + dk, srccomp_start + icomp));
		}
	});
	amrex::Gpu::streamSynchronize();
}

template <typename problem_t>
void AMRSimulation<problem_t>::FillPlotFileScratchFaceData(const int finest_lev_to_fill, const int nghost_fc_, const int idim,
							   amrex::Vector<amrex::MultiFab> &scratch_fc)
{
	AMREX_ASSERT(finest_lev_to_fill <= finest_level);
	scratch_fc.clear();

	if constexpr (Physics_Indices<problem_t>::nvarPerDim_fc > 0) {
		scratch_fc.reserve(finest_lev_to_fill + 1);
		auto const dir = static_cast<quokka::direction>(idim);

		for (int lev = 0; lev <= finest_lev_to_fill; ++lev) {
			scratch_fc.emplace_back(state_new_fc_[lev][idim].boxArray(), state_new_fc_[lev][idim].DistributionMap(),
						state_new_fc_[lev][idim].nComp(), nghost_fc_);
			amrex::MultiFab::Copy(scratch_fc[lev], state_new_fc_[lev][idim], 0, 0, state_new_fc_[lev][idim].nComp(), 0);

			if (lev == 0) {
				fillBoundaryConditions(scratch_fc[lev], scratch_fc[lev], lev, tNew_[lev], quokka::centering::fc, dir, InterpHookNone,
						       InterpHookNone, FillPatchType::fillpatch_function);
			} else {
				amrex::Vector<amrex::MultiFab *> coarseData{&scratch_fc[lev - 1]};
				amrex::Vector<amrex::Real> coarseTime{tNew_[lev - 1]};
				amrex::Vector<amrex::MultiFab *> fineData{&scratch_fc[lev]};
				amrex::Vector<amrex::Real> fineTime{tNew_[lev]};
				amrex::Vector<amrex::BCRec> BCs = BCs_fc_;
				quokka::centering cen = quokka::centering::fc;

				FillPatchWithData(lev, tNew_[lev], scratch_fc[lev], coarseData, coarseTime, fineData, fineTime, 0, scratch_fc[lev].nComp(), BCs,
						  cen, dir, FillPatchType::fillpatch_function, InterpHookNone, InterpHookNone);
			}

			AMREX_ASSERT(!scratch_fc[lev].contains_nan(0, scratch_fc[lev].nComp()));
			AMREX_ASSERT(!scratch_fc[lev].contains_nan());
		}
	}
}

template <typename problem_t>
void AMRSimulation<problem_t>::FillPlotFileScratchData(const int finest_lev_to_fill, const int included_ghosts, amrex::Vector<amrex::MultiFab> &scratch_cc,
						       amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &scratch_fc)
{
	AMREX_ASSERT(finest_lev_to_fill <= finest_level);
	scratch_cc.clear();
	scratch_fc.clear();
	scratch_cc.reserve(finest_lev_to_fill + 1);
	scratch_fc.resize(finest_lev_to_fill + 1);

	for (int lev = 0; lev <= finest_lev_to_fill; ++lev) {
		scratch_cc.emplace_back(state_new_cc_[lev].boxArray(), state_new_cc_[lev].DistributionMap(), state_new_cc_[lev].nComp(), included_ghosts);
		amrex::MultiFab::Copy(scratch_cc[lev], state_new_cc_[lev], 0, 0, state_new_cc_[lev].nComp(), 0);

		if (lev == 0) {
			fillBoundaryConditions(scratch_cc[lev], scratch_cc[lev], lev, tNew_[lev], quokka::centering::cc, quokka::direction::na, InterpHookNone,
					       InterpHookNone, FillPatchType::fillpatch_function);
		} else {
			amrex::Vector<amrex::MultiFab *> coarseData{&scratch_cc[lev - 1]};
			amrex::Vector<amrex::Real> coarseTime{tNew_[lev - 1]};
			amrex::Vector<amrex::MultiFab *> fineData{&scratch_cc[lev]};
			amrex::Vector<amrex::Real> fineTime{tNew_[lev]};
			amrex::Vector<amrex::BCRec> BCs = BCs_cc_;
			quokka::centering cen = quokka::centering::cc;

			FillPatchWithData(lev, tNew_[lev], scratch_cc[lev], coarseData, coarseTime, fineData, fineTime, 0, scratch_cc[lev].nComp(), BCs, cen,
					  quokka::direction::na, FillPatchType::fillpatch_function, InterpHookNone, InterpHookNone);
		}

		AMREX_ASSERT(!scratch_cc[lev].contains_nan(0, scratch_cc[lev].nComp()));
		AMREX_ASSERT(!scratch_cc[lev].contains_nan());

		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				scratch_fc[lev][idim].define(state_new_fc_[lev][idim].boxArray(), state_new_fc_[lev][idim].DistributionMap(),
							     state_new_fc_[lev][idim].nComp(), included_ghosts);
				amrex::MultiFab::Copy(scratch_fc[lev][idim], state_new_fc_[lev][idim], 0, 0, state_new_fc_[lev][idim].nComp(), 0);

				auto const dir = static_cast<quokka::direction>(idim);
				if (lev == 0) {
					fillBoundaryConditions(scratch_fc[lev][idim], scratch_fc[lev][idim], lev, tNew_[lev], quokka::centering::fc, dir,
							       InterpHookNone, InterpHookNone, FillPatchType::fillpatch_function);
				} else {
					amrex::Vector<amrex::MultiFab *> coarseData{&scratch_fc[lev - 1][idim]};
					amrex::Vector<amrex::Real> coarseTime{tNew_[lev - 1]};
					amrex::Vector<amrex::MultiFab *> fineData{&scratch_fc[lev][idim]};
					amrex::Vector<amrex::Real> fineTime{tNew_[lev]};
					amrex::Vector<amrex::BCRec> BCs = BCs_fc_;
					quokka::centering cen = quokka::centering::fc;

					FillPatchWithData(lev, tNew_[lev], scratch_fc[lev][idim], coarseData, coarseTime, fineData, fineTime, 0,
							  scratch_fc[lev][idim].nComp(), BCs, cen, dir, FillPatchType::fillpatch_function, InterpHookNone,
							  InterpHookNone);
				}

				AMREX_ASSERT(!scratch_fc[lev][idim].contains_nan(0, scratch_fc[lev][idim].nComp()));
				AMREX_ASSERT(!scratch_fc[lev][idim].contains_nan());
			}
		}
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::PlotFileMFAtLevel_cc(const int lev, const int included_ghosts) -> amrex::MultiFab
{
	if (included_ghosts > 0) {
		amrex::Vector<amrex::MultiFab> scratch_cc;
		amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> scratch_fc;
		FillPlotFileScratchData(lev, included_ghosts, scratch_cc, scratch_fc);
		return PlotFileMFAtLevel_cc(lev, included_ghosts, scratch_cc[lev], scratch_fc[lev]);
	}

	return PlotFileMFAtLevel_cc(lev, included_ghosts, state_new_cc_[lev], state_new_fc_[lev]);
}

template <typename problem_t>
auto AMRSimulation<problem_t>::PlotFileMFAtLevel_cc(const int lev, const int included_ghosts, const amrex::MultiFab &src_cc,
						    const amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> &src_fc) -> amrex::MultiFab
{
	const int ncomp_plotMF = plotfileVarsToInclude_cc_.size();
	amrex::MultiFab plotMF(grids[lev], dmap[lev], ncomp_plotMF, included_ghosts);

	// Process each variable in the configurable list
	int comp = 0;
	for (const std::string &varname : plotfileVarsToInclude_cc_) {
		// Check if it's a cell-centered variable
		auto cc_it = std::ranges::find(componentNames_cc_, varname);
		if (cc_it != componentNames_cc_.end()) {
			int cc_comp = std::distance(componentNames_cc_.begin(), cc_it);
			amrex::MultiFab::Copy(plotMF, src_cc, cc_comp, comp, 1, included_ghosts);
			comp++;
			continue;
		}

		// Check if it's a face-centered variable
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			auto fc_it = std::ranges::find(componentNames_fc_flat_, varname);
			if (fc_it != componentNames_fc_flat_.end()) {
				const int fc_comp_flat = std::distance(componentNames_fc_flat_.begin(), fc_it);
				// componentNames_fc_flat_ is organized as: all dims for var0, then all dims for var1, etc.
				// So for nvarPerDim_fc variables and AMREX_SPACEDIM dimensions:
				// [x-var0, y-var0, z-var0, x-var1, y-var1, z-var1, ...]
				const int var_idx = fc_comp_flat / AMREX_SPACEDIM; // which variable type
				const int idim = fc_comp_flat % AMREX_SPACEDIM;	   // which dimension
				const int fc_comp = var_idx;			   // component index within that dimension's MultiFab
				AverageFCToCC(plotMF, src_fc[idim], idim, comp, fc_comp, 1);
				comp++;
				continue;
			}
		}

		// Check if it's a derived variable
		auto deriv_it = std::ranges::find(derivedNames_, varname);
		if (deriv_it != derivedNames_.end()) {
			static constexpr char const *kDensityFloorDbgName = "density_floor_dbg";
			if (varname == kDensityFloorDbgName) {
				ComputeDensityFloor(lev, plotMF, comp);
				comp++;
				continue;
			}
			if (computeRuntimeDerivedVar(lev, varname, plotMF, comp)) {
				comp++;
				continue;
			}
			if (ComputeBuiltinDerivedVar(lev, varname, plotMF, comp, src_cc, src_fc)) {
				comp++;
				continue;
			}
			ComputeDerivedVar(lev, varname, plotMF, comp, src_cc, src_fc);
			comp++;
			continue;
		}

		// Variable not found in any category
		amrex::Abort("PlotFileMFAtLevel_cc: Variable '" + varname + "' not found in any component list");
	}

	return plotMF;
}

template <typename problem_t>
auto AMRSimulation<problem_t>::ComputeBuiltinDerivedVar(int /*lev*/, std::string const & /*dname*/, amrex::MultiFab & /*mf*/, int /*ncomp*/,
							amrex::MultiFab const & /*state_cc*/,
							amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const & /*state_fc*/) const -> bool
{
	return false;
}

template <typename problem_t> void AMRSimulation<problem_t>::ComputeDensityFloor(int lev, amrex::MultiFab &mf, int ncomp) const
{
	auto const ncomp_out = ncomp;
	auto const prob_lo = geom[lev].ProbLoArray();
	auto const dx = geom[lev].CellSizeArray();
	auto const density_floor = densityFloor_;
	auto const ngrow = mf.nGrow();

	if (useDensityFloorParser_) {
		auto const density_floor_parser = densityFloorParserExe_.value();
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			amrex::Box const &box = iter.growntilebox(ngrow);
			auto const &arr = mf.array(iter);
			amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				amrex::Real const x = prob_lo[0] + (static_cast<amrex::Real>(i) + static_cast<amrex::Real>(0.5)) * dx[0];
#if (AMREX_SPACEDIM >= 2)
				amrex::Real const y = prob_lo[1] + (static_cast<amrex::Real>(j) + static_cast<amrex::Real>(0.5)) * dx[1];
#else
				amrex::Real const y = 0.0;
#endif
#if (AMREX_SPACEDIM == 3)
				amrex::Real const z = prob_lo[2] + (static_cast<amrex::Real>(k) + static_cast<amrex::Real>(0.5)) * dx[2];
#else
				amrex::Real const z = 0.0;
#endif
				arr(i, j, k, ncomp_out) = density_floor_parser(x, y, z, density_floor);
			});
		}
	} else {
		for (amrex::MFIter iter(mf); iter.isValid(); ++iter) {
			amrex::Box const &box = iter.growntilebox(ngrow);
			auto const &arr = mf.array(iter);
			amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept { arr(i, j, k, ncomp_out) = density_floor; });
		}
	}
	amrex::Gpu::streamSynchronize();
}

template <typename problem_t> auto AMRSimulation<problem_t>::PlotFileMFAtLevel_fc(const int lev, int idim, const int nghost_fc_) -> amrex::MultiFab
{
	if constexpr (Physics_Indices<problem_t>::nvarPerDim_fc > 0) {
		if (nghost_fc_ > 0) {
			amrex::Vector<amrex::MultiFab> scratch_fc;
			FillPlotFileScratchFaceData(lev, nghost_fc_, idim, scratch_fc);
			return PlotFileMFAtLevel_fc(lev, idim, nghost_fc_, scratch_fc[lev]);
		}
	}

	return PlotFileMFAtLevel_fc(lev, idim, nghost_fc_, state_new_fc_[lev][idim]);
}

template <typename problem_t>
auto AMRSimulation<problem_t>::PlotFileMFAtLevel_fc(const int lev, int idim, const int nghost_fc_, const amrex::MultiFab &src_fc) -> amrex::MultiFab
{
	int comp = 0;
	int nvar_dim_tot_fc = 0;
	if constexpr (Physics_Indices<problem_t>::nvarPerDim_fc > 0) {
		nvar_dim_tot_fc = Physics_Indices<problem_t>::nvarPerDim_fc;
	}
	const int ncomp_plotMF_fc = nvar_dim_tot_fc;

	amrex::MultiFab plotMF_fc(amrex::convert(grids[lev], amrex::IntVect::TheDimensionVector(idim)), dmap[lev], ncomp_plotMF_fc, nghost_fc_);

	// copy data from scratch (with filled ghost cells) to plot MF
	for (int i = 0; i < ncomp_plotMF_fc; i++) {
		amrex::MultiFab::Copy(plotMF_fc, src_fc, i, comp, 1, nghost_fc_);
		comp++;
	}
	return plotMF_fc;
}

template <typename problem_t>
void AMRSimulation<problem_t>::AverageDownDerived(const amrex::Vector<amrex::MultiFab *> &mfs, const amrex::Vector<std::string> &varnames) const
{
	if (mfs.size() <= 1 || derivedNames_.empty()) {
		return;
	}

	amrex::Vector<int> derived_comps;
	derived_comps.reserve(varnames.size());
	for (int n = 0; n < varnames.size(); ++n) {
		if (std::ranges::find(derivedNames_, varnames[n]) != derivedNames_.end()) {
			derived_comps.push_back(n);
		}
	}
	if (derived_comps.empty()) {
		return;
	}

	for (int lev = static_cast<int>(mfs.size()) - 2; lev >= 0; --lev) {
		for (int comp : derived_comps) {
			amrex::average_down(*mfs[lev + 1], *mfs[lev], geom[lev + 1], geom[lev], comp, 1, refRatio(lev));
		}
	}
}

// put together an array of multifabs for writing
template <typename problem_t> auto AMRSimulation<problem_t>::PlotFileMF_cc(const int included_ghosts) -> amrex::Vector<amrex::MultiFab>
{
	amrex::Vector<amrex::MultiFab> r;
	if (included_ghosts > 0) {
		amrex::Vector<amrex::MultiFab> scratch_cc;
		amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> scratch_fc;
		FillPlotFileScratchData(finest_level, included_ghosts, scratch_cc, scratch_fc);
		for (int i = 0; i <= finest_level; ++i) {
			r.push_back(PlotFileMFAtLevel_cc(i, included_ghosts, scratch_cc[i], scratch_fc[i]));
		}
	} else {
		for (int i = 0; i <= finest_level; ++i) {
			r.push_back(PlotFileMFAtLevel_cc(i, included_ghosts, state_new_cc_[i], state_new_fc_[i]));
		}
	}
	amrex::Vector<amrex::MultiFab *> r_ptrs;
	r_ptrs.reserve(r.size());
	for (auto &mf : r) {
		r_ptrs.push_back(&mf);
	}
	AverageDownDerived(r_ptrs, plotfileVarsToInclude_cc_);
	if (included_ghosts > 0) {
		for (int lev = 0; lev <= finest_level; ++lev) {
			r[lev].FillBoundary(geom[lev].periodicity());
		}
	}
	return r;
}

template <typename problem_t> auto AMRSimulation<problem_t>::PlotFileMF_fc(const int nghost_fc_) -> std::array<amrex::Vector<amrex::MultiFab>, AMREX_SPACEDIM>
{
	std::array<amrex::Vector<amrex::MultiFab>, AMREX_SPACEDIM> r_fc;
	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		if constexpr (Physics_Indices<problem_t>::nvarPerDim_fc > 0) {
			if (nghost_fc_ > 0) {
				amrex::Vector<amrex::MultiFab> scratch_fc;
				FillPlotFileScratchFaceData(finest_level, nghost_fc_, idim, scratch_fc);
				for (int i = 0; i <= finest_level; ++i) {
					r_fc[idim].push_back(PlotFileMFAtLevel_fc(i, idim, nghost_fc_, scratch_fc[i]));
				}
				continue;
			}
		}

		for (int i = 0; i <= finest_level; ++i) {
			r_fc[idim].push_back(PlotFileMFAtLevel_fc(i, idim, nghost_fc_, state_new_fc_[i][idim]));
		}
	}

	return r_fc;
}

template <typename problem_t> void AMRSimulation<problem_t>::createRuntimeDerivedFields()
{
	std::string const code_prefix = "quokka";
	std::string const code_prefix_with_dot = code_prefix + ".";
	std::string const type_suffix = ".type";
	// If parameters are re-read, rebuild the registered runtime-derived providers
	// from scratch and re-validate that derived_vars lists emitted field names only.
	if (!m_runtimeDerivedVarNames.empty()) {
		m_runtimeDerivedVarNames.clear();
	}
	m_runtimeDerivedFields.clear();

	amrex::Vector<std::string> const requestedDerivedNames = derivedNames_;

	std::unordered_set<std::string> existingVarNames;
	existingVarNames.insert(componentNames_cc_.begin(), componentNames_cc_.end());
	existingVarNames.insert(componentNames_fc_flat_.begin(), componentNames_fc_flat_.end());

	std::unordered_set<std::string> emittedRuntimeVarNames;
	std::unordered_set<std::string> runtimeNameSet;
	for (auto const &entry : amrex::ParmParse::getEntries(code_prefix)) {
		if (!entry.starts_with(code_prefix_with_dot) || !entry.ends_with(type_suffix)) {
			continue;
		}

		std::string const field_group = entry.substr(code_prefix_with_dot.size(), entry.size() - code_prefix_with_dot.size() - type_suffix.size());
		std::string const field_prefix = code_prefix_with_dot + field_group;
		amrex::ParmParse const ppf(field_prefix);
		std::string field_type;
		ppf.get("type", field_type);
		if (!quokka::DerivedFieldBase::contains(field_type)) {
			continue;
		}
		if (std::ranges::find(requestedDerivedNames, field_group) != requestedDerivedNames.end()) {
			amrex::Abort("Runtime derived field provider group '" + field_group +
				     "' must not appear in derived_vars. List emitted output field names instead.");
		}

		auto provider = quokka::DerivedFieldBase::create(field_type);
		provider->init(field_prefix, field_group);
		amrex::Vector<std::string> providerVars;
		provider->addVars(providerVars);
		bool hasRequestedOutput = false;
		for (auto const &var : providerVars) {
			if (var.empty()) {
				amrex::Abort("Runtime derived field provider generated an empty output name.");
			}
			emittedRuntimeVarNames.insert(var);
			if (std::ranges::find(requestedDerivedNames, var) != requestedDerivedNames.end()) {
				hasRequestedOutput = true;
			}
		}
		if (!hasRequestedOutput) {
			continue;
		}

		for (auto const &var : providerVars) {
			if (std::ranges::find(requestedDerivedNames, var) == requestedDerivedNames.end()) {
				continue;
			}
			if (existingVarNames.contains(var)) {
				amrex::Abort("Runtime derived field name collides with an existing variable: " + var);
			}
			if (!runtimeNameSet.insert(var).second) {
				amrex::Abort("Duplicate runtime derived field output name: " + var);
			}
			m_runtimeDerivedVarNames.push_back(var);
		}
		m_runtimeDerivedFields.push_back(std::move(provider));
	}

	computeContext_.depositParticleMassDensity = [this](const std::string &particleType, const std::string &depositField, amrex::MultiFab &outMF,
							    int outLev, int outComp, amrex::Real massMin, amrex::Real massMax, bool hasAgeFilter,
							    amrex::Real tAgeMax) {
#if AMREX_SPACEDIM == 3
		bool const deposit_birth_mass = (depositField == "birth_mass");
		if (!deposit_birth_mass && depositField != "mass") {
			amrex::Abort("Unsupported deposit field requested by runtime derived field provider: " + depositField);
		}
		particleRegister_.depositParticleMassDensity(particleType, deposit_birth_mass, outMF, outLev, outComp, massMin, massMax, hasAgeFilter, tNew_[0],
							     tAgeMax);
#else
		amrex::ignore_unused(depositField, outMF, outLev, outComp, massMin, massMax, hasAgeFilter, tAgeMax);
		amrex::Abort("Particle deposition runtime derived fields are supported only in 3D.");
#endif
	};

	for (auto const &name : requestedDerivedNames) {

		if (existingVarNames.contains(name) || emittedRuntimeVarNames.contains(name)) {
			continue;
		}
		if (name.find('.') == std::string::npos) {
			continue;
		}
		amrex::Abort("Requested runtime derived field output '" + name +
			     "' is not emitted by any configured provider. List only provider output names that are actually emitted.");
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::updateRuntimeDerivedFields()
{
	if (m_runtimeDerivedFields.empty()) {
		return;
	}

	auto const geoms = Geom(0, finestLevel());
	for (auto const &provider : m_runtimeDerivedFields) {
		provider->prepare(finestLevel() + 1, geoms, boxArray(0, finestLevel()), dmap, GetPlotfileVarNames());
	}
}

template <typename problem_t>
auto AMRSimulation<problem_t>::computeRuntimeDerivedVar(int lev, std::string const &dname, amrex::MultiFab &mf, int ncomp) const -> bool
{
	for (auto const &provider : m_runtimeDerivedFields) {
		if (provider->computeField(lev, dname, mf, ncomp, computeContext_)) {
			return true;
		}
	}

	return false;
}

template <typename problem_t> void AMRSimulation<problem_t>::createDiagnostics()
{
	std::string const code_prefix = "quokka";
	amrex::ParmParse const pp(code_prefix);
	amrex::Vector<std::string> diags;

	int n_diags = pp.countval("diagnostics");
	const int io_rank = amrex::ParallelDescriptor::IOProcessorNumber();
	amrex::ParallelDescriptor::Bcast(&n_diags, 1, io_rank);
	if (n_diags > 0) {
		m_diagnostics.resize(n_diags);
		diags.resize(n_diags);
		if (amrex::ParallelDescriptor::IOProcessor()) {
			for (int n = 0; n < n_diags; ++n) {
				pp.get("diagnostics", diags[n], n);
			}
		}
		for (int n = 0; n < n_diags; ++n) {
			int len = static_cast<int>(diags[n].size());
			amrex::ParallelDescriptor::Bcast(&len, 1, io_rank);
			std::vector<char> buffer;
			if (amrex::ParallelDescriptor::IOProcessor()) {
				buffer.assign(diags[n].begin(), diags[n].end());
			} else {
				buffer.resize(len);
			}
			if (len > 0) {
				amrex::ParallelDescriptor::Bcast(buffer.data(), len, io_rank);
			}
			if (!amrex::ParallelDescriptor::IOProcessor()) {
				diags[n].assign(buffer.begin(), buffer.end());
			}
		}
	}

	for (int n = 0; n < n_diags; ++n) {
		std::string const diag_prefix = code_prefix + "." + diags[n];
		amrex::ParmParse const ppd(diag_prefix);
		std::string diag_type;
		ppd.get("type", diag_type);
		m_diagnostics[n] = DiagBase::create(diag_type);
		m_diagnostics[n]->init(diag_prefix, diags[n]);
		m_diagnostics[n]->addVars(m_diagVars);
	}

	// Remove duplicates from m_diagVars and check that all the variables exist
	std::ranges::sort(m_diagVars);
	auto last = std::ranges::unique(m_diagVars);
	m_diagVars.erase(last.begin(), last.end());

	auto isVarName = [this](std::string const &v) {
		auto const varnames = GetPlotfileVarNames();
		return std::any_of(varnames.cbegin(), varnames.cend(), [v](std::string const &var) { return v == var; });
	};

	for (auto &v : m_diagVars) {
		if (!isVarName(v)) {
			amrex::Abort("[Diagnostics] Field " + v + " is not available!");
		}
	}

	// Check if any diagnostic is a PlotFile type and disable regular plotfile output
	for (const auto &diag : m_diagnostics) {
		if (dynamic_cast<DiagPlotfile *>(diag.get()) != nullptr) {
			if (plotfileInterval_ > 0) {
				amrex::Print() << "DiagPlotfile detected: disabling regular plotfile output (plotfileInterval_ set to -1)\n";
				plotfileInterval_ = -1;
			}
			break;
		}
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::updateDiagnostics()
{
	updateRuntimeDerivedFields();

	// Might need to update some internal data as the grid changes
	for (const auto &m_diagnostic : m_diagnostics) {
		if (m_diagnostic->needUpdate()) {
			m_diagnostic->prepare(finestLevel() + 1, Geom(0, finestLevel()), boxArray(0, finestLevel()), dmap, m_diagVars);
		}
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::doDiagnostics()
{
	// Assemble a vector of MF containing the requested data
	const BL_PROFILE("AMRSimulation::doDiagnostics()");
	updateDiagnostics();

	amrex::Vector<int> diag_willdo(m_diagnostics.size(), 0);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		for (int n = 0; n < static_cast<int>(m_diagnostics.size()); ++n) {
			diag_willdo[n] = m_diagnostics[n]->doDiag(tNew_[0], istep[0]) ? 1 : 0;
		}
	}
	if (!diag_willdo.empty()) {
		amrex::ParallelDescriptor::Bcast(diag_willdo.data(), diag_willdo.size(), amrex::ParallelDescriptor::IOProcessorNumber());
	}

	bool const computeVars = std::any_of(diag_willdo.cbegin(), diag_willdo.cend(), [](int v) { return v != 0; });

	amrex::Vector<std::unique_ptr<amrex::MultiFab>> diagMFVec(finestLevel() + 1);
	amrex::Vector<const amrex::MultiFab *> diagMFVec_ptr;
	if (computeVars) {
		for (int lev{0}; lev <= finestLevel(); ++lev) {
			diagMFVec[lev] = std::make_unique<amrex::MultiFab>(grids[lev], dmap[lev], m_diagVars.size(), 1);
			amrex::MultiFab const mf = PlotFileMFAtLevel_cc(lev, std::min(nghost_cc_, nghost_fc_));
			auto const varnames = GetPlotfileVarNames();

			for (int v{0}; v < m_diagVars.size(); ++v) {
				// get component index for the 'mf' multifab
				int mf_idx = -1;
				for (int i = 0; i < varnames.size(); ++i) {
					if (m_diagVars[v] == varnames[i]) {
						mf_idx = i;
					}
				}
				AMREX_ALWAYS_ASSERT(mf_idx != -1);
				amrex::MultiFab::Copy(*diagMFVec[lev], mf, mf_idx, v, 1, 1);
			}
		}
		amrex::Vector<amrex::MultiFab *> diagMFVec_raw;
		diagMFVec_raw.reserve(diagMFVec.size());
		for (auto &mf : diagMFVec) {
			diagMFVec_raw.push_back(mf.get());
		}
		AverageDownDerived(diagMFVec_raw, m_diagVars);
		for (int lev = 0; lev <= finestLevel(); ++lev) {
			if (diagMFVec[lev]->nGrow() > 0) {
				diagMFVec[lev]->FillBoundary(geom[lev].periodicity());
			}
		}
		diagMFVec_ptr = GetVecOfConstPtrs(diagMFVec);
	}

	// Prepare common diagnostic data
	auto const geoms = Geom(0, finestLevel());
	auto const ref_ratio = refRatio();

	for (int n = 0; n < static_cast<int>(m_diagnostics.size()); ++n) {
		if (diag_willdo[n] != 0) {
			auto *diag = m_diagnostics[n].get();
			// Set common diagnostic data (including simulation pointer)
			diag->setDiagData(this, &diagMFVec_ptr, &m_diagVars, &geoms, &ref_ratio, &simulationMetadata_);

			// Call the appropriate template processDiag for each diagnostic type
			// All diagnostics now have a unified API: processDiag<problem_t>(nstep, time)
			auto *plotfileDiag = dynamic_cast<DiagPlotfile *>(diag);
			if (plotfileDiag != nullptr) {
				plotfileDiag->processDiag<problem_t>(istep[0], tNew_[0]);
				continue;
			}

#if AMREX_SPACEDIM == 3
			auto *projectionDiag = dynamic_cast<DiagProjectionPlot *>(diag);
			if (projectionDiag != nullptr) {
				projectionDiag->processDiag<problem_t>(istep[0], tNew_[0]);
				continue;
			}
#endif

			auto *framePlaneDiag = dynamic_cast<DiagFramePlane *>(diag);
			if (framePlaneDiag != nullptr) {
				framePlaneDiag->processDiag<problem_t>(istep[0], tNew_[0]);
				continue;
			}

			auto *pdfDiag = dynamic_cast<DiagPDF *>(diag);
			if (pdfDiag != nullptr) {
				pdfDiag->processDiag<problem_t>(istep[0], tNew_[0]);
				continue;
			}

			auto *particleTxtDiag = dynamic_cast<DiagParticleTxt *>(diag);
			if (particleTxtDiag != nullptr) {
				particleTxtDiag->processDiag<problem_t>(istep[0], tNew_[0]);
				continue;
			}

			// Unknown diagnostic type
			amrex::Abort("Unknown diagnostic type - all diagnostic types must implement template processDiag");
		}
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::GetPlotfileVarNames() const -> amrex::Vector<std::string> { return plotfileVarsToInclude_cc_; }

template <typename problem_t> auto AMRSimulation<problem_t>::GetPlotfileVarNames_fc() const -> std::array<amrex::Vector<std::string>, AMREX_SPACEDIM>
{
	std::array<amrex::Vector<std::string>, AMREX_SPACEDIM> varnames_fc; // nvarTotal or perDim?
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			for (int icomp = 0; icomp < Physics_Indices<problem_t>::nvarPerDim_fc; ++icomp) {
				varnames_fc[idim].push_back(componentNames_fc_[idim][icomp]);
			}
		}
	}
	return varnames_fc;
}

// write plotfile to disk
template <typename problem_t> void AMRSimulation<problem_t>::WritePlotFile()
{
	BL_PROFILE("AMRSimulation::WritePlotFile()"); // NOLINT(misc-const-correctness)

	updateRuntimeDerivedFields();

	if (amrex::AsyncOut::UseAsyncOut()) {
		// ensure that we flush any plotfiles that are currently being written
		amrex::AsyncOut::Finish();
	}

	// now construct output and submit to async write queue
	int const included_ghosts = std::min(nghost_cc_, nghost_fc_);
	amrex::Vector<amrex::MultiFab> mf_cc = PlotFileMF_cc(included_ghosts);
	amrex::Vector<const amrex::MultiFab *> mf_cc_ptr = amrex::GetVecOfConstPtrs(mf_cc); // NOLINT(misc-const-correctness)

	const std::string &plotfilename = PlotFileName(istep[0]);
	auto varnames = GetPlotfileVarNames();
	amrex::Print() << "Writing plotfile " << plotfilename << "\n";

#if AMREX_SPACEDIM == 3
	// Update SFH data in metadata before writing
	particleRegister_.writeSFHToMetadata(simulationMetadata_, sn_count_cumulative_);
#endif // AMREX_SPACEDIM == 3

	// sets the maximum number of binary files per MultiFab
	quokka::ScopedVisMFNOutFiles scoped_nfiles(plot_nfiles);

	amrex::WriteMultiLevelPlotfile(plotfilename, finest_level + 1, mf_cc_ptr, varnames, Geom(), tNew_[0], istep, refRatio());
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		// Create fc_vars directory if it doesn't exist
		const std::string fc_vars_dir = plotfilename + "/fc_vars";
		if (amrex::ParallelDescriptor::IOProcessor()) {
			amrex::UtilCreateDirectory(fc_vars_dir, 0755);
		}
		amrex::ParallelDescriptor::Barrier();

		std::array<amrex::Vector<amrex::MultiFab>, AMREX_SPACEDIM> mf_fc = PlotFileMF_fc(nghost_fc_);
		std::vector<std::string> dimNames = {"x", "y", "z"};
		auto varnames_fc = GetPlotfileVarNames_fc();
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			const amrex::Vector<const amrex::MultiFab *> mf_fc_ptr = amrex::GetVecOfConstPtrs(mf_fc[idim]);
			auto plotfilename_base = plotfilename + "/fc_vars/" + dimNames[idim];
			const std::string &plotfilename_fc = CustomPlotFileName(plotfilename_base.c_str(), istep[0]);
			auto varnames_fc_dim = varnames_fc[idim];
			amrex::WriteMultiLevelPlotfile(plotfilename_fc, finest_level + 1, mf_fc_ptr, varnames_fc_dim, Geom(), tNew_[0], istep, refRatio());
			WriteMetadataFile(plotfilename_fc + "/metadata.yaml");
		}
	}
	WriteMetadataFile(plotfilename + "/metadata.yaml");

	// write particles
	if (do_tracers != 0) {
		TracerPC->WritePlotFile(plotfilename, "tracer_particles");
	}

#if AMREX_SPACEDIM == 3
	// write all particles in particleRegister_ to plotfile
	particleRegister_.redistribute(0, 0);
	particleRegister_.writePlotFile(plotfilename);
#endif // AMREX_SPACEDIM == 3
}

template <typename problem_t> void AMRSimulation<problem_t>::WriteMetadataFile(std::string const &MetadataFileName) const
{
	// write metadata file
	// (this is written for both checkpoints and plotfiles)

	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::IO_Buffer_Size);
		std::ofstream MetadataFile;
		MetadataFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
		MetadataFile.open(MetadataFileName.c_str(), std::ofstream::out | std::ofstream::trunc | std::ofstream::binary);
		if (!MetadataFile.good()) {
			amrex::FileOpenFailed(MetadataFileName);
		}

		// write YAML to MetadataFile
		MetadataFile << simulationMetadata_ << '\n';
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::ReadMetadataFile(std::string const &chkfilename)
{
	fenv_t orig_feenv;
	feholdexcept(&orig_feenv); // disable FPE for YAML reading

	// read metadata file in on all ranks (needed when restarting from checkpoint)
	const std::string MetadataFileName(chkfilename + "/metadata.yaml");

	// read YAML file into simulationMetadata_
	YAML::Node metadata = YAML::LoadFile(MetadataFileName);
	prepareRestartMetadata(metadata);
	amrex::Print() << "Reading " << MetadataFileName << "...\n";

	for (YAML::const_iterator it = metadata.begin(); it != metadata.end(); ++it) {
		const auto key = it->first.as<std::string>();
		const std::optional<amrex::Real> value_real = YAML::as_if<amrex::Real, std::optional<amrex::Real>>(it->second)();
		const std::optional<std::string> value_string = YAML::as_if<std::string, std::optional<std::string>>(it->second)();

		if (value_real) {
			simulationMetadata_[key] = value_real.value();
			amrex::Print() << std::format("\t{} = {}\n", key, value_real.value());
		} else if (value_string) {
			simulationMetadata_[key] = value_string.value();
			amrex::Print() << std::format("\t{} = {}\n", key, value_string.value());
		} else {
			// For complex types (sequences, maps), copy the entire node
			simulationMetadata_[key] = it->second;
			amrex::Print() << std::format("\t{} = (complex type)\n", key);
		}
	}

	fesetenv(&orig_feenv); // restore FPE
}

template <typename problem_t> void AMRSimulation<problem_t>::WriteStatisticsFile()
{
	// append to statistics file
	static bool isHeaderWritten = false;

	// compute statistics
	// IMPORTANT: the user is responsible for performing any necessary MPI reductions inside ComputeStatistics
	std::map<std::string, amrex::Real> statistics = ComputeStatistics();

	// write to file
	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::IO_Buffer_Size);
		std::ofstream StatisticsFile;
		StatisticsFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
		StatisticsFile.open(stats_file.c_str(), std::ofstream::out | std::ofstream::app);
		if (!StatisticsFile.good()) {
			amrex::FileOpenFailed(stats_file);
		}

		// write header
		if (!isHeaderWritten) {
			const std::time_t t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
			const std::tm now = *std::localtime(&t); // NOLINT(concurrency-mt-unsafe)
			StatisticsFile << "## Simulation restarted at: " << std::put_time(&now, "%c %Z") << "\n";
			StatisticsFile << "# cycle time ";
			for (auto const &[key, value] : statistics) {
				StatisticsFile << key << " ";
			}
			StatisticsFile << "\n";
			isHeaderWritten = true;
		}

		// save statistics to file
		StatisticsFile << istep[0] << " "; // cycle
		StatisticsFile << tNew_[0] << " "; // time
		for (auto const &[key, value] : statistics) {
			StatisticsFile << value << " ";
		}
		StatisticsFile << "\n";

		// file closed automatically by destructor
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::SetLastCheckpointSymlink(std::string const &checkpointname) const
{
	// creates a symlink pointing to the most recent checkpoint

	if (amrex::ParallelDescriptor::IOProcessor()) {
		const std::string lastSymlinkName = "last_chk";

		// remove previous symlink, if it exists
		if (std::filesystem::is_symlink(lastSymlinkName)) {
			std::filesystem::remove(lastSymlinkName);
		}
		// create symlink
		std::filesystem::create_directory_symlink(checkpointname, lastSymlinkName);
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::WriteCheckpointFile() const
{
	BL_PROFILE("AMRSimulation::WriteCheckpointFile()"); // NOLINT(misc-const-correctness)

	// chk0000010            write a checkpoint file with this root directory
	// chk0000010/Header     this contains information you need to save (e.g.,
	// finest_level, t_new, etc.) and also
	//                     the BoxArrays at each level
	// chk0000010/Level_0/
	// chk0000010/Level_1/
	// etc.                these subdirectories will hold the MultiFab data at
	// each level of refinement

	// checkpoint file name, e.g., chk0000010
	const std::string &checkpointname = amrex::Concatenate(chk_file, istep[0], 7);

	amrex::Print() << "Writing checkpoint " << checkpointname << "\n";

	const int nlevels = finest_level + 1;

	// ---- prebuild a hierarchy of directories
	// ---- dirName is built first.  if dirName exists, it is renamed.  then build
	// ---- dirName/subDirPrefix_0 .. dirName/subDirPrefix_nlevels-1
	// ---- if callBarrier is true, call ParallelDescriptor::Barrier()
	// ---- after all directories are built
	// ---- ParallelDescriptor::IOProcessor() creates the directories
	amrex::PreBuildDirectorHierarchy(checkpointname, "Level_", nlevels, true);

	// write Header file
	if (amrex::ParallelDescriptor::IOProcessor()) {

		std::string HeaderFileName(checkpointname + "/Header");
		amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::IO_Buffer_Size);
		std::ofstream HeaderFile;
		HeaderFile.rdbuf()->pubsetbuf(io_buffer.dataPtr(), io_buffer.size());
		HeaderFile.open(HeaderFileName.c_str(), std::ofstream::out | std::ofstream::trunc | std::ofstream::binary);
		if (!HeaderFile.good()) {
			amrex::FileOpenFailed(HeaderFileName);
		}

		HeaderFile.precision(17);

		// write out title line
		HeaderFile << "Checkpoint file for QuokkaCode\n";

		// write out finest_level
		HeaderFile << finest_level << "\n";

		// write out array of istep
		for (int const i : istep) {
			HeaderFile << i << " ";
		}
		HeaderFile << "\n";

		// write out array of dt
		for (double const i : dt_) {
			HeaderFile << i << " ";
		}
		HeaderFile << "\n";

		// write out array of t_new
		for (double const i : tNew_) {
			HeaderFile << i << " ";
		}
		HeaderFile << "\n";

		// write the BoxArray at each level
		for (int lev = 0; lev <= finest_level; ++lev) {
			boxArray(lev).writeOn(HeaderFile);
			HeaderFile << '\n';
		}
	}

#if AMREX_SPACEDIM == 3
	// Update SFH data in metadata before writing
	particleRegister_.writeSFHToMetadata(simulationMetadata_, sn_count_cumulative_);
#endif // AMREX_SPACEDIM == 3

	// write Metadata file
	WriteMetadataFile(checkpointname + "/metadata.yaml");

	// set the maximum number of binary files per MultiFab
	quokka::ScopedVisMFNOutFiles scoped_nfiles(checkpoint_nfiles);

	// write the cell-centred MultiFab data to, e.g., chk0000010/Level_0/
	// Copy valid cells into zero-ghost MultiFabs before writing so that
	// checkpoint files never contain stale ghost-cell data.  (See
	// https://github.com/quokka-astro/quokka/issues/1868.)
	for (int lev = 0; lev <= finest_level; ++lev) {
		amrex::MultiFab chkMF(state_new_cc_[lev].boxArray(), state_new_cc_[lev].DistributionMap(), state_new_cc_[lev].nComp(), 0);
		amrex::MultiFab::Copy(chkMF, state_new_cc_[lev], 0, 0, state_new_cc_[lev].nComp(), 0);
		amrex::VisMF::Write(chkMF, amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "Cell"));
		amrex::ParallelDescriptor::Barrier(); // needed to avoid overwhelming Lustre I/O on Frontier
	}

	// write the face-centred MultiFab data to, e.g., chk0000010/Level_0/
	if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			for (int lev = 0; lev <= finest_level; ++lev) {
				amrex::MultiFab chkMF(state_new_fc_[lev][idim].boxArray(), state_new_fc_[lev][idim].DistributionMap(),
						      state_new_fc_[lev][idim].nComp(), 0);
				amrex::MultiFab::Copy(chkMF, state_new_fc_[lev][idim], 0, 0, state_new_fc_[lev][idim].nComp(), 0);
				amrex::VisMF::Write(
				    chkMF, amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", std::string("Face_") + quokka::face_dir_str[idim]));
				amrex::ParallelDescriptor::Barrier(); // needed to avoid overwhelming Lustre I/O on Frontier
			}
		}
	}

	// write particle data
	if (do_tracers != 0) {
		TracerPC->Checkpoint(checkpointname, "tracer_particles", true);
	}

#if AMREX_SPACEDIM == 3
	// write all particles in particleRegister_ to checkpoint file
	particleRegister_.redistribute(0, 0);
	particleRegister_.writeCheckpoint(checkpointname, true);
#endif // AMREX_SPACEDIM == 3

	// create symlink and point it at this checkpoint dir
	SetLastCheckpointSymlink(checkpointname);
}

// utility to skip to next line in Header
inline void GotoNextLine(std::istream &is)
{
	constexpr std::streamsize bl_ignore_max{100000};
	is.ignore(bl_ignore_max, '\n');
}

template <typename problem_t>
auto AMRSimulation<problem_t>::detectRefinementContext(const amrex::BoxArray &restart_ba, const amrex::Geometry &current_geom)
    -> AMRSimulation<problem_t>::RefinementContext
{
	RefinementContext context;

	amrex::Box const reDom = restart_ba.minimalBox();
	amrex::Box const inDom = current_geom.Domain();
	const amrex::IntVect restartGrid{
	    AMREX_D_DECL(reDom.bigEnd(0) - reDom.smallEnd(0) + 1, reDom.bigEnd(1) - reDom.smallEnd(1) + 1, reDom.bigEnd(2) - reDom.smallEnd(2) + 1)};
	const amrex::IntVect inputGrid{
	    AMREX_D_DECL(inDom.bigEnd(0) - inDom.smallEnd(0) + 1, inDom.bigEnd(1) - inDom.smallEnd(1) + 1, inDom.bigEnd(2) - inDom.smallEnd(2) + 1)};

	if (restartGrid != inputGrid) {
		amrex::Print() << "Input grid dimensions on level 0: " << inputGrid << "\n";
		amrex::Print() << "Restart file grid dimensions on level 0: " << restartGrid << "\n";
		// compute rescale factor
		const int rescaleFac = inputGrid[0] / restartGrid[0];
		amrex::Print() << "Rescaling MultiFabs in restart file by a factor of " << rescaleFac << "...\n";
		// make sure the grid size differs by the same integer factor for all dimensions
		if (amrex::ParallelDescriptor::IOProcessor()) {
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(restartGrid[idim] * rescaleFac == inputGrid[idim],
								 "Simulation has been restarted with a grid size that is not an integer "
								 "multiple of the grid written to disk!");
			}
		}
		// set refinement factor and create coarse level 0 geometry
		context.refinement_factor = rescaleFac;
		amrex::IntVect is_per = current_geom.periodicity().intVect();
		const amrex::Array<int, AMREX_SPACEDIM> is_per_arr{AMREX_D_DECL(is_per[0], is_per[1], is_per[2])};
		context.coarse_level0_geom = amrex::Geometry(reDom, current_geom.ProbDomain(), amrex::CoordSys::cartesian, is_per_arr);
	}

	return context;
}

template <typename problem_t> auto AMRSimulation<problem_t>::readCheckpointHeader(const std::string &restart_file) -> amrex::Vector<amrex::BoxArray>
{
	// Header
	std::string const File(restart_file + "/Header");

	const amrex::VisMF::IO_Buffer io_buffer(amrex::VisMF::GetIOBufferSize());

	amrex::Vector<char> fileCharPtr;
	amrex::ParallelDescriptor::ReadAndBcastFile(File, fileCharPtr);
	const std::string fileCharPtrString(fileCharPtr.dataPtr());
	std::istringstream is(fileCharPtrString, std::istringstream::in);

	std::string line;
	std::string word;

	// read in title line
	std::getline(is, line);

	// read in finest_level
	is >> finest_level;
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(finest_level <= max_level,
					 std::format("Checkpoint '{}' contains AMR levels 0-{}, but the restart input configured amr.max_level = {}. "
						     "Restart with amr.max_level >= {} or use a checkpoint with fewer levels.",
						     restart_file, finest_level, max_level, finest_level));
	GotoNextLine(is);

	// read in array of istep
	std::getline(is, line);
	{
		std::istringstream lis(line);
		int i = 0;
		while (lis >> word) {
			istep[i++] = std::stoi(word);
		}
	}

	// read in array of dt
	std::getline(is, line);
	{
		std::istringstream lis(line);
		int i = 0;
		while (lis >> word) {
			dt_[i++] = std::stod(word);
		}
	}

	// read in array of t_new
	std::getline(is, line);
	{
		std::istringstream lis(line);
		int i = 0;
		while (lis >> word) {
			tNew_[i++] = std::stod(word);
		}
	}

	// read in BoxArrays for all levels
	amrex::Vector<amrex::BoxArray> ba(finest_level + 1);
	for (int lev = 0; lev <= finest_level; ++lev) {
		ba[lev].readFrom(is);
		GotoNextLine(is);
	}
	return ba;
}

template <typename problem_t>
void AMRSimulation<problem_t>::interpolateMultiFabFromRestart(amrex::MultiFab &target, const amrex::MultiFab &source, const RefinementContext &context,
							      const amrex::Geometry &coarse_geom, const amrex::Geometry &fine_geom,
							      const amrex::Vector<amrex::BCRec> &bcs)
{
	if (!context.needs_refinement()) {
		// Copy only valid cells from checkpoint.  Ghost cells are treated as
		// non-authoritative and are filled later by fillBoundaryConditions().
		// (See https://github.com/quokka-astro/quokka/issues/1868.)
		target.ParallelCopy(source, 0, 0, source.nComp(), amrex::IntVect(0), amrex::IntVect(0));
	} else {
		// if refining, InterpFromCoarseLevel
		amrex::IntVect restart_ref_ratio{AMREX_D_DECL(context.refinement_factor, context.refinement_factor, context.refinement_factor)};
		using BndryFunc = amrex::GpuBndryFuncFab<setBoundaryFunctor<problem_t>>;
		BndryFunc boundaryFunctor(setBoundaryFunctor<problem_t>{});
		amrex::PhysBCFunct<BndryFunc> fineBdryFunct(fine_geom, bcs, boundaryFunctor);
		amrex::PhysBCFunct<BndryFunc> coarseBdryFunct(coarse_geom, bcs, boundaryFunctor);
		// CRITICALLY IMPORTANT: the refined multifabs are NOT properly nested
		//   with respect to the multifabs in the checkpoints! this means we can
		//   only do piecewise **constant** refinement.
		amrex::MFInterpolater *mapper = &amrex::mf_pc_interp;
		amrex::InterpFromCoarseLevel(target, 0., source, 0, 0, source.nComp(), coarse_geom, fine_geom, coarseBdryFunct, 0, fineBdryFunct, 0,
					     restart_ref_ratio, mapper, bcs, 0);
	}
}

template <typename problem_t>
void AMRSimulation<problem_t>::interpolateFaceMultiFabFromRestart(int lev, const RefinementContext &context, const amrex::Vector<amrex::Geometry> &restart_geom,
								  amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> &restart_fc)
{
	if (!context.needs_refinement()) {
		// Copy only valid cells from checkpoint.  Ghost cells are treated as
		// non-authoritative and are filled later by fillBoundaryConditions().
		// (See https://github.com/quokka-astro/quokka/issues/1868.)
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			amrex::MultiFab tmp_read;
			amrex::VisMF::Read(tmp_read,
					   amrex::MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", std::string("Face_") + quokka::face_dir_str[idim]));
			state_new_fc_[lev][idim].ParallelCopy(tmp_read, 0, 0, Physics_Indices<problem_t>::nvarPerDim_fc, amrex::IntVect(0), amrex::IntVect(0));
			AMREX_ALWAYS_ASSERT(!state_new_fc_[lev][idim].contains_nan(0, state_new_fc_[lev][idim].nComp())); // check valid faces
		}
	} else {
		const amrex::IntVect restart_ref_ratio{AMREX_D_DECL(context.refinement_factor, context.refinement_factor, context.refinement_factor)};
		AMREX_ALWAYS_ASSERT(context.refinement_factor == 2);   // FaceDivFree interp only supports ref ratio of 2
		AMREX_ALWAYS_ASSERT(restart_ref_ratio == refRatio(0)); // ref ratio consistency check
		if (lev > 0) {
			AMREX_ALWAYS_ASSERT(refRatio(lev - 1) == refRatio(0)); // constant ref ratio check
		}

		// Restart refinement strategy: build level 0 with old levels 0/1 (same domain, finer spacing),
		// then fill higher levels from new coarse + old fine via FillPatchTwoLevels when available.
		using BndryFunc = amrex::GpuBndryFuncFab<setBoundaryFunctorFaceVar<problem_t>>;
		const int ncomp = restart_fc[0][0].nComp();
		amrex::Array<amrex::Vector<amrex::BCRec>, AMREX_SPACEDIM> BCs_array;
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			BCs_array[idim].clear();
			for (int n = 0; n < ncomp; ++n) {
				BCs_array[idim].push_back(BCs_fc_[idim * ncomp + n]);
			}
		}
		amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> new_ptrs;
		amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> coarse_bc;
		amrex::Array<amrex::PhysBCFunct<BndryFunc>, AMREX_SPACEDIM> fine_bc;

		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			new_ptrs[idim] = &state_new_fc_[lev][idim];
			const auto dir = static_cast<quokka::direction>(idim);
			BndryFunc boundaryFunctor(setBoundaryFunctorFaceVar<problem_t>{dir});
			if (lev == 0) {
				coarse_bc[idim] = amrex::PhysBCFunct<BndryFunc>(restart_geom[0], BCs_array[idim], boundaryFunctor);
			} else {
				coarse_bc[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev - 1], BCs_array[idim], boundaryFunctor);
			}
			fine_bc[idim] = amrex::PhysBCFunct<BndryFunc>(geom[lev], BCs_array[idim], boundaryFunctor);
		}

		if (lev == 0) {
			if (finest_level >= 1) {
				amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> coarse_ptrs;
				amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> fine_ptrs;
				for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
					coarse_ptrs[idim] = &restart_fc[0][idim];
					fine_ptrs[idim] = &restart_fc[1][idim];
				}

				amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cmf{coarse_ptrs};
				amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fmf{fine_ptrs};
				amrex::Vector<amrex::Real> ct{tNew_[0]};
				amrex::Vector<amrex::Real> ft{tNew_[1]};

				amrex::FillPatchTwoLevels(new_ptrs, amrex::IntVect(nghost_fc_), tNew_[lev], cmf, ct, fmf, ft, 0, 0, ncomp, restart_geom[0],
							  geom[0], coarse_bc, 0, fine_bc, 0, refRatio(0), &amrex::face_divfree_interp, BCs_array, 0);
			} else { // level 0 is the only level
				amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> coarse_ptrs;
				for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
					coarse_ptrs[idim] = &restart_fc[0][idim];
				}
				amrex::InterpFromCoarseLevel(new_ptrs, tNew_[lev], coarse_ptrs, 0, 0, ncomp, restart_geom[0], geom[0], coarse_bc, 0, fine_bc, 0,
							     restart_ref_ratio, &amrex::face_divfree_interp, BCs_array, 0);
			}
		} else {
			amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> coarse_ptrs;
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				coarse_ptrs[idim] = &state_new_fc_[lev - 1][idim];
			}

			if (lev < finest_level) {
				amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> fine_ptrs;
				for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
					fine_ptrs[idim] = &restart_fc[lev + 1][idim];
				}
				amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> cmf{coarse_ptrs};
				amrex::Vector<amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM>> fmf{fine_ptrs};
				amrex::Vector<amrex::Real> ct{tNew_[lev - 1]};
				amrex::Vector<amrex::Real> ft{tNew_[lev + 1]};

				amrex::FillPatchTwoLevels(new_ptrs, amrex::IntVect(nghost_fc_), tNew_[lev], cmf, ct, fmf, ft, 0, 0, ncomp, geom[lev - 1],
							  geom[lev], coarse_bc, 0, fine_bc, 0, refRatio(lev - 1), &amrex::face_divfree_interp, BCs_array, 0);
			} else { // lev is finest level
				amrex::InterpFromCoarseLevel(new_ptrs, tNew_[lev], coarse_ptrs, 0, 0, ncomp, geom[lev - 1], geom[lev], coarse_bc, 0, fine_bc, 0,
							     refRatio(lev - 1), &amrex::face_divfree_interp, BCs_array, 0);
			}
		}
	}
}

template <typename problem_t> void AMRSimulation<problem_t>::loadMultiFabData(const RefinementContext &context)
{
	amrex::Vector<amrex::Geometry> restart_geom;
	if (context.needs_refinement()) {
		restart_geom.resize(finest_level + 1);
		for (int lev = 0; lev <= finest_level; ++lev) {
			if (lev == 0) {
				restart_geom[lev] = context.coarse_level0_geom;
			} else {
				restart_geom[lev] = amrex::coarsen(geom[lev], context.refinement_factor);
			}
		}
	}

	// if refining, we have to read all levels of face data from restart file up front
	amrex::Vector<amrex::Array<amrex::MultiFab, AMREX_SPACEDIM>> restart_fc;
	if (context.needs_refinement()) {
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			restart_fc.resize(finest_level + 1);
			for (int chklev = 0; chklev <= finest_level; ++chklev) {
				for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
					amrex::MultiFab tmp_read;
					amrex::VisMF::Read(tmp_read, amrex::MultiFabFileFullPrefix(chklev, restart_chkfile, "Level_",
												   std::string("Face_") + quokka::face_dir_str[idim]));
					restart_fc[chklev][idim].define(tmp_read.boxArray(), tmp_read.DistributionMap(), tmp_read.nComp(), 0);
					restart_fc[chklev][idim].ParallelCopy(tmp_read, 0, 0, tmp_read.nComp(), amrex::IntVect(0), amrex::IntVect(0));
					AMREX_ALWAYS_ASSERT(!restart_fc[chklev][idim].contains_nan(0, restart_fc[chklev][idim].nComp())); // check valid faces
				}
			}
		}
	}

	for (int lev = 0; lev <= finest_level; ++lev) {
		amrex::Geometry coarse_geom;
		if (lev == 0) {
			coarse_geom = context.coarse_level0_geom;
		} else {
			coarse_geom = geom[lev - 1];
		}

		// cell-centred data
		amrex::MultiFab tmp;
		amrex::VisMF::Read(tmp, amrex::MultiFabFileFullPrefix(lev, restart_chkfile, "Level_", "Cell"));
		interpolateMultiFabFromRestart(state_new_cc_[lev], tmp, context, coarse_geom, geom[lev], BCs_cc_);
		AMREX_ALWAYS_ASSERT(!state_new_cc_[lev].contains_nan(0, state_new_cc_[lev].nComp())); // check valid cells

		// face-centred data
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			interpolateFaceMultiFabFromRestart(lev, context, restart_geom, restart_fc);
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				AMREX_ALWAYS_ASSERT(!state_new_fc_[lev][idim].contains_nan(0, state_new_fc_[lev][idim].nComp())); // check valid faces
			}
		}
	}
}

template <typename problem_t> auto AMRSimulation<problem_t>::loadBalanceOnRestart(const amrex::BoxArray &input_ba, int lev) -> amrex::BoxArray
{
	if (lev == 0) {
		// For level 0, create optimally-sized boxes from the domain
		amrex::IntVect fac(2);
		const amrex::Box dom = geom[lev].Domain();
		const amrex::Box dom2 = amrex::refine(amrex::coarsen(dom, 2), 2);
		for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
			if (dom.length(idim) != dom2.length(idim)) {
				fac[idim] = 1;
			}
		}
		amrex::BoxArray ba_lev(amrex::coarsen(dom, fac));
		ba_lev.maxSize(max_grid_size[lev] / fac);
		ba_lev.refine(fac);
		// Boxes in ba have even number of cells in each direction
		// unless the domain has odd number of cells in that direction.
		ChopGrids(lev, ba_lev, amrex::ParallelDescriptor::NProcs());
		return ba_lev;
	}

	// For higher levels, use the input BoxArray and chop grids for better load balancing
	amrex::BoxArray ba_lev = input_ba;
	ChopGrids(lev, ba_lev, amrex::ParallelDescriptor::NProcs());
	return ba_lev;
}

template <typename problem_t> void AMRSimulation<problem_t>::ReadCheckpointFile()
{
	BL_PROFILE("AMRSimulation::ReadCheckpointFile()"); // NOLINT(misc-const-correctness)
	ReadMetadataFile(restart_chkfile);

	amrex::Print() << "Restart from checkpoint " << restart_chkfile << "\n";

	// 1. Read header information
	auto header_box_arrays = readCheckpointHeader(restart_chkfile);

	// 3. Detect refinement context
	auto refinement_context = detectRefinementContext(header_box_arrays[0], geom[0]);
	restartRefineFactor_ = refinement_context.refinement_factor;

	// 4. Set up grid structure from header
	for (int lev = 0; lev <= finest_level; ++lev) {
		amrex::BoxArray ba(header_box_arrays[lev]);
		if (restartRefineFactor_ > 1) {
			// refine boxes by restartRefineFactor
			ba.refine(restartRefineFactor_);
		}

		// load balancing: create new BoxArray for a possibly different number of MPI ranks
		ba = loadBalanceOnRestart(ba, lev);

		// create a distribution mapping
		amrex::DistributionMapping dm{ba, amrex::ParallelDescriptor::NProcs()};

		// set BoxArray grids and DistributionMapping dmap in AMReX_AmrMesh.H class
		SetBoxArray(lev, ba);
		SetDistributionMap(lev, dm);

		// build MultiFab and FluxRegister data
		const int ncomp_cc = Physics_Indices<problem_t>::nvarTotal_cc;
		const int nghost_cc = nghost_cc_;
		state_old_cc_[lev].define(grids[lev], dmap[lev], ncomp_cc, nghost_cc);
		state_new_cc_[lev].define(grids[lev], dmap[lev], ncomp_cc, nghost_cc);
		max_signal_speed_[lev].define(ba, dm, 1, nghost_cc);

		if (lev > 0 && (do_reflux != 0)) {
			flux_reg_[lev] = std::make_unique<amrex::FluxRegister>(ba, dm, refRatio(lev - 1), lev, ncomp_cc);
			if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
				const int nemf_vars = 1;
				emf_reg_[lev] = std::make_unique<amrex::EdgeFluxRegister>(ba, boxArray(lev - 1), dm, DistributionMap(lev - 1), Geom(lev),
											  Geom(lev - 1), nemf_vars);
			}
		}

		const int ncomp_per_dim_fc = Physics_Indices<problem_t>::nvarPerDim_fc;
		const int nghost_fc = nghost_fc_;
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				state_new_fc_[lev][idim] =
				    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
				state_old_fc_[lev][idim] =
				    amrex::MultiFab(amrex::convert(ba, amrex::IntVect::TheDimensionVector(idim)), dm, ncomp_per_dim_fc, nghost_fc);
			}
		}
	}

	// 5. Load MultiFab data with refinement handling
	loadMultiFabData(refinement_context);

	// 6. Fill ghost cells using the normal boundary/fillpatch machinery.
	// Checkpoint files only contain valid-cell data, so ghost zones must be
	// explicitly populated before the first advance.  (See
	// https://github.com/quokka-astro/quokka/issues/1868.)
	for (int lev = 0; lev <= finest_level; ++lev) {
		fillBoundaryConditions(state_new_cc_[lev], state_new_cc_[lev], lev, tNew_[lev], quokka::centering::cc, quokka::direction::na, InterpHookNone,
				       InterpHookNone, FillPatchType::fillpatch_function);
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				fillBoundaryConditions(state_new_fc_[lev][idim], state_new_fc_[lev][idim], lev, tNew_[lev], quokka::centering::fc,
						       static_cast<quokka::direction>(idim), InterpHookNone, InterpHookNone, FillPatchType::fillpatch_function);
			}
		}
	}
	// Copy to state_old_cc_ (including ghost zones)
	for (int lev = 0; lev <= finest_level; ++lev) {
		state_old_cc_[lev].ParallelCopy(state_new_cc_[lev], 0, 0, state_new_cc_[lev].nComp(), nghost_cc_, nghost_cc_);
		if constexpr (Physics_Indices<problem_t>::nvarTotal_fc > 0) {
			for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
				state_old_fc_[lev][idim].ParallelCopy(state_new_fc_[lev][idim], 0, 0, state_new_fc_[lev][idim].nComp(), nghost_fc_, nghost_fc_);
			}
		}
	}

	// NOTE: postInitialization (including magnetic projection) is only for fresh ICs, not restarts.

	// read particle data
	if (do_tracers != 0) {
		AMREX_ASSERT(TracerPC == nullptr);
		TracerPC = std::make_unique<amrex::AmrTracerParticleContainer>(this);
		restartParticleContainerWithRefinement(TracerPC, restart_chkfile, "tracer_particles", header_box_arrays);
	}

	// 6. Initialize and register physics particle containers from checkpoint file.
	// This also parses particles.* parameters in restart runs.
#if AMREX_SPACEDIM == 3
	InitPhyParticles(&header_box_arrays);

	// Read SFH data from metadata
	last_sfh_time_ = particleRegister_.readSFH(simulationMetadata_, sn_count_cumulative_);
#endif // AMREX_SPACEDIM == 3

	areInitialConditionsDefined_ = true;
}

template <typename problem_t>
template <typename ParticleContainer>
void AMRSimulation<problem_t>::restartParticleContainerWithRefinement(std::unique_ptr<ParticleContainer> &particles, std::string const &restart_chkfile,
								      std::string const &particle_type_name,
								      amrex::Vector<amrex::BoxArray> const &header_box_arrays)
{
	// Check whether there are any particles to read
	std::string const pc_path = restart_chkfile + "/" + particle_type_name;

	// Check if the particle checkpoint directory exists
	if (!amrex::FileSystem::Exists(pc_path)) {
		if (amrex::ParallelDescriptor::IOProcessor()) {
			amrex::Print() << "WARNING: Particle checkpoint directory not found: " << pc_path << "\n";
		}
		return;
	}

	// Check for subdirectories with "Level_" prefix
	int has_level_dirs = 0;
	if (amrex::ParallelDescriptor::IOProcessor()) {
		// Check for Level_N directories from 0 to finestLevel
		const int finest_level = finestLevel();
		for (int lev = 0; lev <= finest_level; ++lev) {
			std::string const level_path = pc_path + "/Level_" + std::to_string(lev);
			if (amrex::FileSystem::Exists(level_path)) {
				has_level_dirs = 1;
				break;
			}
		}
	}

	// Broadcast the result to all processors
	// (NOTE: ParallelDescriptor does not support Bcast for bool types, so we use int instead.)
	amrex::ParallelDescriptor::Bcast(&has_level_dirs, 1, amrex::ParallelDescriptor::IOProcessorNumber());

	// If no Level_ directories found, there are no particles to read
	if (!has_level_dirs) {
		if (amrex::ParallelDescriptor::IOProcessor()) {
			amrex::Print() << "WARNING: No particle data found in checkpoint (no Level_* directories) in " << pc_path << "\n";
		}
		return;
	}

	if (restartRefineFactor_ > 1) {
		// Save current geometry for all levels
		amrex::Vector<amrex::Geometry> current_geom(finest_level + 1);
		amrex::Vector<amrex::BoxArray> current_ba(finest_level + 1);
		amrex::Vector<amrex::DistributionMapping> current_dm(finest_level + 1);

		for (int lev = 0; lev <= finest_level; ++lev) {
			current_geom[lev] = particles->Geom(lev);
			current_ba[lev] = particles->ParticleBoxArray(lev);
			current_dm[lev] = particles->ParticleDistributionMap(lev);
		}

		// Set up original (coarse) geometry and boxArrays for particle reading
		for (int lev = 0; lev <= finest_level; ++lev) {
			// Get coarse BoxArray from header box arrays
			amrex::BoxArray coarse_ba = header_box_arrays[lev];
			amrex::DistributionMapping const coarse_dm{coarse_ba, amrex::ParallelDescriptor::NProcs()};
			amrex::Geometry coarse_geom_lev = amrex::coarsen(current_geom[lev], restartRefineFactor_);
			particles->SetParticleGeometry(lev, coarse_geom_lev);
			particles->SetParticleBoxArray(lev, coarse_ba);
			particles->SetParticleDistributionMap(lev, coarse_dm);
		}

		// Read particles with coarse grid structure
		particles->resizeData(); // Ensure particle container internal structures are properly sized

		// WORKAROUND for AMReX bug: If the particle container has more levels than the
		// checkpoint file, Restart() will crash due to out-of-bounds access in the
		// old_dms vector. We need to temporarily reduce the number of levels.
		const int pc_finest_level = particles->finestLevel();
		if (pc_finest_level > finest_level) {
			amrex::Abort("ERROR: Particle container has more levels than checkpoint. "
				     "This is not currently supported due to an AMReX limitation.");
		}

		particles->Restart(restart_chkfile, particle_type_name);

		// Restore refined geometry for all levels
		for (int lev = 0; lev <= finest_level; ++lev) {
			particles->SetParticleGeometry(lev, current_geom[lev]);
			particles->SetParticleBoxArray(lev, current_ba[lev]);
			particles->SetParticleDistributionMap(lev, current_dm[lev]);
		}
		particles->Define(this->GetParGDB());

		// Redistribute particles to refined grid
		particles->Redistribute();
	} else {
		// Normal restart without refinement
		particles->Restart(restart_chkfile, particle_type_name);
	}
}

#if AMREX_SPACEDIM == 3
template <typename problem_t>
template <quokka::ParticleType particle_type, typename ContainerType>
void AMRSimulation<problem_t>::initializeParticleContainerFromCheckpoint(std::unique_ptr<ContainerType> &container,
									 amrex::Vector<amrex::BoxArray> const &header_box_arrays)
{
	AMREX_ASSERT(container == nullptr);
	container = std::make_unique<ContainerType>(this);

	// Register container
	particleRegister_.template registerParticleType<particle_type>(container.get());

	// Read particles
	restartParticleContainerWithRefinement(container, restart_chkfile, particleRegister_.getParticleTypeName(particle_type), header_box_arrays);

	// Split particles
	if constexpr (quokka::ParticleTypeTraits<particle_type>::allow_restart_refine_splitting) {
		if (restartRefineFactor_ > 1 && splitParticlesOnRestartRefine_) {
			const int split_factor = gcem::pow(restartRefineFactor_, AMREX_SPACEDIM);
			amrex::Print() << std::format("Splitting {} using split_factor = {}\n", particleRegister_.getParticleTypeName(particle_type),
						      split_factor);
			auto descriptor = particleRegister_.getParticleDescriptor(particle_type);
			for (int lev = 0; lev <= finestLevel(); ++lev) {
				descriptor->splitParticles(lev, split_factor);
			}
		}
	}
}
#endif // AMREX_SPACEDIM == 3

template <typename problem_t>
void AMRSimulation<problem_t>::writeFaceVelocitiesToDisk(std::array<amrex::MultiFab, AMREX_SPACEDIM> const &faceVelArrays, int lev, int timestep)
{
	// Create directory for face velocity outputs if it doesn't exist
	std::string dirname = std::format("facevel_lev{}_step{}", lev, timestep);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::UtilCreateDirectory(dirname, 0755);
	}
	amrex::ParallelDescriptor::Barrier();

	// Write each direction's face velocities
	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		std::string dimname;
		if (idim == 0) {
			dimname = "x";
		} else if (idim == 1) {
			dimname = "y";
		} else {
			dimname = "z";
		}

		// Write each FAB in the MultiFab
		for (amrex::MFIter mfi(faceVelArrays[idim]); mfi.isValid(); ++mfi) {
			const amrex::Box &bx = mfi.fabbox(); // This includes ghost cells
			const amrex::FArrayBox &fab = faceVelArrays[idim][mfi];

			// Create filename for this FAB
			const std::string filename = std::format("{}/facevel_{}_box_{}.fab", dirname, dimname, mfi.index());

			// Write FAB to disk in ASCII format
			std::ofstream ofs(filename, std::ios::out);
			if (ofs.is_open()) {
				// Write box information
				ofs << "# Face velocity FAB for direction " << dimname << "\n";
				ofs << "# Box: " << bx << "\n";
				ofs << "# Valid box: " << mfi.validbox() << "\n";
				ofs << "# MultiFab ghost cells: " << faceVelArrays[idim].nGrow() << "\n";
#if AMREX_SPACEDIM == 1
				ofs << "# Format: i value\n";
#elif AMREX_SPACEDIM == 2
				ofs << "# Format: i j value\n";
#elif AMREX_SPACEDIM == 3
				ofs << "# Format: i j k value\n";
#endif

				// Write data
				auto const &arr = fab.const_array();
				amrex::Loop(bx, [&](int i, int j, int k) {
#if AMREX_SPACEDIM == 1
					ofs << i << " " << arr(i, j, k, 0) << "\n";
#elif AMREX_SPACEDIM == 2
					ofs << i << " " << j << " " << arr(i,j,k,0) << "\n";
#elif AMREX_SPACEDIM == 3
					ofs << i << " " << j << " " << k << " " << arr(i,j,k,0) << "\n";
#endif
				});
				ofs.close();
			}
		}
	}
}

template <typename problem_t>
void AMRSimulation<problem_t>::writeReconstructedStatesToDisk(std::array<amrex::MultiFab, AMREX_SPACEDIM> const &leftState,
							      std::array<amrex::MultiFab, AMREX_SPACEDIM> const &rightState, int lev, int timestep)
{
	// Create directory for reconstructed state outputs if it doesn't exist
	std::string dirname = std::format("reconst_lev{}_step{}", lev, timestep);
	if (amrex::ParallelDescriptor::IOProcessor()) {
		amrex::UtilCreateDirectory(dirname, 0755);
	}
	amrex::ParallelDescriptor::Barrier();

	// Write each direction's reconstructed states
	for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
		std::string dimname;
		if (idim == 0) {
			dimname = "x";
		} else if (idim == 1) {
			dimname = "y";
		} else {
			dimname = "z";
		}

		// Write left and right states for each FAB in the MultiFab
		for (amrex::MFIter mfi(leftState[idim]); mfi.isValid(); ++mfi) {
			const amrex::Box &bx = mfi.fabbox(); // This includes ghost cells
			const amrex::FArrayBox &leftFab = leftState[idim][mfi];
			const amrex::FArrayBox &rightFab = rightState[idim][mfi];

			// Create filenames for this FAB's left and right states
			const std::string leftFilename = std::format("{}/reconst_left_{}_box_{}.fab", dirname, dimname, mfi.index());
			const std::string rightFilename = std::format("{}/reconst_right_{}_box_{}.fab", dirname, dimname, mfi.index());

			// Write left state FAB to disk
			std::ofstream leftOfs(leftFilename, std::ios::out);
			if (leftOfs.is_open()) {
				// Write box information
				leftOfs << "# Left reconstructed state FAB for direction " << dimname << "\n";
				leftOfs << "# Box: " << bx << "\n";
				leftOfs << "# Valid box: " << mfi.validbox() << "\n";
				leftOfs << "# MultiFab ghost cells: " << leftState[idim].nGrow() << "\n";
#if AMREX_SPACEDIM == 1
				leftOfs << "# Format: i density xmom ymom zmom energy intenergy\n";
#elif AMREX_SPACEDIM == 2
				leftOfs << "# Format: i j density xmom ymom zmom energy intenergy\n";
#elif AMREX_SPACEDIM == 3
				leftOfs << "# Format: i j k density xmom ymom zmom energy intenergy\n";
#endif

				// Write data (all hydro variables)
				auto const &leftArr = leftFab.const_array();
				amrex::Loop(bx, [&](int i, int j, int k) {
#if AMREX_SPACEDIM == 1
					leftOfs << i;
#elif AMREX_SPACEDIM == 2
					leftOfs << i << " " << j;
#elif AMREX_SPACEDIM == 3
					leftOfs << i << " " << j << " " << k;
#endif
					// Write all hydro variables (density, xmom, ymom, zmom, energy, intenergy)
					for (int ivar = 0; ivar < leftFab.nComp(); ++ivar) {
						leftOfs << " " << leftArr(i, j, k, ivar);
					}
					leftOfs << "\n";
				});
				leftOfs.close();
			}

			// Write right state FAB to disk
			std::ofstream rightOfs(rightFilename, std::ios::out);
			if (rightOfs.is_open()) {
				// Write box information
				rightOfs << "# Right reconstructed state FAB for direction " << dimname << "\n";
				rightOfs << "# Box: " << bx << "\n";
				rightOfs << "# Valid box: " << mfi.validbox() << "\n";
				rightOfs << "# MultiFab ghost cells: " << rightState[idim].nGrow() << "\n";
#if AMREX_SPACEDIM == 1
				rightOfs << "# Format: i density xmom ymom zmom energy intenergy\n";
#elif AMREX_SPACEDIM == 2
				rightOfs << "# Format: i j density xmom ymom zmom energy intenergy\n";
#elif AMREX_SPACEDIM == 3
				rightOfs << "# Format: i j k density xmom ymom zmom energy intenergy\n";
#endif

				// Write data (all hydro variables)
				auto const &rightArr = rightFab.const_array();
				amrex::Loop(bx, [&](int i, int j, int k) {
#if AMREX_SPACEDIM == 1
					rightOfs << i;
#elif AMREX_SPACEDIM == 2
					rightOfs << i << " " << j;
#elif AMREX_SPACEDIM == 3
					rightOfs << i << " " << j << " " << k;
#endif
					// Write all hydro variables (density, xmom, ymom, zmom, energy, intenergy)
					for (int ivar = 0; ivar < rightFab.nComp(); ++ivar) {
						rightOfs << " " << rightArr(i, j, k, ivar);
					}
					rightOfs << "\n";
				});
				rightOfs.close();
			}
		}
	}
}

#endif // SIMULATION_HPP_
