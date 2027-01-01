// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef HYDRO_SYSTEM_HPP_ // NOLINT
#define HYDRO_SYSTEM_HPP_
/// \file hydro_system.hpp
/// \brief Defines a class for solving the Euler equations.
///

// c++ headers
#include <algorithm>
#include <array>
#include <cmath>

// library headers
#include "AMReX.H"
#include "AMReX_Array4.H"
#include "AMReX_BLassert.H"
#include "AMReX_Geometry.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_SPACE.H"
#include "AMReX_iMultiFab.H"

// internal headers
#include "EOS.hpp"
#include "HLLC.hpp"
#include "HLLD.hpp"
#include "HLLD_boris.hpp"
#include "LLF.hpp"
#include "LLF_mhd.hpp"
#include "boris.hpp"
#include "dust/dust_system.hpp"
#include "hyperbolic_system.hpp"
#include "physics_info.hpp"
#include "radiation/radiation_system.hpp"
#include "util/ArrayView.hpp"
#include "util/valarray.hpp"

// this struct is specialized by the user application code
//
template <typename problem_t> struct HydroSystem_Traits {
	// if true, reconstruct e_int instead of pressure
	static constexpr bool reconstruct_eint = true;
};

// Helper for dependent static_assert that always evaluates to false
// This is needed to make static_assert work inside constexpr if blocks
template <typename T> struct dependent_false : std::false_type {};
template <typename T> inline constexpr bool dependent_false_v = dependent_false<T>::value;

enum class RiemannSolver { HLLC, LLF, LLF_MHD, HLLD };

/// Class for the Euler equations of inviscid hydrodynamics
///
template <typename problem_t> class HydroSystem : public HyperbolicSystem<problem_t>
{
      public:
	static constexpr int nmscalars_ = Physics_Traits<problem_t>::numMassScalars;
	static constexpr int nscalars_ = Physics_Traits<problem_t>::numPassiveScalars;
	static constexpr int nvar_ = Physics_NumVars::numHydroVars + nscalars_ +
				     (Physics_Traits<problem_t>::nDustGroups * Physics_Indices<problem_t>::numDustVarsPerGroup) *
					 static_cast<int>(Physics_Traits<problem_t>::is_dust_enabled); // total number of variables
	static constexpr int nHydroScalars_ = Physics_NumVars::numHydroVars + nscalars_;
	static constexpr int numDustVars_ = Physics_Indices<problem_t>::numDustVarsPerGroup; // number of dust variables for each dust group

	enum consVarIndex { // NOLINT
		density_index = Physics_Indices<problem_t>::hydroFirstIndex,
		x1Momentum_index,
		x2Momentum_index,
		x3Momentum_index,
		energy_index,
		internalEnergy_index, // auxiliary internal energy (rho * e)
		scalar0_index	      // first passive scalar (only present if nscalars > 0!)
	};

	enum primVarIndex { // NOLINT
		primDensity_index = 0,
		x1Velocity_index,
		x2Velocity_index,
		x3Velocity_index,
		pressure_index,
		primEint_index,	   // auxiliary internal energy (rho * e)
		primScalar0_index, // first passive scalar (only present if nscalars > 0!)
	};

	enum dustVarIndex { // NOLINT
		dustDensity_index = Physics_Indices<problem_t>::dustFirstIndex,
		x1DustMomentum_index,
		x2DustMomentum_index,
		x3DustMomentum_index,
		dustNumberDensity_index // Used only when GSD is enabled.
	};

	static constexpr int primDustFirstIndex = primScalar0_index + nscalars_;
	enum primDustVarIndex { // NOLINT
		primDustDensity_index = primDustFirstIndex,
		x1DustVelocity_index,
		x2DustVelocity_index,
		x3DustVelocity_index,
		primDustNumberDensity_index // Used only when GSD is enabled.
	};

	static void ConservedToPrimitive(amrex::MultiFab const &cons_cc_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
					 amrex::MultiFab &primVar_mf, int nghost);

	// With rhoA_mf (the frozen extra inertia of the step just taken), the signal speed of the Boris system with that inertia;
	// otherwise the signal speed at the floor inertia of the Boris mode, which sets the next time step.
	static auto maxSignalSpeedLocal(amrex::MultiFab const &cons, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
					quokka::boris::Params const &boris = {}, amrex::MultiFab const *rhoA_mf = nullptr) -> amrex::Real;

	static void ComputeMaxSignalSpeed(amrex::Array4<const amrex::Real> const &cons_cc,
					  std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &cons_fc, array_t &maxSignal,
					  amrex::Box const &indexRange, quokka::boris::Params const &boris = {});

	// per-cell characteristic speed shared by maxSignalSpeedLocal and ComputeMaxSignalSpeed; includes gas, MHD fast
	// magnetosonic, and dust contributions so both callers agree on what limits the timestep
	AMREX_GPU_DEVICE static auto ComputeCellSignalSpeed(amrex::Array4<const amrex::Real> const &cons_cc, int i, int j, int k,
							    std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr,
							    quokka::boris::Params const &boris = {}) -> amrex::Real;

	// flow speed, largest fast (or sound) speed over the grid directions, and B^2 of a cell: {|u|, c_f, B^2}
	AMREX_GPU_DEVICE static auto ComputeCellSpeeds(amrex::Array4<const amrex::Real> const &cons_cc, int i, int j, int k,
						       std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
	    -> amrex::GpuArray<amrex::Real, 3>;

	// extra inertia rho_A of the Boris correction (see hydro/boris.hpp), in the valid cells and nghost ghost cells.
	// s_target is the largest signal speed an adaptive cell may have: beta * CFL * dx / dt.
	static void ComputeBorisInertia(amrex::MultiFab &rhoA_mf, amrex::MultiFab const &cons_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
					quokka::boris::Params const &boris, amrex::Real s_target, amrex::IntVect const &nghost);

	// Boris correction: take the momentum change of an operator-split source as an impulse on (rho + rho_A) u
	// (see quokka::boris::SourceVelocity). consOld_mf is the state before the source, consVar_mf the state after it.
	// The kinetic energy follows the new momentum; the source's changes to the density and to the rest of the energy
	// are kept. Cells with rho_A = 0, or whose density and momentum the source did not change, are left as they are.
	static void ApplyBorisToSource(amrex::MultiFab &consVar_mf, amrex::MultiFab const &consOld_mf, amrex::MultiFab const &rhoA_mf);

	static auto CheckStatesValid(amrex::MultiFab const &cons_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf) -> bool;

	AMREX_GPU_DEVICE static auto ComputePrimVars(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
						     std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr)

	    -> quokka::valarray<amrex::Real, nHydroScalars_>;

	AMREX_GPU_DEVICE static auto ComputeConsVars(quokka::valarray<amrex::Real, nHydroScalars_> const &prim)
	    -> quokka::valarray<amrex::Real, nHydroScalars_>;

	AMREX_GPU_DEVICE static auto ComputePressure(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
						     std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr) -> amrex::Real;

	static void ComputeGasPressure(amrex::MultiFab &cc_mf_out, int out_comp, amrex::MultiFab const &cc_mf_cVars,
				       amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &fc_mf_cVars);

	AMREX_GPU_DEVICE static auto ComputeInternalEnergy(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
							   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr)
	    -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeSoundSpeed(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
						       std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr) -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeIsothermalSoundSpeed(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
								 std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr)
	    -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeMagneticEnergy(int i, int j, int k,
							   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr)
	    -> amrex::Real;

	AMREX_GPU_DEVICE AMREX_FORCE_INLINE static auto
	ComputeCellCenteredMagneticEnergy(int i, int j, int k, std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &fc) -> amrex::Real
	{
		return ::ComputeCellCenteredMagneticEnergy<problem_t>(i, j, k, fc);
	}

	AMREX_GPU_DEVICE static auto ComputePlasmaBeta(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
						       std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc = nullptr) -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeVelocityX1(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeVelocityX2(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> amrex::Real;

	AMREX_GPU_DEVICE static auto ComputeVelocityX3(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> amrex::Real;

	AMREX_GPU_DEVICE static auto isStateValid(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> bool;

	static void ComputeRhsFromFluxes(amrex::MultiFab &rhs_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &fluxArray,
					 amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx, int nvars);

	// if rhoA_mf is given, the update is done in the Boris-conserved variables (rho + rhoA) u and E + rhoA u^2 / 2
	static void PredictStep(amrex::MultiFab const &consVarOld, amrex::MultiFab &consVarNew, amrex::MultiFab const &rhs, double dt, int nvars,
				amrex::iMultiFab &redoFlag_mf, typename DustSystem<problem_t>::GrainMassBounds const &massBounds,
				amrex::MultiFab const *rhoA_mf = nullptr);

	static void AddFluxesRK2(amrex::MultiFab &Unew_mf, amrex::MultiFab const &U0_mf, amrex::MultiFab const &U1_mf, amrex::MultiFab const &rhs_mf, double dt,
				 int nvars, amrex::iMultiFab &redoFlag_mf);

	AMREX_GPU_DEVICE static auto GetGradFixedPotential(amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> posvec) -> amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>;

	template <typename DensityFloorFunc>
	static void EnforceLimits(amrex::Real densityFloor, amrex::Real dustDensityFloor, amrex::Real tempFloor, amrex::Real massScalarFloor,
				  amrex::MultiFab &state_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc_mf, amrex::Geometry const &geom,
				  DensityFloorFunc const &density_floor_func);

	static void AddInternalEnergyPdV(amrex::MultiFab &rhs_mf, amrex::MultiFab const &consVar_mf,
					 std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx,
					 std::array<amrex::MultiFab, AMREX_SPACEDIM> const &faceVelArray, amrex::iMultiFab const &redoFlag_mf);

	AMREX_GPU_HOST_DEVICE static auto isInternalEnergyReliable(amrex::Real internal_energy, amrex::Real total_energy) -> bool
	{
		// trust Eint_cons = Etot - Ekin - Emag when Eint_cons / Etot > eta
		constexpr amrex::Real eta = 1.0e-3;
		return internal_energy > eta * total_energy;
	}

	static void SyncDualEnergy(amrex::MultiFab &consVar_mf, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> &faceVar_mf);

	// convert momentum and total energy to (to_boris == true) or from the Boris-conserved variables
	// (rho + rhoA) u and E + rhoA u^2 / 2
	static void ConvertBorisVariables(amrex::MultiFab &consVar_mf, amrex::MultiFab const &rhoA_mf, bool to_boris);

	template <RiemannSolver RIEMANN, FluxDir DIR>
	static void ComputeFluxes(amrex::MultiFab &x1Flux_mf, amrex::MultiFab &x1FaceVel_mf, amrex::MultiFab const &x1LeftState_mf,
				  amrex::MultiFab const &x1RightState_mf, amrex::MultiFab const &leftState_bfield_mf,
				  amrex::MultiFab const &rightState_bfield_mf, amrex::MultiFab const &primVar_mf, amrex::Real K_visc,
				  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx, amrex::Real shearViscosity, amrex::Real bulkViscosity,
				  amrex::MultiFab *x1FSpds_mf = nullptr, amrex::MultiFab const *x1ConsVar_fc_mf = nullptr, int nghost_vel = 2,
				  amrex::MultiFab const *rhoA_mf = nullptr);

	template <FluxDir DIR>
	AMREX_GPU_DEVICE static auto ComputeViscousFlux(quokka::Array4View<const amrex::Real, DIR> const &q, int i, int j, int k, int velN_index,
							int velV_index, int velW_index, amrex::Real dx_n, amrex::Real dx_v, amrex::Real dx_w,
							amrex::Real shearViscosity, amrex::Real bulkViscosity)
	    -> quokka::valarray<amrex::Real, 4>; // {sigma_nn, sigma_nv, sigma_nw, v.sigma}

	template <FluxDir DIR>
	static void ComputeFirstOrderFluxes(amrex::Array4<const amrex::Real> const &consVar, array_t &x1FluxDiffusive, amrex::Box const &indexRange);

	template <FluxDir DIR> static void ComputeFlatteningCoefficients(amrex::MultiFab const &primVar_mf, amrex::MultiFab &x1Chi_mf, int nghost);

	template <FluxDir DIR>
	static void FlattenShocks(amrex::MultiFab const &q_mf, amrex::MultiFab const &x1Chi_mf, amrex::MultiFab const &x2Chi_mf,
				  amrex::MultiFab const &x3Chi_mf, amrex::MultiFab &x1LeftState_mf, amrex::MultiFab &x1RightState_mf, int nghost, int nvars);

	// largest signal speed normal to a face, for the primitive state q(i, j, k) with the transverse field b(i, j, k), the
	// normal field bx1 and the extra inertia rhoA
	template <FluxDir DIR, typename ArrayType>
	AMREX_GPU_DEVICE static auto ComputeNormalSignalSpeed(ArrayType const &q, ArrayType const &b, int i, int j, int k, double bx1, double rhoA) -> double;

	/// Boris correction with an inertia that depends on the density of the cell (modes adaptive and rempel): replace the
	/// reconstructed state on a side of a face by the state of its cell, where the reconstructed state has a signal speed
	/// above speed_max and the cell has a lower one. The extra inertia rho_A of a cell is chosen for the density of the
	/// cell. Where the reconstruction takes the density of a dense cell down to that of a tenuous neighbour, this rho_A is
	/// too small, and the wave speeds of the face can exceed the CFL limit by a large factor.
	template <FluxDir DIR>
	static void LimitBorisFaceStates(amrex::MultiFab const &q_mf, amrex::MultiFab const &bfield_mf, amrex::MultiFab const &faceB_mf,
					 amrex::MultiFab const &rhoA_mf, amrex::MultiFab &x1LeftState_mf, amrex::MultiFab &x1RightState_mf,
					 amrex::MultiFab &x1LeftState_bfield_mf, amrex::MultiFab &x1RightState_bfield_mf, double speed_max, int nghost,
					 int nvars);

	// C++ does not allow constexpr to be uninitialized, even in a templated
	// class!
	static constexpr double gamma_ = ::quokka::EOS_Traits<problem_t>::gamma;
	static constexpr double cs_iso_ = ::quokka::EOS_Traits<problem_t>::cs_isothermal;
	static constexpr auto is_eos_isothermal() -> bool { return (gamma_ == 1.0); }

	static constexpr bool reconstruct_eint = HydroSystem_Traits<problem_t>::reconstruct_eint;
};

template <typename problem_t>
void HydroSystem<problem_t>::ConservedToPrimitive(amrex::MultiFab const &cons_cc_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
						  amrex::MultiFab &primVar_mf, const int nghost)
{
	// convert conserved to primitive variables
	auto const &cons_fc_x0 = cons_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = cons_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = cons_fc_mf[2].const_arrays();
#endif
	auto const &cons_cc = cons_cc_mf.const_arrays();
	auto const &primVar = primVar_mf.arrays();
	amrex::IntVect ng{AMREX_D_DECL(nghost, nghost, nghost)};

	amrex::ParallelFor(cons_cc_mf, ng, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
		// First-capture the magnetic field arrays by accessing them early
		// This forces NVCC to capture them before the constexpr if block
		std::remove_cv_t<std::remove_reference_t<decltype(cons_fc_x0[bx])>> fc_x0_ref{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			// If not wrapped in this if clause, this will fail in Debug mode due to nan values
			fc_x0_ref = cons_fc_x0[bx];
		}
#if AMREX_SPACEDIM >= 2
		std::remove_cv_t<std::remove_reference_t<decltype(cons_fc_x1[bx])>> fc_x1_ref{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			fc_x1_ref = cons_fc_x1[bx];
		}
#endif
#if AMREX_SPACEDIM == 3
		std::remove_cv_t<std::remove_reference_t<decltype(cons_fc_x2[bx])>> fc_x2_ref{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			fc_x2_ref = cons_fc_x2[bx];
		}
#endif

		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		cons_fc[0] = fc_x0_ref;
#if AMREX_SPACEDIM >= 2
		cons_fc[1] = fc_x1_ref;
#endif
#if AMREX_SPACEDIM == 3
		cons_fc[2] = fc_x2_ref;
#endif
		const amrex::Real rho = cons_cc[bx](i, j, k, density_index);
		const amrex::Real px = cons_cc[bx](i, j, k, x1Momentum_index);
		const amrex::Real py = cons_cc[bx](i, j, k, x2Momentum_index);
		const amrex::Real pz = cons_cc[bx](i, j, k, x3Momentum_index);
		const amrex::Real E = cons_cc[bx](i, j, k, energy_index); // *total* gas energy per unit volume
		const amrex::Real Eint_aux = cons_cc[bx](i, j, k, internalEnergy_index);

		AMREX_ASSERT(!std::isnan(rho));
		AMREX_ASSERT(!std::isnan(px));
		AMREX_ASSERT(!std::isnan(py));
		AMREX_ASSERT(!std::isnan(pz));
		AMREX_ASSERT(!std::isnan(E));

		const amrex::Real vx = px / rho;
		const amrex::Real vy = py / rho;
		const amrex::Real vz = pz / rho;
		const amrex::Real kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
		amrex::Real magnetic_energy = 0.;

		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			// note, bx is the box, and bxi is the magnetic-field component
			const amrex::Real b_x0_m = fc_x0_ref(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x0_p = fc_x0_ref(i + 1, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x0 = 0.5 * (b_x0_m + b_x0_p);
#if AMREX_SPACEDIM >= 2
			const amrex::Real b_x1_m = fc_x1_ref(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x1_p = fc_x1_ref(i, j + 1, k, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x1 = 0.5 * (b_x1_m + b_x1_p);
#endif
#if AMREX_SPACEDIM == 3
			const amrex::Real b_x2_m = fc_x2_ref(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x2_p = fc_x2_ref(i, j, k + 1, Physics_Indices<problem_t>::mhdFirstIndex);
			const amrex::Real b_x2 = 0.5 * (b_x2_m + b_x2_p);
#endif
			magnetic_energy = 0.5 * (AMREX_D_TERM(b_x0 * b_x0, +b_x1 * b_x1, +b_x2 * b_x2));
		}
		const amrex::Real Eint_cons = E - kinetic_energy - magnetic_energy;

		const amrex::Real Pgas = ComputePressure(cons_cc[bx], i, j, k, &cons_fc);
		const amrex::Real eint_cons = Eint_cons / rho;
		const amrex::Real eint_aux = Eint_aux / rho;

		AMREX_ASSERT(rho > 0.);
		if constexpr (!is_eos_isothermal()) {
			AMREX_ASSERT(Pgas > 0.);
		}

		primVar[bx](i, j, k, primDensity_index) = rho;
		primVar[bx](i, j, k, x1Velocity_index) = vx;
		primVar[bx](i, j, k, x2Velocity_index) = vy;
		primVar[bx](i, j, k, x3Velocity_index) = vz;

		if constexpr (reconstruct_eint) {
			// save specific internal energy (SIE) == (Etot - KE) / rho
			primVar[bx](i, j, k, pressure_index) = eint_cons;
			// save auxiliary specific internal energy (SIE) == Eint_aux / rho
			primVar[bx](i, j, k, primEint_index) = eint_aux;
		} else {
			// save pressure
			primVar[bx](i, j, k, pressure_index) = Pgas;
			// save auxiliary internal energy (rho * e)
			primVar[bx](i, j, k, primEint_index) = Eint_aux;
		}

		// copy any passive scalars
		for (int nc = 0; nc < nscalars_; ++nc) {
			primVar[bx](i, j, k, primScalar0_index + nc) = cons_cc[bx](i, j, k, scalar0_index + nc);
		}

		// handle dust
		if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
			for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
				const amrex::Real dust_rho = cons_cc[bx](i, j, k, dustDensity_index + numDustVars_ * g);
				const amrex::Real dust_px = cons_cc[bx](i, j, k, x1DustMomentum_index + numDustVars_ * g);
				const amrex::Real dust_py = cons_cc[bx](i, j, k, x2DustMomentum_index + numDustVars_ * g);
				const amrex::Real dust_pz = cons_cc[bx](i, j, k, x3DustMomentum_index + numDustVars_ * g);

				AMREX_ASSERT(!std::isnan(dust_rho));
				AMREX_ASSERT(!std::isnan(dust_px));
				AMREX_ASSERT(!std::isnan(dust_py));
				AMREX_ASSERT(!std::isnan(dust_pz));

				AMREX_ASSERT(dust_rho >= 0.);
				if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
					primVar[bx](i, j, k, primDustNumberDensity_index + numDustVars_ * g) =
					    cons_cc[bx](i, j, k, dustNumberDensity_index + numDustVars_ * g);
				}

				const amrex::Real dust_vx = (dust_rho == 0) ? 0 : dust_px / dust_rho;
				const amrex::Real dust_vy = (dust_rho == 0) ? 0 : dust_py / dust_rho;
				const amrex::Real dust_vz = (dust_rho == 0) ? 0 : dust_pz / dust_rho;

				primVar[bx](i, j, k, primDustDensity_index + numDustVars_ * g) = dust_rho;
				primVar[bx](i, j, k, x1DustVelocity_index + numDustVars_ * g) = dust_vx;
				primVar[bx](i, j, k, x2DustVelocity_index + numDustVars_ * g) = dust_vy;
				primVar[bx](i, j, k, x3DustVelocity_index + numDustVars_ * g) = dust_vz;
			}
		}
	});
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeCellSpeeds(amrex::Array4<const amrex::Real> const &cons_cc, int i, int j, int k,
										   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
    -> amrex::GpuArray<amrex::Real, 3>
{
	// First-capture by early access
	const auto rho = cons_cc(i, j, k, density_index);
	const auto px = cons_cc(i, j, k, x1Momentum_index);
	const auto py = cons_cc(i, j, k, x2Momentum_index);
	const auto pz = cons_cc(i, j, k, x3Momentum_index);
	AMREX_ASSERT(!std::isnan(rho));
	AMREX_ASSERT(!std::isnan(px));
	AMREX_ASSERT(!std::isnan(py));
	AMREX_ASSERT(!std::isnan(pz));

	const auto vx = px / rho;
	const auto vy = py / rho;
	const auto vz = pz / rho;
	const double vel_magnitude = std::sqrt(vx * vx + vy * vy + vz * vz);
	double fastest_wavespeed = NAN;
	double b_sq_cell = 0.0;

	if (Physics_Traits<problem_t>::is_mhd_enabled) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cons_fc != nullptr, "ComputeCellSignalSpeed called without face-centered fields for MHD problem");
		amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(cons_cc, i, j, k);
		const auto total_energy = cons_cc(i, j, k, energy_index); // *total* gas energy per unit volume
		const auto kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
		const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
		const auto thermal_energy = total_energy - kinetic_energy - magnetic_energy;
		const auto bx1_m = (*cons_fc)[0](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx1_p = (*cons_fc)[0](i + 1, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx2_m = (*cons_fc)[1](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx2_p = (*cons_fc)[1](i, j + 1, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx3_m = (*cons_fc)[2](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx3_p = (*cons_fc)[2](i, j, k + 1, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx1 = 0.5 * (bx1_m + bx1_p);
		const auto bx2 = 0.5 * (bx2_m + bx2_p);
		const auto bx3 = 0.5 * (bx3_m + bx3_p);
		double b_sq = bx1 * bx1 + bx2 * bx2 + bx3 * bx3;
		b_sq_cell = b_sq;
		const auto pressure = ::quokka::EOS<problem_t>::ComputePressure(rho, thermal_energy, massScalars);
		double gp = ::quokka::EOS<problem_t>::gamma_ * pressure;

		double bgp_p = b_sq + gp;
		double const bgp_m = b_sq - gp;
		fastest_wavespeed = std::max({std::sqrt(0.5 * (bgp_p + std::sqrt(bgp_m * bgp_m + 4.0 * gp * (bx2 * bx2 + bx3 * bx3))) / rho),
					      std::sqrt(0.5 * (bgp_p + std::sqrt(bgp_m * bgp_m + 4.0 * gp * (bx1 * bx1 + bx3 * bx3))) / rho),
					      std::sqrt(0.5 * (bgp_p + std::sqrt(bgp_m * bgp_m + 4.0 * gp * (bx1 * bx1 + bx2 * bx2))) / rho)});
	} else {
		if constexpr (is_eos_isothermal()) {
			fastest_wavespeed = cs_iso_;
		} else {
			fastest_wavespeed = ComputeSoundSpeed(cons_cc, i, j, k, cons_fc);
		}
		AMREX_ASSERT(fastest_wavespeed > 0.);
	}
	return {vel_magnitude, fastest_wavespeed, b_sq_cell};
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto
HydroSystem<problem_t>::ComputeCellSignalSpeed(amrex::Array4<const amrex::Real> const &cons_cc, int i, int j, int k,
					       std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc, quokka::boris::Params const &boris)
    -> amrex::Real
{
	const auto speeds = ComputeCellSpeeds(cons_cc, i, j, k, cons_fc);
	const double vel_magnitude = speeds[0];
	const double fastest_wavespeed = speeds[1];

	double signal_max = fastest_wavespeed + vel_magnitude;
	if (Physics_Traits<problem_t>::is_mhd_enabled && boris.mode != quokka::boris::Mode::none) {
		// Boris correction: signal speed at the floor of the reduced speed of light
		const double rho = cons_cc(i, j, k, density_index);
		const double g_floor = quokka::boris::BaseGamma(boris.mode, rho, speeds[2], vel_magnitude, boris.speed, boris.flow_factor);
		signal_max = quokka::boris::MaxSignalSpeed(vel_magnitude, fastest_wavespeed, g_floor);
	}

	if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
		for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
			const amrex::Real dust_rho = cons_cc(i, j, k, dustDensity_index + g * numDustVars_);
			const amrex::Real dust_px = cons_cc(i, j, k, x1DustMomentum_index + g * numDustVars_);
			const amrex::Real dust_py = cons_cc(i, j, k, x2DustMomentum_index + g * numDustVars_);
			const amrex::Real dust_pz = cons_cc(i, j, k, x3DustMomentum_index + g * numDustVars_);
			AMREX_ASSERT(!std::isnan(dust_rho));
			AMREX_ASSERT(!std::isnan(dust_px));
			AMREX_ASSERT(!std::isnan(dust_py));
			AMREX_ASSERT(!std::isnan(dust_pz));

			const amrex::Real dust_vx = (dust_rho == 0) ? 0 : dust_px / dust_rho;
			const amrex::Real dust_vy = (dust_rho == 0) ? 0 : dust_py / dust_rho;
			const amrex::Real dust_vz = (dust_rho == 0) ? 0 : dust_pz / dust_rho;
			amrex::Real const dust_speed = std::sqrt(dust_vx * dust_vx + dust_vy * dust_vy + dust_vz * dust_vz);
			signal_max = std::max(signal_max, dust_speed + fastest_wavespeed);
		}
	}
	return signal_max;
}

template <typename problem_t>
auto HydroSystem<problem_t>::maxSignalSpeedLocal(amrex::MultiFab const &cons_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
						 quokka::boris::Params const &boris, amrex::MultiFab const *rhoA_mf) -> amrex::Real
{
	// return maximum signal speed on local grids
	const bool have_rhoA = (rhoA_mf != nullptr);
	amrex::MultiArray4<const amrex::Real> rhoA;
	if (have_rhoA) {
		rhoA = rhoA_mf->const_arrays();
	}
	auto const &cons_fc_x0 = cons_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = cons_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = cons_fc_mf[2].const_arrays();
#endif

	auto const &cons = cons_mf.const_arrays();
	return amrex::ParReduce(amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{}, cons_mf,
				amrex::IntVect(0), // no ghost cells
				[=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept -> amrex::GpuTuple<amrex::Real> {
					std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
					if (Physics_Traits<problem_t>::is_mhd_enabled) { // if instead of if constexpr to avoid nvcc issues
						cons_fc[0] = cons_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
						cons_fc[1] = cons_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
						cons_fc[2] = cons_fc_x2[bx];
#endif
					}
					if (have_rhoA) {
						const auto speeds = ComputeCellSpeeds(cons[bx], i, j, k, &cons_fc); // {|u|, c_f, B^2}
						const double gamma_A = 1.0 + rhoA[bx](i, j, k) / cons[bx](i, j, k, density_index);
						return {quokka::boris::MaxSignalSpeed(speeds[0], speeds[1], gamma_A)};
					}
					return {ComputeCellSignalSpeed(cons[bx], i, j, k, &cons_fc, boris)};
				});
}

template <typename problem_t>
void HydroSystem<problem_t>::ComputeMaxSignalSpeed(amrex::Array4<const amrex::Real> const &cons_cc,
						   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const &cons_fc, array_t &maxSignal,
						   amrex::Box const &indexRange, quokka::boris::Params const &boris)
{
	amrex::ParallelFor(indexRange,
			   [=] AMREX_GPU_DEVICE(int i, int j, int k) { maxSignal(i, j, k) = ComputeCellSignalSpeed(cons_cc, i, j, k, &cons_fc, boris); });
}

template <typename problem_t>
void HydroSystem<problem_t>::ComputeBorisInertia(amrex::MultiFab &rhoA_mf, amrex::MultiFab const &cons_mf,
						 std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf, quokka::boris::Params const &boris,
						 const amrex::Real s_target, amrex::IntVect const &nghost)
{
	const BL_PROFILE("HydroSystem::ComputeBorisInertia()");

	auto const &cons = cons_mf.const_arrays();
	auto const &cons_fc_x0 = cons_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = cons_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = cons_fc_mf[2].const_arrays();
#endif
	auto rhoA = rhoA_mf.arrays();

	amrex::ParallelFor(rhoA_mf, nghost, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
		cons_fc[0] = cons_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
		cons_fc[1] = cons_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
		cons_fc[2] = cons_fc_x2[bx];
#endif
		const auto speeds = ComputeCellSpeeds(cons[bx], i, j, k, &cons_fc); // {|u|, c_f, B^2}
		const double rho = cons[bx](i, j, k, density_index);
		double g = quokka::boris::BaseGamma(boris.mode, rho, speeds[2], speeds[0], boris.speed, boris.flow_factor);
		if (boris.mode == quokka::boris::Mode::adaptive) {
			// smallest inertia whose signal speed fits in the time step, never more than the floor
			g = std::min(g, quokka::boris::NeededGamma(speeds[0], speeds[1], s_target));
		}
		rhoA[bx](i, j, k) = (g - 1.0) * rho;
	});
}

template <typename problem_t>
auto HydroSystem<problem_t>::CheckStatesValid(amrex::MultiFab const &cons_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf) -> bool
{
	// check whether density or pressure are negative
	auto const &cons = cons_mf.const_arrays();
	auto const &cons_fc_x0 = cons_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = cons_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = cons_fc_mf[2].const_arrays();
#endif

	return amrex::ParReduce(amrex::TypeList<amrex::ReduceOpLogicalAnd>{}, amrex::TypeList<bool>{}, cons_mf,
				amrex::IntVect(0), // no ghost cells
				[=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept -> amrex::GpuTuple<bool> {
					std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};
					if (Physics_Traits<problem_t>::is_mhd_enabled) {
						cons_fc[0] = cons_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
						cons_fc[1] = cons_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
						cons_fc[2] = cons_fc_x2[bx];
#endif
					}
					const auto rho = cons[bx](i, j, k, density_index);
					const auto px = cons[bx](i, j, k, x1Momentum_index);
					const auto py = cons[bx](i, j, k, x2Momentum_index);
					const auto pz = cons[bx](i, j, k, x3Momentum_index);
					const auto E = cons[bx](i, j, k, energy_index);
					const auto vx = px / rho;
					const auto vy = py / rho;
					const auto vz = pz / rho;
					const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, &cons_fc);
					const auto kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
					const auto thermal_energy = E - kinetic_energy - magnetic_energy;
					const auto P = ComputePressure(cons[bx], i, j, k, &cons_fc);

					bool negativeDensity = (rho <= 0.);
					bool const negativePressure = (P <= 0.);

					if constexpr (is_eos_isothermal()) {
						if (negativeDensity) {
							printf("invalid state at (%d, %d, %d): rho %g\n", i, j, k, rho);
							return {false};
						}
					} else {
						if (negativeDensity || negativePressure) {
							printf("invalid state at (%d, %d, %d): rho %g, Etot %g, Eint %g, P %g\n", i, j, k, rho, E,
							       thermal_energy, P);
							return {false};
						}
					}
					return {true};
				});
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputePrimVars(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
										 std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
    -> quokka::valarray<amrex::Real, nHydroScalars_>
{
	// convert to primitive vars
	const auto rho = cons(i, j, k, density_index);
	const auto px = cons(i, j, k, x1Momentum_index);
	const auto py = cons(i, j, k, x2Momentum_index);
	const auto pz = cons(i, j, k, x3Momentum_index);
	const auto E = cons(i, j, k, energy_index); // *total* gas energy per unit volume
	const auto Eint_aux = cons(i, j, k, internalEnergy_index);
	const auto vx = px / rho;
	const auto vy = py / rho;
	const auto vz = pz / rho;
	const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
	const auto kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
	const auto thermal_energy = E - kinetic_energy - magnetic_energy;

	amrex::Real P = NAN;
	if constexpr (is_eos_isothermal()) {
		P = rho * cs_iso_ * cs_iso_;
	} else {
		amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);
		P = ::quokka::EOS<problem_t>::ComputePressure(rho, thermal_energy, massScalars);
	}

	quokka::valarray<amrex::Real, nHydroScalars_> primVars{rho, vx, vy, vz, P, Eint_aux};

	for (int n = 0; n < nscalars_; ++n) {
		primVars[primScalar0_index + n] = cons(i, j, k, scalar0_index + n);
	}
	return primVars;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeConsVars(quokka::valarray<amrex::Real, nHydroScalars_> const &prim)
    -> quokka::valarray<amrex::Real, nHydroScalars_>
{
	// convert to conserved vars
	Real const rho = prim[0];
	Real const v1 = prim[1];
	Real const v2 = prim[2];
	Real const v3 = prim[3];
	Real const P = prim[4];
	Real const Eint_aux = prim[5];

	Real const Eint = ::quokka::EOS<problem_t>::ComputeEintFromPres(rho, P);
	Real const Egas = Eint + 0.5 * rho * (v1 * v1 + v2 * v2 + v3 * v3);

	quokka::valarray<amrex::Real, nHydroScalars_> consVars{rho, rho * v1, rho * v2, rho * v3, Egas, Eint_aux};

	for (int i = 0; i < nscalars_; ++i) {
		consVars[scalar0_index + i] = prim[primScalar0_index + i];
	}
	return consVars;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputePressure(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
										 std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
    -> amrex::Real
{
	const auto rho = cons(i, j, k, density_index);
	const auto px = cons(i, j, k, x1Momentum_index);
	const auto py = cons(i, j, k, x2Momentum_index);
	const auto pz = cons(i, j, k, x3Momentum_index);
	const auto E = cons(i, j, k, energy_index); // *total* gas energy per unit volume
	const auto vx = px / rho;
	const auto vy = py / rho;
	const auto vz = pz / rho;
	const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
	const auto kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
	const auto thermal_energy = E - kinetic_energy - magnetic_energy;
	amrex::Real P = NAN;

	if constexpr (is_eos_isothermal()) {
		P = rho * cs_iso_ * cs_iso_;
	} else {
		amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);
		P = ::quokka::EOS<problem_t>::ComputePressure(rho, thermal_energy, massScalars);
	}
	return P;
}

template <typename problem_t>
void HydroSystem<problem_t>::ComputeGasPressure(amrex::MultiFab &cc_mf_out, int out_comp, amrex::MultiFab const &cc_mf_cVars,
						amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> const &fc_mf_cVars)
{
	for (amrex::MFIter mfi(cc_mf_out); mfi.isValid(); ++mfi) {
		const amrex::Box box_cc = mfi.growntilebox(cc_mf_out.nGrowVect());
		const auto &cc_a4_out = cc_mf_out.array(mfi);
		const auto &cc_a4_cVars = cc_mf_cVars.const_array(mfi);
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> fc_a4_cVars{};
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			for (int wcomp = 0; wcomp < AMREX_SPACEDIM; ++wcomp) {
				fc_a4_cVars[wcomp] = fc_mf_cVars[wcomp].const_array(mfi);
			}
		}
		amrex::ParallelFor(box_cc, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
			cc_a4_out(i, j, k, out_comp) = ComputePressure(cc_a4_cVars, i, j, k, &fc_a4_cVars);
		});
	}
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto
HydroSystem<problem_t>::ComputeInternalEnergy(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
					      std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc) -> amrex::Real
{
	const auto rho = cons(i, j, k, density_index);
	const auto px = cons(i, j, k, x1Momentum_index);
	const auto py = cons(i, j, k, x2Momentum_index);
	const auto pz = cons(i, j, k, x3Momentum_index);
	const auto E = cons(i, j, k, energy_index); // *total* gas energy per unit volume
	const auto kinetic_energy = 0.5 * (px * px + py * py + pz * pz) / rho;
	const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
	const auto internal_energy = E - kinetic_energy - magnetic_energy;

	return internal_energy;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeSoundSpeed(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
										   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
    -> amrex::Real
{
	const auto rho = cons(i, j, k, density_index);
	const auto Eint = ComputeInternalEnergy(cons, i, j, k, cons_fc);

	amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);
	amrex::Real P = ::quokka::EOS<problem_t>::ComputePressure(rho, Eint, massScalars);
	amrex::Real cs = ::quokka::EOS<problem_t>::ComputeSoundSpeed(rho, P, massScalars);

	return cs;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto
HydroSystem<problem_t>::ComputeIsothermalSoundSpeed(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
						    std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc) -> amrex::Real
{
	const auto rho = cons(i, j, k, density_index);
	const auto px = cons(i, j, k, x1Momentum_index);
	const auto py = cons(i, j, k, x2Momentum_index);
	const auto pz = cons(i, j, k, x3Momentum_index);
	const auto E = cons(i, j, k, energy_index); // *total* gas energy per unit volume
	const auto vx = px / rho;
	const auto vy = py / rho;
	const auto vz = pz / rho;
	const auto magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
	const auto kinetic_energy = 0.5 * rho * (vx * vx + vy * vy + vz * vz);
	const auto thermal_energy = E - kinetic_energy - magnetic_energy;

	amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);
	amrex::Real P = ::quokka::EOS<problem_t>::ComputePressure(rho, thermal_energy, massScalars);
	amrex::Real cs = ::quokka::EOS<problem_t>::ComputeIsothermalSoundSpeed(rho, P);

	return cs;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto
HydroSystem<problem_t>::ComputeMagneticEnergy(int i, int j, int k, std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc) -> amrex::Real
{
	if constexpr (!Physics_Traits<problem_t>::is_mhd_enabled) {
		return 0.0;
	} else {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cons_fc != nullptr, "ComputeMagneticEnergy called without face-centered fields for MHD problem");

		const auto bx1_m = (*cons_fc)[0](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx1_p = (*cons_fc)[0](i + 1, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx2_m = (*cons_fc)[1](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx2_p = (*cons_fc)[1](i, j + 1, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx3_m = (*cons_fc)[2](i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx3_p = (*cons_fc)[2](i, j, k + 1, Physics_Indices<problem_t>::mhdFirstIndex);
		const auto bx1 = 0.5 * (bx1_m + bx1_p);
		const auto bx2 = 0.5 * (bx2_m + bx2_p);
		const auto bx3 = 0.5 * (bx3_m + bx3_p);
		const auto b_sq = bx1 * bx1 + bx2 * bx2 + bx3 * bx3;
		return 0.5 * b_sq;
	}
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputePlasmaBeta(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k,
										   std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> const *cons_fc)
    -> amrex::Real
{
	if constexpr (!Physics_Traits<problem_t>::is_mhd_enabled) {
		return std::numeric_limits<amrex::Real>::max();
	} else {
		const amrex::Real pressure_thermal = ComputePressure(cons, i, j, k, cons_fc);
		const amrex::Real magnetic_energy = ComputeMagneticEnergy(i, j, k, cons_fc);
		if (magnetic_energy <= 0.0) {
			return std::numeric_limits<amrex::Real>::max();
		}
		return pressure_thermal / magnetic_energy;
	}
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeVelocityX1(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k)
    -> amrex::Real
{
	amrex::Real const rho = cons(i, j, k, density_index);
	amrex::Real const vel_x = cons(i, j, k, x1Momentum_index) / rho;
	return vel_x;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeVelocityX2(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k)
    -> amrex::Real
{
	amrex::Real const rho = cons(i, j, k, density_index);
	amrex::Real const vel_y = cons(i, j, k, x2Momentum_index) / rho;
	return vel_y;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeVelocityX3(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k)
    -> amrex::Real
{
	amrex::Real const rho = cons(i, j, k, density_index);
	amrex::Real const vel_z = cons(i, j, k, x3Momentum_index) / rho;
	return vel_z;
}

template <typename problem_t>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::isStateValid(amrex::Array4<const amrex::Real> const &cons, int i, int j, int k) -> bool
{
	// check if cons(i, j, k) is a valid state
	const amrex::Real rho = cons(i, j, k, density_index);
	bool isDensityPositive = (rho > 0.);

	if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
		for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
			const amrex::Real dust_rho = cons(i, j, k, dustDensity_index + g * numDustVars_);
			bool valid = std::isfinite(dust_rho) && dust_rho >= 0;
			for (int d = 0; d < 3; ++d) {
				amrex::Real const momentum = cons(i, j, k, x1DustMomentum_index + d + g * numDustVars_);
				valid = valid && std::isfinite(momentum) && (dust_rho > 0 || momentum == 0);
			}
			if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
				amrex::Real const number = cons(i, j, k, dustNumberDensity_index + g * numDustVars_);
				valid = valid && std::isfinite(number) && number >= 0 && ((dust_rho == 0) == (number == 0));
			}
			isDensityPositive = isDensityPositive && valid;
		}
	}

	bool isMassScalarPositive = true;
	if constexpr (nmscalars_ > 0) {
		amrex::GpuArray<Real, nmscalars_> massScalars_ = RadSystem<problem_t>::ComputeMassScalars(cons, i, j, k);

		for (int idx = 0; idx < nmscalars_; ++idx) {
			if (massScalars_[idx] < 0.0) {
				isMassScalarPositive = false;
				break; // Exit the loop early if any element is not positive
			}
		}
	}
	// when the dual energy method is used, we *cannot* reset on pressure
	// failures. on the other hand, we don't need to -- the auxiliary internal
	// energy is used instead!

	return isDensityPositive && isMassScalarPositive;
}

template <typename problem_t>
void HydroSystem<problem_t>::ComputeRhsFromFluxes(amrex::MultiFab &rhs_mf, std::array<amrex::MultiFab, AMREX_SPACEDIM> const &fluxArray,
						  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx, const int nvars)
{
	// compute the total right-hand-side for the MOL integration

	// By convention, the fluxes are defined on the left edge of each zone,
	// i.e. flux_(i) is the flux *into* zone i through the interface on the
	// left of zone i, and -1.0*flux(i+1) is the flux *into* zone i through
	// the interface on the right of zone i.

	auto const x1Flux = fluxArray[0].const_arrays();
#if (AMREX_SPACEDIM >= 2)
	auto const x2Flux = fluxArray[1].const_arrays();
#endif
#if (AMREX_SPACEDIM == 3)
	auto const x3Flux = fluxArray[2].const_arrays();
#endif
	auto rhs = rhs_mf.arrays();

	amrex::ParallelFor(rhs_mf, amrex::IntVect{0}, nvars, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k, int n) noexcept {
		rhs[bx](i, j, k, n) = AMREX_D_TERM((1.0 / dx[0]) * (x1Flux[bx](i, j, k, n) - x1Flux[bx](i + 1, j, k, n)),
						   +(1.0 / dx[1]) * (x2Flux[bx](i, j, k, n) - x2Flux[bx](i, j + 1, k, n)),
						   +(1.0 / dx[2]) * (x3Flux[bx](i, j, k, n) - x3Flux[bx](i, j, k + 1, n)));
	});
}

template <typename problem_t>
void HydroSystem<problem_t>::PredictStep(amrex::MultiFab const &consVarOld_mf, amrex::MultiFab &consVarNew_mf, amrex::MultiFab const &rhs_mf, const double dt,
					 const int nvars, amrex::iMultiFab &redoFlag_mf, typename DustSystem<problem_t>::GrainMassBounds const &massBounds,
					 amrex::MultiFab const *rhoA_mf)
{
	const BL_PROFILE("HydroSystem::PredictStep()");

	auto const &consVarOld = consVarOld_mf.const_arrays();
	auto const &rhs = rhs_mf.const_arrays();
	auto consVarNew = consVarNew_mf.arrays();
	auto redoFlag = redoFlag_mf.arrays();
	const bool use_boris = (rhoA_mf != nullptr);
	amrex::MultiArray4<const amrex::Real> rhoA_arrs;
	if (use_boris) {
		rhoA_arrs = rhoA_mf->const_arrays();
	}

	amrex::ParallelFor(consVarNew_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		for (int n = 0; n < nvars; ++n) {
			consVarNew[bx](i, j, k, n) = consVarOld[bx](i, j, k, n) + dt * rhs[bx](i, j, k, n);
		}
		// Boris correction: the fluxes update (rho + rhoA) u and E + rhoA u^2 / 2, with rhoA frozen during the step.
		// Convert the old state to these variables, add the fluxes, and convert back with the new density.
		// A cell with rhoA = 0 keeps the plain update above, so it is bit-identical to a run without the correction.
		if (use_boris && rhoA_arrs[bx](i, j, k) > 0.0) {
			const double rhoA = rhoA_arrs[bx](i, j, k);
			const double rho_old = consVarOld[bx](i, j, k, density_index);
			const double rho_new = consVarNew[bx](i, j, k, density_index);
			const double g_old = 1.0 + rhoA / rho_old;
			double v_sq_old = 0.0;
			double v_sq_new = 0.0;
			for (int n = x1Momentum_index; n <= x3Momentum_index; ++n) {
				const double mom_old = consVarOld[bx](i, j, k, n);
				const double v_new = (g_old * mom_old + dt * rhs[bx](i, j, k, n)) / (rho_new + rhoA);
				consVarNew[bx](i, j, k, n) = rho_new * v_new;
				v_sq_old += (mom_old / rho_old) * (mom_old / rho_old);
				v_sq_new += v_new * v_new;
			}
			consVarNew[bx](i, j, k, energy_index) += 0.5 * rhoA * (v_sq_old - v_sq_new);
		}
		// check if state is valid -- flag for re-do if not
		if (!isStateValid(consVarNew[bx], i, j, k)) {
			redoFlag[bx](i, j, k) = quokka::redoFlag::redo;
		} else {
			redoFlag[bx](i, j, k) = quokka::redoFlag::none;
		}
	});
	if constexpr (Physics_Traits<problem_t>::is_dust_gsd_enabled) {
		DustSystem<problem_t>::FlagInvalidGsdCells(consVarNew_mf, redoFlag_mf, massBounds);
	}
}

template <typename problem_t>
void HydroSystem<problem_t>::AddFluxesRK2(amrex::MultiFab &Unew_mf, amrex::MultiFab const &U0_mf, amrex::MultiFab const &U1_mf, amrex::MultiFab const &rhs_mf,
					  const double dt, const int nvars, amrex::iMultiFab &redoFlag_mf)
{
	const BL_PROFILE("HydroSystem::AddFluxesRK2()");

	auto const &U0 = U0_mf.const_arrays();
	auto const &U1 = U1_mf.const_arrays();
	auto const &rhs = rhs_mf.const_arrays();
	auto U_new = Unew_mf.arrays();
	auto redoFlag = redoFlag_mf.arrays();

	amrex::ParallelFor(Unew_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		for (int n = 0; n < nvars; ++n) {
			// RK-SSP2 integrator
			const double U_0 = U0[bx](i, j, k, n);
			const double U_1 = U1[bx](i, j, k, n);
			const double FU = dt * rhs[bx](i, j, k, n);

			// save results in U_new
			U_new[bx](i, j, k, n) = (0.5 * U_0 + 0.5 * U_1) + 0.5 * FU;
		}

		// check if state is valid -- flag for re-do if not
		if (!isStateValid(U_new[bx], i, j, k)) {
			redoFlag[bx](i, j, k) = quokka::redoFlag::redo;
		} else {
			redoFlag[bx](i, j, k) = quokka::redoFlag::none;
		}
	});
}

template <typename problem_t>
template <FluxDir DIR>
void HydroSystem<problem_t>::ComputeFlatteningCoefficients(amrex::MultiFab const &primVar_mf, amrex::MultiFab &x1Chi_mf, const int nghost)
{
	// compute the PPM shock flattening coefficient following
	//   Appendix B1 of Mignone+ 2005 [this description has typos].
	// Method originally from Miller & Colella,
	//   Journal of Computational Physics 183, 26–82 (2002) [no typos].

	constexpr double beta_max = 0.85;
	constexpr double beta_min = 0.75;
	constexpr double Zmax = 0.75;
	constexpr double Zmin = 0.25;

	auto const &primVar_in = primVar_mf.const_arrays();
	auto x1Chi_in = x1Chi_mf.arrays();
	amrex::IntVect ng{AMREX_D_DECL(nghost, nghost, nghost)};

	// cell-centered kernel
	amrex::ParallelFor(primVar_mf, ng, [=] AMREX_GPU_DEVICE(int bx, int i_in, int j_in, int k_in) {
		quokka::Array4View<const amrex::Real, DIR> primVar(primVar_in[bx]);
		quokka::Array4View<amrex::Real, DIR> x1Chi(x1Chi_in[bx]);
		auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);

		amrex::Real Pplus2 = primVar(i + 2, j, k, pressure_index);
		amrex::Real Pplus1 = primVar(i + 1, j, k, pressure_index);
		amrex::Real P = primVar(i, j, k, pressure_index);
		amrex::Real Pminus1 = primVar(i - 1, j, k, pressure_index);
		amrex::Real Pminus2 = primVar(i - 2, j, k, pressure_index);

		if constexpr (reconstruct_eint) {
			// compute (rho e) (gamma - 1)
			amrex::GpuArray<Real, nmscalars_> massScalars_plus2 = RadSystem<problem_t>::ComputeMassScalars(primVar, i + 2, j, k);
			Pplus2 = ::quokka::EOS<problem_t>::ComputePressure(primVar(i + 2, j, k, primDensity_index),
									   primVar(i + 2, j, k, primDensity_index) * Pplus2, massScalars_plus2);
			amrex::GpuArray<Real, nmscalars_> massScalars_plus1 = RadSystem<problem_t>::ComputeMassScalars(primVar, i + 1, j, k);
			Pplus1 = ::quokka::EOS<problem_t>::ComputePressure(primVar(i + 1, j, k, primDensity_index),
									   primVar(i + 1, j, k, primDensity_index) * Pplus1, massScalars_plus1);
			amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(primVar, i, j, k);
			P = ::quokka::EOS<problem_t>::ComputePressure(primVar(i, j, k, primDensity_index), primVar(i, j, k, primDensity_index) * P,
								      massScalars);
			amrex::GpuArray<Real, nmscalars_> massScalars_minus1 = RadSystem<problem_t>::ComputeMassScalars(primVar, i - 1, j, k);
			Pminus1 = ::quokka::EOS<problem_t>::ComputePressure(primVar(i - 1, j, k, primDensity_index),
									    primVar(i - 1, j, k, primDensity_index) * Pminus1, massScalars_minus1);
			amrex::GpuArray<Real, nmscalars_> massScalars_minus2 = RadSystem<problem_t>::ComputeMassScalars(primVar, i - 2, j, k);
			Pminus2 = ::quokka::EOS<problem_t>::ComputePressure(primVar(i - 2, j, k, primDensity_index),
									    primVar(i - 2, j, k, primDensity_index) * Pminus2, massScalars_minus2);
		}

		if constexpr (is_eos_isothermal()) {
			const amrex::Real cs_sq = cs_iso_ * cs_iso_;
			Pplus2 = primVar(i + 2, j, k, primDensity_index) * cs_sq;
			Pplus1 = primVar(i + 1, j, k, primDensity_index) * cs_sq;
			P = primVar(i, j, k, primDensity_index) * cs_sq;
			Pminus1 = primVar(i - 1, j, k, primDensity_index) * cs_sq;
			Pminus2 = primVar(i - 2, j, k, primDensity_index) * cs_sq;
		}

		// beta is a measure of shock resolution (Eq. 74 of Miller & Colella 2002)
		// Miller & Collela note: "If beta is 1/2, then pressure is linear across
		//   four computational cells. If beta is small enough, then we assume that
		//   any discontinuity is already sufficiently well resolved that additional
		//   dissipation (flattening) is not required."
		const double beta_denom = std::abs(Pplus2 - Pminus2);
		// avoid division by zero (in this case, chi = 1 anyway)
		const double beta = (beta_denom != 0) ? (std::abs(Pplus1 - Pminus1) / beta_denom) : 0;

		// Eq. 75 of Miller & Colella 2002
		const double chi_min = std::max(0., std::min(1., (beta_max - beta) / (beta_max - beta_min)));

		// Z is a measure of shock strength (Eq. 76 of Miller & Colella 2002)
		amrex::GpuArray<Real, nmscalars_> massScalars = RadSystem<problem_t>::ComputeMassScalars(primVar, i, j, k);
		double K_S = std::pow(::quokka::EOS<problem_t>::ComputeSoundSpeed(primVar(i, j, k, primDensity_index), P, massScalars), 2) *
			     primVar(i, j, k, primDensity_index);
		if constexpr (is_eos_isothermal()) {
			K_S = primVar(i, j, k, primDensity_index) * cs_iso_ * cs_iso_;
		}

		const double Z = std::abs(Pplus1 - Pminus1) / K_S;

		// check for converging flow along the normal direction DIR (Eq. 77)
		int velocity_index = 0;
		if constexpr (DIR == FluxDir::X1) {
			velocity_index = x1Velocity_index;
		} else if constexpr (DIR == FluxDir::X2) {
			velocity_index = x2Velocity_index;
		} else if constexpr (DIR == FluxDir::X3) {
			velocity_index = x3Velocity_index;
		}
		double chi = 1.0;
		if (primVar(i + 1, j, k, velocity_index) < primVar(i - 1, j, k, velocity_index)) {
			chi = std::max(chi_min, std::min(1., (Zmax - Z) / (Zmax - Zmin)));
		}

		x1Chi(i, j, k) = chi;
	});
}

template <typename problem_t>
template <FluxDir DIR>
void HydroSystem<problem_t>::FlattenShocks(amrex::MultiFab const &q_mf, amrex::MultiFab const &x1Chi_mf, amrex::MultiFab const &x2Chi_mf,
					   amrex::MultiFab const &x3Chi_mf, amrex::MultiFab &x1LeftState_mf, amrex::MultiFab &x1RightState_mf, const int nghost,
					   const int nvars)
{
	// Apply shock flattening based on Miller & Colella (2002)
	// [This is necessary to get a reasonable solution to the slow-moving
	// shock problem, and reduces post-shock oscillations in other cases.]

	auto const &q_in = q_mf.const_arrays();
	auto const &x1Chi_in = x1Chi_mf.const_arrays();
	auto const &x2Chi_in = x2Chi_mf.const_arrays();
	auto const &x3Chi_in = x3Chi_mf.const_arrays();
	auto x1LeftState_in = x1LeftState_mf.arrays();
	auto x1RightState_in = x1RightState_mf.arrays();
	amrex::IntVect ng{AMREX_D_DECL(nghost, nghost, nghost)};

	// cell-centered kernel
	amrex::ParallelFor(q_mf, ng, nvars, [=] AMREX_GPU_DEVICE(int bx, int i_in, int j_in, int k_in, int n) {
		quokka::Array4View<const amrex::Real, DIR> q(q_in[bx]);
		quokka::Array4View<amrex::Real, DIR> x1LeftState(x1LeftState_in[bx]);
		quokka::Array4View<amrex::Real, DIR> x1RightState(x1RightState_in[bx]);

		// compute coefficient as the minimum from adjacent cells along *each
		// axis*
		//  (Eq. 86 of Miller & Colella 2001; Eq. 78 of Miller & Colella 2002)
		double const chi_ijk = std::min({
		    x1Chi_in[bx](i_in - 1, j_in, k_in),
		    x1Chi_in[bx](i_in, j_in, k_in),
		    x1Chi_in[bx](i_in + 1, j_in, k_in),
#if (AMREX_SPACEDIM >= 2)
		    x2Chi_in[bx](i_in, j_in - 1, k_in),
		    x2Chi_in[bx](i_in, j_in, k_in),
		    x2Chi_in[bx](i_in, j_in + 1, k_in),
#endif
#if (AMREX_SPACEDIM == 3)
		    x3Chi_in[bx](i_in, j_in, k_in - 1),
		    x3Chi_in[bx](i_in, j_in, k_in),
		    x3Chi_in[bx](i_in, j_in, k_in + 1),
#endif
		});

		auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);

		// get interfaces
		const double a_minus = x1RightState(i, j, k, n);
		const double a_plus = x1LeftState(i + 1, j, k, n);
		const double a_mean = q(i, j, k, n);

		// left side of zone i (Eq. 70a)
		const double new_a_minus = chi_ijk * a_minus + (1. - chi_ijk) * a_mean;

		// right side of zone i (Eq. 70b)
		const double new_a_plus = chi_ijk * a_plus + (1. - chi_ijk) * a_mean;

		x1RightState(i, j, k, n) = new_a_minus;
		x1LeftState(i + 1, j, k, n) = new_a_plus;
	});

#if (AMREX_SPACEDIM < 2)
	amrex::ignore_unused(x2Chi_in);
#endif
#if (AMREX_SPACEDIM < 3)
	amrex::ignore_unused(x3Chi_in);
#endif
}

template <typename problem_t>
template <FluxDir DIR, typename ArrayType>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto HydroSystem<problem_t>::ComputeNormalSignalSpeed(ArrayType const &q, ArrayType const &b, int i, int j, int k,
											  const double bx1, const double rhoA) -> double
{
	quokka::HydroState<nscalars_, nmscalars_> s{};
	s.rho = q(i, j, k, primDensity_index);
	s.by = b(i, j, k, 0);
	s.bz = b(i, j, k, 1);
	if constexpr (is_eos_isothermal()) {
		s.P = s.rho * (cs_iso_ * cs_iso_);
	} else if constexpr (reconstruct_eint) {
		// pressure_index is actually the specific internal energy
		s.P =
		    ::quokka::EOS<problem_t>::ComputePressure(s.rho, s.rho * q(i, j, k, pressure_index), RadSystem<problem_t>::ComputeMassScalars(q, i, j, k));
	} else {
		s.P = q(i, j, k, pressure_index);
	}
	const double un = q(i, j, k, x1Velocity_index + static_cast<int>(DIR));
	const auto [lm, lp] = quokka::boris::CharacteristicSpeeds(un, FastMagnetoSonicSpeed(gamma_, s, bx1), 1.0 + rhoA / s.rho);
	return std::max(-lm, lp);
}

template <typename problem_t>
template <FluxDir DIR>
void HydroSystem<problem_t>::LimitBorisFaceStates(amrex::MultiFab const &q_mf, amrex::MultiFab const &bfield_mf, amrex::MultiFab const &faceB_mf,
						  amrex::MultiFab const &rhoA_mf, amrex::MultiFab &x1LeftState_mf, amrex::MultiFab &x1RightState_mf,
						  amrex::MultiFab &x1LeftState_bfield_mf, amrex::MultiFab &x1RightState_bfield_mf, const double speed_max,
						  const int nghost, const int nvars)
{
	const BL_PROFILE("HydroSystem::LimitBorisFaceStates()");

	auto const &q_in = q_mf.const_arrays();
	auto const &b_in = bfield_mf.const_arrays();
	auto const &faceB_in = faceB_mf.const_arrays();
	auto const &rhoA_in = rhoA_mf.const_arrays();
	auto x1LeftState_in = x1LeftState_mf.arrays();
	auto x1RightState_in = x1RightState_mf.arrays();
	auto x1LeftState_bfield_in = x1LeftState_bfield_mf.arrays();
	auto x1RightState_bfield_in = x1RightState_bfield_mf.arrays();
	amrex::IntVect ng{AMREX_D_DECL(nghost, nghost, nghost)};

	// face-centered kernel
	amrex::ParallelFor(x1LeftState_mf, ng, [=] AMREX_GPU_DEVICE(int bx, int i_in, int j_in, int k_in) noexcept {
		quokka::Array4View<const amrex::Real, DIR> const q(q_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> const b(b_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> const faceB(faceB_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> const rhoA(rhoA_in[bx]);
		auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);
		const double bx1 = faceB(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);

		for (int side = 0; side < 2; ++side) {
			const int ic = (side == 0) ? i - 1 : i; // the cell on this side of the face
			quokka::Array4View<amrex::Real, DIR> const state((side == 0) ? x1LeftState_in[bx] : x1RightState_in[bx]);
			quokka::Array4View<amrex::Real, DIR> const state_b((side == 0) ? x1LeftState_bfield_in[bx] : x1RightState_bfield_in[bx]);
			const double rhoA_cell = rhoA(ic, j, k);
			const double speed = HydroSystem<problem_t>::template ComputeNormalSignalSpeed<DIR>(state, state_b, i, j, k, bx1, rhoA_cell);
			if (speed > speed_max && speed > HydroSystem<problem_t>::template ComputeNormalSignalSpeed<DIR>(q, b, ic, j, k, bx1, rhoA_cell)) {
				for (int n = 0; n < nvars; ++n) {
					state(i, j, k, n) = q(ic, j, k, n);
				}
				state_b(i, j, k, 0) = b(ic, j, k, 0);
				state_b(i, j, k, 1) = b(ic, j, k, 1);
			}
		}
	});
}

// to ensure that physical quantities are within reasonable
// floors and ceilings which can be set in the param file
template <typename problem_t>
template <typename DensityFloorFunc>
void HydroSystem<problem_t>::EnforceLimits(amrex::Real const densityFloor, amrex::Real const dustDensityFloor, amrex::Real const tempFloor,
					   amrex::Real const massScalarFloor, amrex::MultiFab &state_mf,
					   std::array<amrex::MultiFab, AMREX_SPACEDIM> const &state_fc_mf, amrex::Geometry const &geom,
					   DensityFloorFunc const &density_floor_func)
{
	auto state = state_mf.arrays();
	auto const &state_fc_x0 = state_fc_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto const &state_fc_x1 = state_fc_mf[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &state_fc_x2 = state_fc_mf[2].const_arrays();
#endif
	auto const prob_lo = geom.ProbLoArray();
	auto const dx = geom.CellSizeArray();

	amrex::ParallelFor(state_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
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

		amrex::Real localDensityFloor = density_floor_func(x, y, z, densityFloor);

		// Enforce density floor (do not adjust energies here!!)
		amrex::Real rho_new = NAN;
		{
			amrex::Real const rho = state[bx](i, j, k, density_index);
			rho_new = rho;

			if (rho < localDensityFloor) {
				rho_new = localDensityFloor;
				state[bx](i, j, k, density_index) = rho_new;

				if (nscalars_ > 0) {
					for (int n = 0; n < nscalars_; ++n) {
						if (rho <= 0.0) {
							state[bx](i, j, k, scalar0_index + n) = 0.0;
						} else {
							state[bx](i, j, k, scalar0_index + n) *= rho_new / rho;
						}
					}
				}
			}
		}

		// Enforce mass scalars floor
		if (nmscalars_ > 0) {
			amrex::Real sp_sum = 0.0;
			for (int idx = 0; idx < nmscalars_; ++idx) {
				if (state[bx](i, j, k, scalar0_index + idx) < 0.0) {
					state[bx](i, j, k, scalar0_index + idx) = massScalarFloor * rho_new;
				}
				// get sum to renormalize
				sp_sum += state[bx](i, j, k, scalar0_index + idx);
			}

			if ((sp_sum > std::numeric_limits<amrex::Real>::min()) && (rho_new > std::numeric_limits<amrex::Real>::min())) {
				sp_sum /= rho_new; // get mass fractions
				for (int idx = 0; idx < nmscalars_; ++idx) {
					// renormalize
					state[bx](i, j, k, scalar0_index + idx) /= sp_sum;
				}
			}
		}

		// Enforce the dust density floor only for non-GSD dust.
		amrex::Real const dust_floor = dustDensityFloor;
		if constexpr (Physics_Traits<problem_t>::is_dust_enabled && !Physics_Traits<problem_t>::is_dust_gsd_enabled) {
			for (int g = 0; g < Physics_Traits<problem_t>::nDustGroups; ++g) {
				amrex::Real dust_rho = state[bx](i, j, k, dustDensity_index + g * numDustVars_);
				if (dust_rho < dust_floor) {
					state[bx](i, j, k, dustDensity_index + g * numDustVars_) = dust_floor;
				}
			}
		}

		// Enforce temperature floor
		if ((rho_new > std::numeric_limits<amrex::Real>::min()) && !HydroSystem<problem_t>::is_eos_isothermal()) {
			amrex::Real const vx1 = state[bx](i, j, k, x1Momentum_index) / rho_new;
			amrex::Real const vx2 = state[bx](i, j, k, x2Momentum_index) / rho_new;
			amrex::Real const vx3 = state[bx](i, j, k, x3Momentum_index) / rho_new;
			amrex::Real const Ekin = 0.5 * rho_new * (vx1 * vx1 + vx2 * vx2 + vx3 * vx3);

			// Enforce temperature floor (for total energy)
			// First-capture face-centered arrays before any constexpr-if context for CUDA.
			std::remove_cv_t<std::remove_reference_t<decltype(state_fc_x0[bx])>> state_fc_x0_ref{};
#if AMREX_SPACEDIM >= 2
			std::remove_cv_t<std::remove_reference_t<decltype(state_fc_x1[bx])>> state_fc_x1_ref{};
#endif
#if AMREX_SPACEDIM == 3
			std::remove_cv_t<std::remove_reference_t<decltype(state_fc_x2[bx])>> state_fc_x2_ref{};
#endif
			if (Physics_Traits<problem_t>::is_mhd_enabled) {
				state_fc_x0_ref = state_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
				state_fc_x1_ref = state_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
				state_fc_x2_ref = state_fc_x2[bx];
#endif
			}
			std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> state_fc{};
			state_fc[0] = state_fc_x0_ref;
#if AMREX_SPACEDIM >= 2
			state_fc[1] = state_fc_x1_ref;
#endif
#if AMREX_SPACEDIM == 3
			state_fc[2] = state_fc_x2_ref;
#endif

			amrex::Real const Emag = ComputeMagneticEnergy(i, j, k, &state_fc);
			amrex::Real const Eint = ComputeInternalEnergy(state[bx], i, j, k, &state_fc);
			amrex::GpuArray<Real, nmscalars_> const massScalars = RadSystem<problem_t>::ComputeMassScalars(state[bx], i, j, k);
			amrex::Real const primTemp = ::quokka::EOS<problem_t>::ComputeTgasFromEint(rho_new, Eint, massScalars);

			if (primTemp < tempFloor) {
				amrex::Real const prim_eint = ::quokka::EOS<problem_t>::ComputeEintFromTgas(rho_new, tempFloor, massScalars);
				state[bx](i, j, k, energy_index) = Ekin + Emag + prim_eint;
			}

			// Enforce temperature floor (for auxiliary internal energy)
			amrex::Real const auxEint = state[bx](i, j, k, internalEnergy_index);
			amrex::Real const auxTemp = ::quokka::EOS<problem_t>::ComputeTgasFromEint(rho_new, auxEint, massScalars);

			if (auxTemp < tempFloor) {
				amrex::Real const new_Eint = ::quokka::EOS<problem_t>::ComputeEintFromTgas(rho_new, tempFloor, massScalars);
				state[bx](i, j, k, internalEnergy_index) = new_Eint;
				// total energy should NOT be updated here
			}
		}
	});
}

template <typename problem_t>
void HydroSystem<problem_t>::AddInternalEnergyPdV(amrex::MultiFab &rhs_mf, amrex::MultiFab const &consVar_mf,
						  std::array<amrex::MultiFab, AMREX_SPACEDIM> const &cons_fc_mf,
						  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const dx,
						  std::array<amrex::MultiFab, AMREX_SPACEDIM> const &faceVelArray, amrex::iMultiFab const &redoFlag_mf)
{
	// compute P dV source term for the internal energy equation,
	// using the face-centered velocities in faceVelArray and the pressure
	auto const &cons_fc_x0 = cons_fc_mf[0].const_arrays();
	auto vel_x = faceVelArray[0].const_arrays();

#if AMREX_SPACEDIM >= 2
	auto const &cons_fc_x1 = cons_fc_mf[1].const_arrays();
	auto vel_y = faceVelArray[1].const_arrays();
#endif
#if AMREX_SPACEDIM == 3
	auto const &cons_fc_x2 = cons_fc_mf[2].const_arrays();
	auto vel_z = faceVelArray[2].const_arrays();
#endif

	auto const &consVar = consVar_mf.const_arrays();
	auto const &redoFlag = redoFlag_mf.const_arrays();
	auto rhs = rhs_mf.arrays();

	amrex::ParallelFor(rhs_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
		// get cell-centered pressure
		std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM> cons_fc{};

		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			cons_fc[0] = cons_fc_x0[bx];
#if AMREX_SPACEDIM >= 2
			cons_fc[1] = cons_fc_x1[bx];
#endif
#if AMREX_SPACEDIM == 3
			cons_fc[2] = cons_fc_x2[bx];
#endif
		}
		const amrex::Real Pgas = ComputePressure(consVar[bx], i, j, k, &cons_fc);

		// compute div v from face-centered velocities
		amrex::Real div_v = NAN;

		if (redoFlag[bx](i, j, k) == quokka::redoFlag::none) {
			div_v = AMREX_D_TERM((vel_x[bx](i + 1, j, k) - vel_x[bx](i, j, k)) / dx[0], +(vel_y[bx](i, j + 1, k) - vel_y[bx](i, j, k)) / dx[1],
					     +(vel_z[bx](i, j, k + 1) - vel_z[bx](i, j, k)) / dx[2]);
		} else {
			div_v = 0.5 * (AMREX_D_TERM((ComputeVelocityX1(consVar[bx], i + 1, j, k) - ComputeVelocityX1(consVar[bx], i - 1, j, k)) / dx[0],
						    +(ComputeVelocityX2(consVar[bx], i, j + 1, k) - ComputeVelocityX2(consVar[bx], i, j - 1, k)) / dx[1],
						    +(ComputeVelocityX3(consVar[bx], i, j, k + 1) - ComputeVelocityX3(consVar[bx], i, j, k - 1)) / dx[2]));
		}

		// add P dV term to rhs array
		rhs[bx](i, j, k, internalEnergy_index) += -Pgas * div_v;
	});
}

template <typename problem_t>
void HydroSystem<problem_t>::ConvertBorisVariables(amrex::MultiFab &consVar_mf, amrex::MultiFab const &rhoA_mf, const bool to_boris)
{
	auto consVar = consVar_mf.arrays();
	auto const &rhoA_arrs = rhoA_mf.const_arrays();

	amrex::ParallelFor(consVar_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		const double rhoA = rhoA_arrs[bx](i, j, k);
		if (rhoA == 0.0) {
			return; // nothing to convert; skipping avoids the rounding of rho * (m / rho)
		}
		const double rho = consVar[bx](i, j, k, density_index);
		double v_sq = 0.0;
		for (int n = x1Momentum_index; n <= x3Momentum_index; ++n) {
			// velocity from rho u (to_boris) or from (rho + rhoA) u
			const double v = consVar[bx](i, j, k, n) / (to_boris ? rho : (rho + rhoA));
			consVar[bx](i, j, k, n) = (to_boris ? (rho + rhoA) : rho) * v;
			v_sq += v * v;
		}
		consVar[bx](i, j, k, energy_index) += (to_boris ? 0.5 : -0.5) * rhoA * v_sq;
	});
}

template <typename problem_t>
void HydroSystem<problem_t>::ApplyBorisToSource(amrex::MultiFab &consVar_mf, amrex::MultiFab const &consOld_mf, amrex::MultiFab const &rhoA_mf)
{
	auto consVar = consVar_mf.arrays();
	auto const &consOld = consOld_mf.const_arrays();
	auto const &rhoA_arrs = rhoA_mf.const_arrays();

	amrex::ParallelFor(consVar_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
		const double rhoA = rhoA_arrs[bx](i, j, k);
		if (rhoA == 0.0) {
			return;
		}
		const double rho0 = consOld[bx](i, j, k, density_index);
		const double rho = consVar[bx](i, j, k, density_index);
		bool changed = (rho != rho0);
		for (int n = x1Momentum_index; n <= x3Momentum_index; ++n) {
			changed = changed || (consVar[bx](i, j, k, n) != consOld[bx](i, j, k, n));
		}
		if (!changed) {
			return;
		}
		double ke_src = 0.0; // kinetic energy of the momentum the source gave
		double ke_new = 0.0; // kinetic energy of the momentum with the extra inertia
		for (int n = x1Momentum_index; n <= x3Momentum_index; ++n) {
			const double m_src = consVar[bx](i, j, k, n);
			const double m0 = consOld[bx](i, j, k, n);
			const double m_new = rho * quokka::boris::SourceVelocity(m0 / rho0, rho0, rho, m_src - m0, rhoA);
			ke_src += 0.5 * m_src * m_src / rho;
			ke_new += 0.5 * m_new * m_new / rho;
			consVar[bx](i, j, k, n) = m_new;
		}
		consVar[bx](i, j, k, energy_index) += ke_new - ke_src;
	});
}

template <typename problem_t>
void HydroSystem<problem_t>::SyncDualEnergy(amrex::MultiFab &consVar_mf, amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> &faceVar_mf)
{
	// sync internal energy and total energy
	// this step must be done as an operator-split step after *each* RK stage

	auto consVar = consVar_mf.arrays();
	auto faceVar_x = faceVar_mf[0].const_arrays();
#if AMREX_SPACEDIM >= 2
	auto faceVar_y = faceVar_mf[1].const_arrays();
#if AMREX_SPACEDIM == 3
	auto faceVar_z = faceVar_mf[2].const_arrays();
#endif
#endif

	amrex::ParallelFor(consVar_mf, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) {
		amrex::Real const rho = consVar[bx](i, j, k, density_index);
		amrex::Real const px = consVar[bx](i, j, k, x1Momentum_index);
		amrex::Real const py = consVar[bx](i, j, k, x2Momentum_index);
		amrex::Real const pz = consVar[bx](i, j, k, x3Momentum_index);
		amrex::Real const Etot = consVar[bx](i, j, k, energy_index);
		amrex::Real const Eint_aux = consVar[bx](i, j, k, internalEnergy_index);

		// abort if density is negative (can't compute kinetic energy)
		if (rho <= 0.) {
			amrex::Abort("density is negative in SyncDualEnergy! abort!!");
		}

		// compute kinetic energy
		amrex::Real const Ekin = (px * px + py * py + pz * pz) / (2.0 * rho);

		// compute magnetic energy
		amrex::Real Emag = 0;
		if (Physics_Traits<problem_t>::is_mhd_enabled) { // cannot be 'if constexpr' due to CUDA limitation
			constexpr int mhd_idx = Physics_Indices<problem_t>::mhdFirstIndex;
			amrex::Real const Bx = 0.5 * (faceVar_x[bx](i, j, k, mhd_idx) + faceVar_x[bx](i + 1, j, k, mhd_idx));
#if AMREX_SPACEDIM >= 2
			amrex::Real const By = 0.5 * (faceVar_y[bx](i, j, k, mhd_idx) + faceVar_y[bx](i, j + 1, k, mhd_idx));
#endif
#if AMREX_SPACEDIM == 3
			amrex::Real const Bz = 0.5 * (faceVar_z[bx](i, j, k, mhd_idx) + faceVar_z[bx](i, j, k + 1, mhd_idx));
#endif
			Emag = 0.5 * (AMREX_D_TERM(Bx * Bx, +By * By, +Bz * Bz));
		}

		// compute internal energy from conserved vars
		amrex::Real const Eint_cons = Etot - Ekin - Emag;

		// Li et al. sync method
		if (isInternalEnergyReliable(Eint_cons, Etot)) {
			consVar[bx](i, j, k, internalEnergy_index) = Eint_cons;
		} else { // non-conservative sync
			consVar[bx](i, j, k, internalEnergy_index) = Eint_aux;
			consVar[bx](i, j, k, energy_index) = Eint_aux + Ekin + Emag;
		}
	});
}

template <typename problem_t, FluxDir DIR>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto computeViscosity(int /*i*/, int /*j*/, int /*k*/, quokka::Array4View<const amrex::Real, DIR> const & /*q*/)
    -> quokka::valarray<amrex::Real, 2> // {shear_viscosity, bulk_viscosity}
{
	static_assert(sizeof(problem_t) == 0, "computeViscosity must be specialized in the problem file when using ViscosityModel::problem_defined");
	return {0.0, 0.0};
}

template <typename problem_t>
template <RiemannSolver RIEMANN, FluxDir DIR>
void HydroSystem<problem_t>::ComputeFluxes(amrex::MultiFab &x1Flux_mf, amrex::MultiFab &x1FaceVel_mf, amrex::MultiFab const &x1LeftState_mf,
					   amrex::MultiFab const &x1RightState_mf, amrex::MultiFab const &x1LeftState_bfield_mf,
					   amrex::MultiFab const &x1RightState_bfield_mf, amrex::MultiFab const &primVar_mf, const amrex::Real K_visc,
					   amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx, const amrex::Real shearViscosity, const amrex::Real bulkViscosity,
					   amrex::MultiFab *x1FSpds_mf, amrex::MultiFab const *x1ConsVar_fc_mf, const int nghost_vel,
					   amrex::MultiFab const *rhoA_mf)
{

	// By convention, the interfaces are defined on the left edge of each
	// zone, i.e. xinterface_(i) is the solution to the Riemann problem at
	// the left edge of zone i.

	// Indexing note: There are (nx + 1) interfaces for nx zones.

	auto const &x1LeftState_in = x1LeftState_mf.const_arrays();
	auto const &x1RightState_in = x1RightState_mf.const_arrays();
	auto const &x1LeftState_bfield_in = x1LeftState_bfield_mf.const_arrays();
	auto const &x1RightState_bfield_in = x1RightState_bfield_mf.const_arrays();
	auto const &primVar_in = primVar_mf.const_arrays();
	auto x1Flux_in = x1Flux_mf.arrays();
	auto x1FaceVel_in = x1FaceVel_mf.arrays();

	amrex::MultiArray4<double> x1FSpds_in;
	amrex::MultiArray4<const double> x1ConsVar_fc_in;
	if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
		if (RIEMANN == RiemannSolver::HLLD || RIEMANN == RiemannSolver::LLF_MHD) {
			x1FSpds_in = (*x1FSpds_mf).arrays();
		}
		x1ConsVar_fc_in = (*x1ConsVar_fc_mf).const_arrays();
	}

	// extra inertia of the Boris correction (cell-centered, frozen during the time step)
	const bool use_boris = (rhoA_mf != nullptr);
	amrex::MultiArray4<const amrex::Real> rhoA_in;
	if (use_boris) {
		rhoA_in = rhoA_mf->const_arrays();
	}

	// Include ghost cells when computing face velocities
	amrex::IntVect ng{AMREX_D_DECL(nghost_vel, nghost_vel, nghost_vel)};
	amrex::ParallelFor(x1Flux_mf, ng, [=] AMREX_GPU_DEVICE(int bx, int i_in, int j_in, int k_in) {
		// first capture
		[[maybe_unused]] std::remove_cv_t<std::remove_reference_t<decltype(x1ConsVar_fc_in[bx])>> x1ConsVar_fc_ref{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			x1ConsVar_fc_ref = x1ConsVar_fc_in[bx];
		}
		[[maybe_unused]] std::remove_cv_t<std::remove_reference_t<decltype(x1FSpds_in[bx])>> x1FSpds_ref{};
		if (Physics_Traits<problem_t>::is_mhd_enabled) {
			x1FSpds_ref = x1FSpds_in[bx];
		}
		// dx/shearViscosity/bulkViscosity are only read inside `if constexpr` below; nvcc can't first-capture
		// a variable from inside constexpr-if, so touch them unconditionally here first
		[[maybe_unused]] auto const dx_captured = dx;
		[[maybe_unused]] amrex::Real const shearViscosity_captured = shearViscosity;
		[[maybe_unused]] amrex::Real const bulkViscosity_captured = bulkViscosity;

		quokka::Array4View<const amrex::Real, DIR> x1LeftState(x1LeftState_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> x1RightState(x1RightState_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> x1LeftState_bfield(x1LeftState_bfield_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> x1RightState_bfield(x1RightState_bfield_in[bx]);
		quokka::Array4View<const amrex::Real, DIR> q(primVar_in[bx]);
		quokka::Array4View<amrex::Real, DIR> x1Flux(x1Flux_in[bx]);
		quokka::Array4View<amrex::Real, DIR> x1FaceVel(x1FaceVel_in[bx]);

		auto [i, j, k] = quokka::reorderMultiIndex<DIR>(i_in, j_in, k_in);

		// Boris correction: each side of a face uses the extra inertia of its own cell
		double rhoA_L = 0.0;
		double rhoA_R = 0.0;
		if (use_boris) {
			quokka::Array4View<const amrex::Real, DIR> rhoA(rhoA_in[bx]);
			rhoA_L = rhoA(i - 1, j, k);
			rhoA_R = rhoA(i, j, k);
		}

		// gather left- and right- state variables

		const double rho_L = x1LeftState(i, j, k, primDensity_index);
		const double rho_R = x1RightState(i, j, k, primDensity_index);

		const double vx_L = x1LeftState(i, j, k, x1Velocity_index);
		const double vx_R = x1RightState(i, j, k, x1Velocity_index);

		const double vy_L = x1LeftState(i, j, k, x2Velocity_index);
		const double vy_R = x1RightState(i, j, k, x2Velocity_index);

		const double vz_L = x1LeftState(i, j, k, x3Velocity_index);
		const double vz_R = x1RightState(i, j, k, x3Velocity_index);

		const double ke_L = 0.5 * rho_L * (vx_L * vx_L + vy_L * vy_L + vz_L * vz_L);
		const double ke_R = 0.5 * rho_R * (vx_R * vx_R + vy_R * vy_R + vz_R * vz_R);

		// auxiliary Eint (rho * e)
		// this is evolved as a passive scalar by the Riemann solver
		double Eint_L = NAN;
		double Eint_R = NAN;

		double P_L = NAN;
		double P_R = NAN;

		double E_L = NAN;
		double E_R = NAN;

		double cs_L = NAN;
		double cs_R = NAN;

		double bx1 = 0.0;
		double by_L = 0.0;
		double bz_L = 0.0;
		double by_R = 0.0;
		double bz_R = 0.0;
		double magnetic_energy_L = 0.0;
		double magnetic_energy_R = 0.0;
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			quokka::Array4View<const amrex::Real, DIR> x1ConsVar_fc(x1ConsVar_fc_ref);
			bx1 = x1ConsVar_fc(i, j, k, Physics_Indices<problem_t>::mhdFirstIndex);
			by_L = x1LeftState_bfield(i, j, k, 0);
			bz_L = x1LeftState_bfield(i, j, k, 1);
			by_R = x1RightState_bfield(i, j, k, 0);
			bz_R = x1RightState_bfield(i, j, k, 1);
			magnetic_energy_L = 0.5 * (bx1 * bx1 + by_L * by_L + bz_L * bz_L);
			magnetic_energy_R = 0.5 * (bx1 * bx1 + by_R * by_R + bz_R * bz_R);
		}

		if constexpr (is_eos_isothermal()) {
			P_L = rho_L * (cs_iso_ * cs_iso_);
			P_R = rho_R * (cs_iso_ * cs_iso_);

			cs_L = cs_iso_;
			cs_R = cs_iso_;

			// total and auxiliary internal energy are not evolved under an isothermal EOS;
			// zero them here so the Riemann solvers never see NaN placeholders
			E_L = 0.0;
			E_R = 0.0;
			Eint_L = 0.0;
			Eint_R = 0.0;
		} else {
			if constexpr (reconstruct_eint) {
				// compute pressure from specific internal energy
				// (pressure_index is actually eint)
				const double eint_L = x1LeftState(i, j, k, pressure_index);
				const double eint_R = x1RightState(i, j, k, pressure_index);
				amrex::GpuArray<Real, nmscalars_> massScalars_L = RadSystem<problem_t>::ComputeMassScalars(x1LeftState, i, j, k);
				P_L = ::quokka::EOS<problem_t>::ComputePressure(rho_L, eint_L * rho_L, massScalars_L);
				amrex::GpuArray<Real, nmscalars_> massScalars_R = RadSystem<problem_t>::ComputeMassScalars(x1RightState, i, j, k);
				P_R = ::quokka::EOS<problem_t>::ComputePressure(rho_R, eint_R * rho_R, massScalars_R);

				// auxiliary Eint is actually (auxiliary) specific internal energy
				Eint_L = rho_L * x1LeftState(i, j, k, primEint_index);
				Eint_R = rho_R * x1RightState(i, j, k, primEint_index);
			} else {
				// pressure_index is actually pressure
				P_L = x1LeftState(i, j, k, pressure_index);
				P_R = x1RightState(i, j, k, pressure_index);

				// primEint_index is actually (rho * e)
				Eint_L = x1LeftState(i, j, k, primEint_index);
				Eint_R = x1RightState(i, j, k, primEint_index);
			}

			amrex::GpuArray<Real, nmscalars_> massScalars_L = RadSystem<problem_t>::ComputeMassScalars(x1LeftState, i, j, k);
			cs_L = ::quokka::EOS<problem_t>::ComputeSoundSpeed(rho_L, P_L, massScalars_L);
			E_L = ::quokka::EOS<problem_t>::ComputeEintFromPres(rho_L, P_L, massScalars_L) + ke_L + magnetic_energy_L;

			amrex::GpuArray<Real, nmscalars_> massScalars_R = RadSystem<problem_t>::ComputeMassScalars(x1RightState, i, j, k);
			cs_R = ::quokka::EOS<problem_t>::ComputeSoundSpeed(rho_R, P_R, massScalars_R);
			E_R = ::quokka::EOS<problem_t>::ComputeEintFromPres(rho_R, P_R, massScalars_R) + ke_R + magnetic_energy_R;
		}

		AMREX_ASSERT(cs_L > 0.0);
		AMREX_ASSERT(cs_R > 0.0);

		// assign normal component of velocity according to DIR

		int velN_index = x1Velocity_index;
		int velV_index = x2Velocity_index;
		int velW_index = x3Velocity_index;

		// grid spacing along normal/transverse directions, for the viscous stress below (3D only)
		[[maybe_unused]] amrex::Real dx_n = NAN;
		[[maybe_unused]] amrex::Real dx_v = NAN;
		[[maybe_unused]] amrex::Real dx_w = NAN;

		if constexpr (DIR == FluxDir::X1) {
			velN_index = x1Velocity_index;
			velV_index = x2Velocity_index;
			velW_index = x3Velocity_index;
			if constexpr (AMREX_SPACEDIM == 3) {
				dx_n = dx[0];
				dx_v = dx[1];
				dx_w = dx[2];
			}
		} else if constexpr (DIR == FluxDir::X2) {
#if (AMREX_SPACEDIM == 2)
			velN_index = x2Velocity_index;
			velV_index = x1Velocity_index;
			velW_index = x3Velocity_index; // unchanged in 2D
#endif
#if (AMREX_SPACEDIM == 3)
			velN_index = x2Velocity_index;
			velV_index = x3Velocity_index;
			velW_index = x1Velocity_index;
			dx_n = dx[1];
			dx_v = dx[2];
			dx_w = dx[0];
#endif
		} else if constexpr (DIR == FluxDir::X3) {
			velN_index = x3Velocity_index;
			velV_index = x1Velocity_index;
			velW_index = x2Velocity_index;
			if constexpr (AMREX_SPACEDIM == 3) {
				dx_n = dx[2];
				dx_v = dx[0];
				dx_w = dx[1];
			}
		}

		quokka::HydroState<nscalars_, nmscalars_> sL{};
		sL.rho = rho_L;
		sL.u = x1LeftState(i, j, k, velN_index);
		sL.v = x1LeftState(i, j, k, velV_index);
		sL.w = x1LeftState(i, j, k, velW_index);
		sL.P = P_L;
		sL.cs = cs_L;
		sL.E = E_L;
		sL.Eint = Eint_L;
		sL.by = by_L;
		sL.bz = bz_L;

		quokka::HydroState<nscalars_, nmscalars_> sR{};
		sR.rho = rho_R;
		sR.u = x1RightState(i, j, k, velN_index);
		sR.v = x1RightState(i, j, k, velV_index);
		sR.w = x1RightState(i, j, k, velW_index);
		sR.P = P_R;
		sR.cs = cs_R;
		sR.E = E_R;
		sR.Eint = Eint_R;
		sR.by = by_R;
		sR.bz = bz_R;

		// The remaining components are mass scalars and passive scalars, so just copy them from
		// x1LeftState and x1RightState into the (left, right) state vectors U_L and
		// U_R
		for (int n = 0; n < nscalars_; ++n) {
			sL.scalar[n] = x1LeftState(i, j, k, scalar0_index + n);
			sR.scalar[n] = x1RightState(i, j, k, scalar0_index + n);
			// also store mass scalars separately
			if (n < nmscalars_) {
				sL.massScalar[n] = x1LeftState(i, j, k, scalar0_index + n);
				sR.massScalar[n] = x1RightState(i, j, k, scalar0_index + n);
			}
		}

		// difference in normal velocity along normal axis
		const double du = q(i, j, k, velN_index) - q(i - 1, j, k, velN_index);

		// difference in transverse velocity
#if AMREX_SPACEDIM == 1
		const double dw = 0.;
#else
	  	amrex::Real dvl = std::min(q(i - 1, j + 1, k, velV_index) - q(i - 1, j, k, velV_index), q(i - 1, j, k, velV_index) - q(i - 1, j - 1, k, velV_index));
	  	amrex::Real dvr = std::min(q(i, j + 1, k, velV_index) - q(i, j, k, velV_index), q(i, j, k, velV_index) - q(i, j - 1, k, velV_index));
	  	double dw = std::min(dvl, dvr);
#endif
#if AMREX_SPACEDIM == 3
		amrex::Real dwl =
		    std::min(q(i - 1, j, k + 1, velW_index) - q(i - 1, j, k, velW_index), q(i - 1, j, k, velW_index) - q(i - 1, j, k - 1, velW_index));
		amrex::Real dwr = std::min(q(i, j, k + 1, velW_index) - q(i, j, k, velW_index), q(i, j, k, velW_index) - q(i, j, k - 1, velW_index));
		dw = std::min({dwl, dwr, dw});
#endif

		// solve the Riemann problem in canonical form (i.e., where the x-dir is the normal direction)
		quokka::valarray<double, nHydroScalars_> F_canonical{};

		if constexpr (RIEMANN == RiemannSolver::HLLC) {
			static_assert(!Physics_Traits<problem_t>::is_mhd_enabled, "Cannot use HLLC solver for MHD problems!");
			F_canonical = quokka::Riemann::HLLC<problem_t, nscalars_, nmscalars_, nHydroScalars_>(sL, sR, gamma_, du, dw);
		} else if constexpr (RIEMANN == RiemannSolver::LLF) {
			F_canonical = quokka::Riemann::LLF<problem_t, nscalars_, nmscalars_, nHydroScalars_>(sL, sR);
		} else if constexpr (RIEMANN == RiemannSolver::LLF_MHD) {
			quokka::Array4View<amrex::Real, DIR> x1FSpds(x1FSpds_ref);
			auto [F_canonical_tmp, fspd_m, fspd_p] =
			    quokka::Riemann::LLF_MHD<problem_t, nscalars_, nmscalars_, nHydroScalars_>(sL, sR, gamma_, bx1, rhoA_L, rhoA_R);
			F_canonical = F_canonical_tmp;
			x1FSpds(i, j, k, 0) = fspd_m;
			x1FSpds(i, j, k, 1) = fspd_p;
		} else if constexpr (RIEMANN == RiemannSolver::HLLD) {
			quokka::Array4View<amrex::Real, DIR> x1FSpds(x1FSpds_ref);
			auto [F_canonical_tmp, fspd_m, fspd_p] =
			    (rhoA_L > 0.0 || rhoA_R > 0.0)
				? quokka::Riemann::HLLD_Boris<problem_t, nscalars_, nmscalars_, nHydroScalars_>(sL, sR, gamma_, bx1, dw, rhoA_L, rhoA_R)
				: quokka::Riemann::HLLD<problem_t, nscalars_, nmscalars_, nHydroScalars_>(sL, sR, gamma_, bx1, dw);
			F_canonical = F_canonical_tmp;
			x1FSpds(i, j, k, 0) = fspd_m;
			x1FSpds(i, j, k, 1) = fspd_p;
		}

		// add artificial viscosity
		// following Colella & Woodward (1984), eq. (4.2)
		const double div_v = AMREX_D_TERM(du, +0.5 * (dvl + dvr), +0.5 * (dwl + dwr));
		const double viscosity = K_visc * std::max(-div_v, 0.);

		quokka::valarray<double, nHydroScalars_> U_L = {sL.rho, sL.rho * sL.u, sL.rho * sL.v, sL.rho * sL.w, sL.E, sL.Eint};
		quokka::valarray<double, nHydroScalars_> U_R = {sR.rho, sR.rho * sR.u, sR.rho * sR.v, sR.rho * sR.w, sR.E, sR.Eint};

		// conserve flux of mass scalars
		// based on Plewa and Muller 1999, A&A, 342, 179 (equations 8 and 12)
		amrex::Real fluxSum_U_L = 0;
		amrex::Real fluxSum_U_R = 0;

		for (int n = 0; n < nscalars_; ++n) {
			const int nstart = nHydroScalars_ - nscalars_;
			U_L[nstart + n] = sL.scalar[n];
			U_R[nstart + n] = sR.scalar[n];

			if (n < nmscalars_) {
				fluxSum_U_L += U_L[nstart + n];
				fluxSum_U_R += U_R[nstart + n];
			}
		}

		F_canonical = F_canonical + viscosity * (U_L - U_R);

		// physical shear/bulk viscosity, added the same way as the artificial viscosity above
		if constexpr (AMREX_SPACEDIM == 3 && Physics_Traits<problem_t>::viscosity_model != ViscosityModel::none) {
			amrex::Real localShearViscosity = shearViscosity;
			amrex::Real localBulkViscosity = bulkViscosity;
			if constexpr (Physics_Traits<problem_t>::viscosity_model == ViscosityModel::problem_defined) {
				const auto local_viscosity = computeViscosity<problem_t, DIR>(i, j, k, q);
				localShearViscosity = local_viscosity[0];
				localBulkViscosity = local_viscosity[1];
			}
			if (localShearViscosity != 0.0 || localBulkViscosity != 0.0) {
				const auto sigma = ComputeViscousFlux<DIR>(q, i, j, k, velN_index, velV_index, velW_index, dx_n, dx_v, dx_w,
									   localShearViscosity, localBulkViscosity);
				F_canonical[x1Momentum_index] -= sigma[0];
				F_canonical[x2Momentum_index] -= sigma[1];
				F_canonical[x3Momentum_index] -= sigma[2];
				F_canonical[energy_index] -= sigma[3]; // zeroed below if EOS is isothermal
			}
		}

		quokka::valarray<double, nHydroScalars_> F = F_canonical;

		// permute momentum components according to flux direction DIR
		F[velN_index] = F_canonical[x1Momentum_index];
		F[velV_index] = F_canonical[x2Momentum_index];
		F[velW_index] = F_canonical[x3Momentum_index];

		// set energy fluxes to zero if EOS is isothermal
		if constexpr (HydroSystem<problem_t>::is_eos_isothermal()) {
			F[energy_index] = 0;
			F[internalEnergy_index] = 0;
		}

		// compute face-centered normal velocity using HLL star state; matches Mignone21a eqn. (29), feeds
		// ComputeEMF_Quokka2026's face velocity.
		if constexpr (Physics_Traits<problem_t>::is_mhd_enabled) {
			quokka::Array4View<amrex::Real, DIR> x1FSpds(x1FSpds_ref);
			amrex::Real const fspd_m = x1FSpds(i, j, k, 0);
			amrex::Real const fspd_p = x1FSpds(i, j, k, 1);
			if (fspd_p + fspd_m > 0.0) {
				x1FaceVel(i, j, k) = (fspd_p * sL.u + fspd_m * sR.u) / (fspd_p + fspd_m);
			} else {
				x1FaceVel(i, j, k) = 0.5 * (sL.u + sR.u);
			}
		} else {
			// compute face-centered normal velocity
			double v_norm = 0.0;
			if (F[density_index] >= 0.) {
				if (rho_R > 0.) {
					v_norm = F[density_index] / rho_R;
				}
			} else {
				if (rho_L > 0.) {
					v_norm = F[density_index] / rho_L;
				}
			}
			x1FaceVel(i, j, k) = v_norm;
		}

		// use the same logic as above to scale and conserve specie fluxes
		if (F[density_index] >= 0.) {
			for (int n = 0; n < nmscalars_; ++n) {
				const int nstart = nHydroScalars_ - nscalars_;
				if (fluxSum_U_L > 0.) {
					F[nstart + n] = F[density_index] * U_L[nstart + n] / fluxSum_U_L;
				} else {
					F[nstart + n] = 0.;
				}
			}
		} else {
			for (int n = 0; n < nmscalars_; ++n) {
				const int nstart = nHydroScalars_ - nscalars_;
				if (fluxSum_U_R > 0.) {
					F[nstart + n] = F[density_index] * U_R[nstart + n] / fluxSum_U_R;
				} else {
					F[nstart + n] = 0.;
				}
			}
		}

		// copy all flux components to the flux array
		for (int nc = 0; nc < nHydroScalars_; ++nc) {
			AMREX_ASSERT(!std::isnan(F[nc])); // check flux is valid
			x1Flux(i, j, k, nc) = F[nc];
		}

		// calculate dust fluxes if enabled
		if constexpr (Physics_Traits<problem_t>::is_dust_enabled) {
			DustSystem<problem_t>::template ComputeDustFluxes<DIR>(x1Flux, x1LeftState, x1RightState, i, j, k);
		}
	});
}

template <typename problem_t>
template <FluxDir DIR>
AMREX_GPU_DEVICE auto HydroSystem<problem_t>::ComputeViscousFlux(quokka::Array4View<const amrex::Real, DIR> const &q, int i, int j, int k, int velN_index,
								 int velV_index, int velW_index, amrex::Real dx_n, amrex::Real dx_v, amrex::Real dx_w,
								 amrex::Real shearViscosity, amrex::Real bulkViscosity) -> quokka::valarray<amrex::Real, 4>
{
	static_assert(AMREX_SPACEDIM == 3 || dependent_false_v<problem_t>, "HydroSystem::ComputeViscousFlux currently only supports 3D.");

	// dq<comp>_d<dir> = derivative of q's <comp>-component along <dir>; n/v/w are the local orthonormal basis
	// normal-direction derivatives: one-sided difference across the face, between cells i-1 and i
	const amrex::Real dqn_dn = (q(i, j, k, velN_index) - q(i - 1, j, k, velN_index)) / dx_n;
	const amrex::Real dqv_dn = (q(i, j, k, velV_index) - q(i - 1, j, k, velV_index)) / dx_n;
	const amrex::Real dqw_dn = (q(i, j, k, velW_index) - q(i - 1, j, k, velW_index)) / dx_n;

	// transverse derivatives: averaged centered difference
	const amrex::Real dqv_dv =
	    0.25 / dx_v * ((q(i, j + 1, k, velV_index) - q(i, j - 1, k, velV_index)) + (q(i - 1, j + 1, k, velV_index) - q(i - 1, j - 1, k, velV_index)));
	const amrex::Real dqn_dv =
	    0.25 / dx_v * ((q(i, j + 1, k, velN_index) - q(i, j - 1, k, velN_index)) + (q(i - 1, j + 1, k, velN_index) - q(i - 1, j - 1, k, velN_index)));
	const amrex::Real dqw_dw =
	    0.25 / dx_w * ((q(i, j, k + 1, velW_index) - q(i, j, k - 1, velW_index)) + (q(i - 1, j, k + 1, velW_index) - q(i - 1, j, k - 1, velW_index)));
	const amrex::Real dqn_dw =
	    0.25 / dx_w * ((q(i, j, k + 1, velN_index) - q(i, j, k - 1, velN_index)) + (q(i - 1, j, k + 1, velN_index) - q(i - 1, j, k - 1, velN_index)));

	const amrex::Real div_q = dqn_dn + dqv_dv + dqw_dw;

	// sigma_ni = 2*nu_shear*S_ni + nu_bulk*div[q]*delta_ni, i in {n,v,w}: sigma's normal row, not the full tensor
	const amrex::Real sigma_nn = 2.0 * shearViscosity * dqn_dn + (bulkViscosity - (2.0 / 3.0) * shearViscosity) * div_q;
	const amrex::Real sigma_nv = shearViscosity * (dqv_dn + dqn_dv);
	const amrex::Real sigma_nw = shearViscosity * (dqw_dn + dqn_dw);

	// viscous heating dot[q,sigma] at the face; caller drops this for isothermal EOS
	const amrex::Real q_face_n = 0.5 * (q(i, j, k, velN_index) + q(i - 1, j, k, velN_index));
	const amrex::Real q_face_v = 0.5 * (q(i, j, k, velV_index) + q(i - 1, j, k, velV_index));
	const amrex::Real q_face_w = 0.5 * (q(i, j, k, velW_index) + q(i - 1, j, k, velW_index));
	const amrex::Real q_dot_sigma = q_face_n * sigma_nn + q_face_v * sigma_nv + q_face_w * sigma_nw;

	// sigma's remaining rows are computed by the other two DIR sweeps, not here
	return {sigma_nn, sigma_nv, sigma_nw, q_dot_sigma};
}

#endif // HYDRO_SYSTEM_HPP_
