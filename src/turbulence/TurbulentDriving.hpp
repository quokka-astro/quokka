// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef TURBULENTDRIVING_HPP
#define TURBULENTDRIVING_HPP

#include "AMReX.H"
#include "AMReX_AmrParticles.H"
#include "AMReX_Arena.H"
#include "AMReX_Array.H"
#include "AMReX_Array4.H"
#include "AMReX_BCRec.H"
#include "AMReX_BLassert.H"
#include "AMReX_Box.H"
#include "AMReX_Extension.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_FabArray.H"
#include "AMReX_FabFactory.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuContainers.H"
#include "AMReX_GpuControl.H"
#include "AMReX_GpuDevice.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_IntVect.H"
#include "AMReX_MultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_ParmParse.H"
#include "AMReX_PlotFileUtil.H"
#include "AMReX_Print.H"
#include "AMReX_REAL.H"
#include "AMReX_SPACE.H"
#include "AMReX_iMultiFab.H"

#include "TurbGenEx.h"
#include "hydro/hydro_system.hpp"
#include "math/FastMath.hpp"
#include "radiation/radiation_system.hpp"
#include "util/fundamental_constants.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace quokka::turbulence
{
/// Mean velocity and velocity dispersion of the computational domain.
struct VelocityMoments {
	amrex::GpuArray<amrex::Real, 3> mean;		   ///< mass-weighted mean velocity, per component
	amrex::GpuArray<amrex::Real, 3> dispersion;	   ///< mass-weighted velocity dispersion, per component
	amrex::GpuArray<amrex::Real, 3> volume_mean;	   ///< volume-weighted mean velocity, per component
	amrex::GpuArray<amrex::Real, 3> volume_dispersion; ///< volume-weighted velocity dispersion, per component
};

/// Weighting of the velocity dispersion passed to TurbGen for automatic amplitude adjustment.
enum class DispersionWeighting { volume, mass };

/// Compute the mass- and volume-weighted mean velocity and velocity dispersion over the domain.
/// Assumes all cells in `state` have equal volume (a single AMR level).
template <typename problem_t> auto calculate_dispersion(amrex::MultiFab &state) -> VelocityMoments;

/// Domain totals of density and density-weighted forcing, used to correct the forcing's own mean bias.
struct ForcingTotals {
	amrex::Real total_density;					///< sum of rho over the domain
	amrex::GpuArray<amrex::Real, 3> total_density_weighted_forcing; ///< sum of w*a_turb, per component (w = rho, or rho^2/(rho+rhoA) with Boris)
};

template <typename problem_t> class turbulentDriving
{
      private:
	TurbGenEx tg;
	bool updated_forcing_pattern = false;
	amrex::GpuArray<amrex::Real, 3> velocity_dispersion = {-1.0, -1.0, -1.0};
	bool remove_mean_flow = false;
	DispersionWeighting dispersion_weighting = DispersionWeighting::volume;
	amrex::GpuArray<amrex::Real, 3> accumulated_forcing_bias = {0.0, 0.0, 0.0};

	amrex::GpuArray<amrex::Real, 3> saved_forcing_bias{};

	// the forcing pattern is exactly zero-mean by construction, but the momentum source applied
	// is density-weighted, so a net mean flow can still build up if the forcing correlates with
	// density over time; this stays small for weakly compressible turbulence, but can grow to a
	// large fraction of the dispersion for strongly compressible turbulence
	static constexpr amrex::Real mean_flow_to_dispersion_threshold = 0.1;

	void update(const amrex::Real &time, amrex::MultiFab &state)
	{
		updated_forcing_pattern = tg.is_update_available(time);

		if (updated_forcing_pattern) {
			const VelocityMoments velocity_moments = quokka::turbulence::calculate_dispersion<problem_t>(state);
			// the auto-adjusted amplitude drives this dispersion towards target_vdisp. The default is the
			// volume-weighted second moment, as in TurbGen's FLASH reference implementation and the
			// classical density-PDF literature, because the mass-weighted dispersion is biased low in
			// supersonic turbulence (dense post-shock gas is slow), which overdrives the flow. FLASH
			// subtracts the mass-weighted mean, sqrt(<v^2>_V - <v>_M^2); here the volume-weighted mean
			// is subtracted instead, so the dispersion is Galilean invariant when a bulk flow is present
			// (remove_mean_flow = 0). The two agree when the mean flow is removed, as FLASH always does.
			velocity_dispersion =
			    (dispersion_weighting == DispersionWeighting::volume) ? velocity_moments.volume_dispersion : velocity_moments.dispersion;
			tg.check_for_update(time, velocity_dispersion.data());

			const amrex::Real forcing_bias_magnitude =
			    std::sqrt(accumulated_forcing_bias[0] * accumulated_forcing_bias[0] + accumulated_forcing_bias[1] * accumulated_forcing_bias[1] +
				      accumulated_forcing_bias[2] * accumulated_forcing_bias[2]);
			const amrex::Real dispersion_magnitude =
			    std::sqrt(velocity_dispersion[0] * velocity_dispersion[0] + velocity_dispersion[1] * velocity_dispersion[1] +
				      velocity_dispersion[2] * velocity_dispersion[2]);

			if (forcing_bias_magnitude > mean_flow_to_dispersion_threshold * dispersion_magnitude) {
				const std::string msg =
				    std::format("TurbulentDriving: accumulated forcing bias ({:.3e}) exceeds {:.0f}% of the velocity dispersion "
						"({:.3e}) at time {:.3e}; the density-weighted forcing has injected a net bulk flow.",
						forcing_bias_magnitude, mean_flow_to_dispersion_threshold * 100.0, dispersion_magnitude, time);
				if (remove_mean_flow) {
					amrex::Abort(("[FATAL] " + msg).c_str());
				} else {
					amrex::Print()
					    << "[WARNING] " << msg << " Enable turbulence.remove_mean_flow for this to be automatically corrected.\n";
				}
			}
		}
	}

      public:
	turbulentDriving() = default;
	explicit turbulentDriving(const std::map<std::string, std::string> &turb_params, bool remove_mean_flow_in,
				  DispersionWeighting dispersion_weighting_in = DispersionWeighting::volume)
	    : remove_mean_flow(remove_mean_flow_in), dispersion_weighting(dispersion_weighting_in)
	{
		tg.init_driving(turb_params);
	}

	void beginSubstep()
	{
		// The forcing bias can change even without an OU update.
		saved_forcing_bias = accumulated_forcing_bias;
		tg.begin_substep();
	}

	void finishSubstep(bool accepted)
	{
		tg.finish_substep(accepted);
		if (!accepted) {
			accumulated_forcing_bias = saved_forcing_bias;
		}
	}

	[[nodiscard]] auto checkpointState(std::map<std::string, std::string> const &params) const -> YAML::Node
	{
		TurbGenEx::DrivingState state;
		tg.save_state(state);
		YAML::Node node;
		node["parameters"] = params;
		node["remove_mean_flow"] = remove_mean_flow;
		node["volume_weighted"] = dispersion_weighting == DispersionWeighting::volume;
		node["step"] = state.step;
		node["seed"] = state.seed;
		node["ampl_factor"] = state.factors;
		node["phases"] = state.phases;
		for (int d = 0; d < 3; ++d) {
			node["forcing_bias"].push_back(accumulated_forcing_bias[d]);
		}
		return node;
	}

	void restoreCheckpointState(YAML::Node const &node, std::map<std::string, std::string> const &params)
	{
		// The input parameters determine the Fourier modes and the OU time scale.
		auto const saved = node["parameters"];
		for (auto const &[key, value] : params) {
			auto const previous = saved[key].as<std::string>();
			if (tg.same_parameter(key, previous, value)) {
				continue;
			}
			if (key == "ampl_auto_adjust") {
				amrex::Print() << "WARNING: turbulence.ampl_auto_adjust changed. Using the current setting.\n";
			} else if (key == "ampl_factor") {
				amrex::Print() << "WARNING: turbulence.ampl_factor changed. Keeping the checkpoint amplitudes.\n";
			} else {
				amrex::Abort(std::format("Incompatible turbulence.{} (checkpoint {}, input {}).", key, previous, value));
			}
		}
		if (node["volume_weighted"].as<bool>() != (dispersion_weighting == DispersionWeighting::volume)) {
			amrex::Print() << "WARNING: turbulence.vdisp_weighting changed. Using the current weighting for future updates.\n";
		}
		TurbGenEx::DrivingState state;
		state.step = node["step"].as<int>();
		state.seed = node["seed"].as<int>();
		state.factors = node["ampl_factor"].as<std::array<double, 3>>();
		state.phases = node["phases"].as<std::vector<double>>();
		tg.restore_state(state);
		if (node["remove_mean_flow"].as<bool>() != remove_mean_flow) {
			amrex::Print() << "WARNING: turbulence.remove_mean_flow changed. Resetting the accumulated forcing bias.\n";
			accumulated_forcing_bias = {};
		} else {
			auto const bias = node["forcing_bias"].as<std::array<amrex::Real, 3>>();
			std::copy(bias.begin(), bias.end(), accumulated_forcing_bias.data());
		}
	}

	/// rhoA (optional): the Boris extra inertia of each cell. The Boris correction rescales the momentum a source gives a
	/// cell by rho / (rho + rhoA), so the gas gets the impulse (rho^2 / (rho + rhoA)) a dt. The mean acceleration removed
	/// by remove_mean_flow, and the bias reported, are weighted by that factor so that the gas momentum stays unbiased.
	auto applyDriving(amrex::MultiFab &state, const amrex::Real time, const amrex::Real dt_in,
			  amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &cellSizes, amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &probLo,
			  amrex::MultiFab const *rhoA = nullptr) -> bool
	{
		update(time, state);
		const amrex::Real dt = dt_in;

		amrex::MultiFab forcing(state.boxArray(), state.DistributionMap(), AMREX_SPACEDIM, 0);

		// domain totals needed to remove the net mean flow the forcing would otherwise inject
		amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum> reduce_op;
		amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> reduce_data(reduce_op);
		const bool use_boris = (rhoA != nullptr);

		for (amrex::MFIter mf(state); mf.isValid(); ++mf) {
			const amrex::Box &bx = mf.validbox();
			auto const &data = state.array(mf);

			amrex::FArrayBox &axFab = forcing[mf];
			tg.get_turb_vector_unigrid(axFab, cellSizes, probLo);
			auto const &ax = forcing.const_array(mf);
			auto const rhoA_arr = use_boris ? rhoA->const_array(mf) : amrex::Array4<const amrex::Real>{};

			reduce_op.eval(
			    bx, reduce_data,
			    [=] AMREX_GPU_DEVICE(int i, int j, int k) -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real> {
				    const amrex::Real rho = data(i, j, k, HydroSystem<problem_t>::density_index);
				    // weight of the impulse the gas actually gets (rho without the Boris correction)
				    const amrex::Real w = use_boris ? rho * rho / (rho + rhoA_arr(i, j, k)) : rho;

				    return {rho, w, w * ax(i, j, k, 0), (AMREX_SPACEDIM > 1) ? w * ax(i, j, k, 1) : 0.0,
					    (AMREX_SPACEDIM > 2) ? w * ax(i, j, k, 2) : 0.0};
			    });
		}

		const auto [sum_rho, sum_w, sum_wax, sum_way, sum_waz] = reduce_data.value();

		amrex::GpuArray<amrex::Real, 5> volume_summed_quantities = {sum_rho, sum_w, sum_wax, sum_way, sum_waz};
		amrex::ParallelDescriptor::ReduceRealSum(volume_summed_quantities.data(), 5);

		const ForcingTotals forcing_totals{
		    .total_density = volume_summed_quantities[0],
		    .total_density_weighted_forcing = {volume_summed_quantities[2], volume_summed_quantities[3], volume_summed_quantities[4]}};
		const amrex::Real total_weight = volume_summed_quantities[1];

		// mean velocity this step's forcing gives the gas (its momentum over the total mass)
		const amrex::GpuArray<amrex::Real, 3> forcing_bias_increment = {
		    dt * forcing_totals.total_density_weighted_forcing[0] / forcing_totals.total_density,
		    dt * forcing_totals.total_density_weighted_forcing[1] / forcing_totals.total_density,
		    dt * forcing_totals.total_density_weighted_forcing[2] / forcing_totals.total_density,
		};

		// uniform velocity kick whose weighted impulse cancels the forcing's; subtracting it keeps the
		// forcing's own contribution to the gas momentum at zero every step, without touching any
		// pre-existing bulk motion from other sources (initial conditions, gravity, feedback).
		// Without the Boris correction the weight is rho, and this is forcing_bias_increment.
		amrex::GpuArray<amrex::Real, 3> mean_correction = {0.0, 0.0, 0.0};
		if (remove_mean_flow) {
			for (int m = 0; m < 3; ++m) {
				mean_correction[m] = dt * forcing_totals.total_density_weighted_forcing[m] / total_weight;
			}
		}

		// residual mean gas velocity left uncorrected this step; zero (to rounding) when remove_mean_flow
		// is enabled, so a nonzero residual there signals the correction itself has broken
		for (int m = 0; m < 3; ++m) {
			accumulated_forcing_bias[m] += forcing_bias_increment[m] - mean_correction[m] * (total_weight / forcing_totals.total_density);
		}

		for (amrex::MFIter mf(state); mf.isValid(); ++mf) {
			const amrex::Box &bx = mf.validbox();
			auto const &data = state.array(mf);
			auto const &ax = forcing.const_array(mf);

			amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				const amrex::Real rho = data(i, j, k, HydroSystem<problem_t>::density_index);

				amrex::Real dE = 0;

				for (int m = 0; m < AMREX_SPACEDIM; m++) {
					const amrex::Real vel = data(i, j, k, HydroSystem<problem_t>::x1Momentum_index + m) / rho;
					const amrex::Real dMom = (ax(i, j, k, m) * dt - mean_correction[m]) * rho;

					data(i, j, k, HydroSystem<problem_t>::x1Momentum_index + m) += dMom;
					dE += vel * dMom + dMom * dMom / (2 * rho);
				}

				data(i, j, k, HydroSystem<problem_t>::energy_index) += dE;
			});
		}

		amrex::Gpu::streamSynchronize();
		return updated_forcing_pattern;
	}
};

// Function to calculate the mass- and volume-weighted mean velocity and velocity dispersion in the computational domain
template <typename problem_t> auto calculate_dispersion(amrex::MultiFab &state) -> VelocityMoments
{
	// sums of: rho, p, p*v (mass-weighted moments); 1, v, v*v (volume-weighted moments)
	amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
			 amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
			 amrex::ReduceOpSum, amrex::ReduceOpSum>
	    reduce_op;
	amrex::ReduceData<amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real, amrex::Real,
			  amrex::Real, amrex::Real, amrex::Real, amrex::Real>
	    reduce_data(reduce_op);
	using ReduceTuple = typename decltype(reduce_data)::Type;

	for (amrex::MFIter mfi(state); mfi.isValid(); ++mfi) {
		const amrex::Box &bx = mfi.validbox();
		auto const &data = state.const_array(mfi);

		reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> ReduceTuple {
			const amrex::Real rho = data(i, j, k, HydroSystem<problem_t>::density_index);
			const amrex::Real px = data(i, j, k, HydroSystem<problem_t>::x1Momentum_index);
			const amrex::Real py = data(i, j, k, HydroSystem<problem_t>::x2Momentum_index);
			const amrex::Real pz = data(i, j, k, HydroSystem<problem_t>::x3Momentum_index);

			const amrex::Real vx = px / rho;
			const amrex::Real vy = py / rho;
			const amrex::Real vz = pz / rho;

			return {rho, px, py, pz, px * vx, py * vy, pz * vz, 1.0, vx, vy, vz, vx * vx, vy * vy, vz * vz};
		});
	}

	ReduceTuple const sums = reduce_data.value();
	constexpr int n_reduce = 14;
	amrex::GpuArray<amrex::Real, n_reduce> reduce_vec = {amrex::get<0>(sums),  amrex::get<1>(sums), amrex::get<2>(sums),  amrex::get<3>(sums),
							     amrex::get<4>(sums),  amrex::get<5>(sums), amrex::get<6>(sums),  amrex::get<7>(sums),
							     amrex::get<8>(sums),  amrex::get<9>(sums), amrex::get<10>(sums), amrex::get<11>(sums),
							     amrex::get<12>(sums), amrex::get<13>(sums)};
	amrex::ParallelDescriptor::ReduceRealSum(reduce_vec.data(), n_reduce);

	const amrex::Real total_rho = reduce_vec[0];
	const amrex::Real n_cells = reduce_vec[7];

	VelocityMoments moments{};
	for (int d = 0; d < 3; ++d) {
		// Compute dispersion using the identity: Var(X) = E[X^2] - (E[X])^2
		const amrex::Real v_avg_mass = reduce_vec[1 + d] / total_rho;
		const amrex::Real v2_avg_mass = reduce_vec[4 + d] / total_rho;
		const amrex::Real v_avg_vol = reduce_vec[8 + d] / n_cells;
		const amrex::Real v2_avg_vol = reduce_vec[11 + d] / n_cells;

		moments.mean[d] = v_avg_mass;
		moments.dispersion[d] = std::sqrt(std::max(0.0, v2_avg_mass - v_avg_mass * v_avg_mass));
		moments.volume_mean[d] = v_avg_vol;
		moments.volume_dispersion[d] = std::sqrt(std::max(0.0, v2_avg_vol - v_avg_vol * v_avg_vol));
	}
	return moments;
}
} // namespace quokka::turbulence

#endif // TURBULENTDRIVING_HPP
