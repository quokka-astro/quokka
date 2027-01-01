#ifndef TURBULENCE_GEN_AmreX_H
#define TURBULENCE_GEN_AmreX_H

#include "../../TurbGen.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "AMReX.H"
#include "AMReX_Arena.H"
#include "AMReX_Array.H"
#include "AMReX_Array4.H"
#include "AMReX_BCRec.H"
#include "AMReX_BLassert.H"
#include "AMReX_Box.H"
#include "AMReX_FArrayBox.H"
#include "AMReX_FabArray.H"
#include "AMReX_FabFactory.H"
#include "AMReX_Geometry.H"
#include "AMReX_GpuControl.H"
#include "AMReX_GpuDevice.H"
#include "AMReX_GpuQualifiers.H"
#include "AMReX_IntVect.H"
#include "AMReX_MultiFab.H"
#include "AMReX_MultiFabUtil.H"
#include "AMReX_ParallelDescriptor.H"
#include "AMReX_REAL.H"

class TurbGenEx : public TurbGen {
public:
  struct DrivingState {
    int step, seed;
    std::array<double, 3> factors{};
    std::vector<double> phases;
  };

private:
  struct EvolutionRecord {
    double time;
    std::array<double, 3> factors, dispersion;
  };
  std::vector<EvolutionRecord> pending_records;
  DrivingState backup;
  bool in_substep = false;
  bool has_backup = false;

  amrex::Gpu::DeviceVector<double> modes_gpu[3], aka_gpu[3],
      akb_gpu[3]; // Mode arrays,
  amrex::GpuArray<double *, 3> modes_pointers, aka_pointers, akb_pointers;
  amrex::Gpu::DeviceVector<double> ampl_gpu;
  amrex::Gpu::DeviceVector<double> ampl_factor_gpu;

  void initial_sync_to_gpu() {
    ampl_gpu.resize(ampl.size());
    ampl_factor_gpu.resize(3);

    for (int dim = 0; dim < 3; dim++) {
      modes_gpu[dim].resize(mode[dim].size());
      aka_gpu[dim].resize(aka[dim].size());
      akb_gpu[dim].resize(akb[dim].size());

      modes_pointers[dim] = modes_gpu[dim].data();
      aka_pointers[dim] = aka_gpu[dim].data();
      akb_pointers[dim] = akb_gpu[dim].data();

      amrex::Gpu::copy(amrex::Gpu::hostToDevice, mode[dim].begin(),
                       mode[dim].end(), modes_gpu[dim].begin());
    }

    sync_to_gpu();
  }

  void sync_to_gpu() {
    {
      amrex::Gpu::PinnedVector<double> pinnedAmpl(ampl.size());

      // pre-compute amplitude including normalisation factors ()
      for (int m = 0; m < nmodes; m++)
        pinnedAmpl[m] = 2.0 * sol_weight_norm * ampl[m];
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, pinnedAmpl.begin(),
                       pinnedAmpl.end(), ampl_gpu.begin());
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ampl_factor, ampl_factor + 3,
                     ampl_factor_gpu.begin());

    for (int dim = 0; dim < 3; dim++) {
      {
        amrex::Gpu::PinnedVector<double> pinnedAka(aka[dim].size());
        std::copy(aka[dim].begin(), aka[dim].end(), pinnedAka.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, pinnedAka.begin(),
                         pinnedAka.end(), aka_gpu[dim].begin());
      }
      {
        amrex::Gpu::PinnedVector<double> pinnedakb(akb[dim].size());
        std::copy(akb[dim].begin(), akb[dim].end(), pinnedakb.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, pinnedakb.begin(),
                         pinnedakb.end(), akb_gpu[dim].begin());
      }
    }
  } // sync_to_gpu

public:
  // Prevents overloaded methods from hiding base class methods of different
  // signature.
  using TurbGen::check_for_update;
  using TurbGen::get_turb_vector_unigrid;
  using TurbGen::init_driving;

  TurbGenEx() : TurbGen(amrex::ParallelDescriptor::MyProc()) {}

  bool write_to_evol_file(double time, const double factors[],
                          const double dispersion[]) override {
    if (!in_substep)
      return TurbGen::write_to_evol_file(time, factors, dispersion);

    // Buffer both Strang half-step records until the substep is accepted.
    EvolutionRecord record{time, {}, {}};
    std::copy_n(factors, ncmp, record.factors.begin());
    std::copy_n(dispersion, ncmp, record.dispersion.begin());
    pending_records.push_back(record);
    return true;
  }

  void save_state(DrivingState &state) const {
    state.step = step;
    state.seed = seed;
    std::copy_n(ampl_factor, ncmp, state.factors.begin());
    state.phases = OUphases;
  }

  // Compare values using the same parsing rules as init_driving.
  bool same_parameter(const std::string &key, const std::string &before,
                      const std::string &after) {
    if (before == after)
      return true;
    if (spect_form != 2 && (key == "angles_exp" || key == "power_law_exp"))
      return true;
    if (before.empty() || after.empty())
      return false;
    if (key == "length" || key == "ampl_factor") {
      std::array<double, 3> a{}, b{};
      split(before, a.data(), ',', key);
      split(after, b.data(), ',', key);
      return a == b;
    }
    if (key == "random_seed" || key == "spect_form" ||
        key == "nsteps_per_t_turb" || key == "ampl_auto_adjust")
      return parse_param<int>(before, key) == parse_param<int>(after, key);
    return parse_param<double>(before, key) == parse_param<double>(after, key);
  }

  void restore_state(const DrivingState &state) {
    if (state.phases.size() != OUphases.size()) {
      amrex::Abort("TurbGenEx: expected " + std::to_string(OUphases.size()) +
                   " OU phases, got " + std::to_string(state.phases.size()) +
                   ".");
    }
    step = state.step;
    seed = state.seed;
    std::copy_n(state.factors.begin(), ncmp, ampl_factor);
    OUphases = state.phases;
    get_decomposition_coeffs();
    sync_to_gpu();
  }

  void begin_substep() { in_substep = true; }

  void finish_substep(bool accepted) {
    if (accepted) {
      for (const auto &r : pending_records)
        TurbGen::write_to_evol_file(r.time, r.factors.data(),
                                    r.dispersion.data());
    } else if (has_backup) {
      restore_state(backup);
    }
    pending_records.clear();
    has_backup = false;
    in_substep = false;
  }

  int init_driving(const std::map<std::string, std::string> &params) override {
    TurbGen::init_driving(params);
    if (static_cast<int>(ndim) != AMREX_SPACEDIM) {
      amrex::Abort("TurbGenEx: requested ndim (" + std::to_string(ndim) +
                   ") does not match AMREX_SPACEDIM (" +
                   std::to_string(AMREX_SPACEDIM) + ").");
    }
    initial_sync_to_gpu();
    return 0;
  }

  bool is_update_available(const double time) override {
    return TurbGen::is_update_available(time);
  }

  bool check_for_update(const double time) override {
    return TurbGen::check_for_update(time);
  }

  bool check_for_update(const double time, const double v_turb[]) override {
    // ******************************************************
    // Update driving pattern based on input 'time'.
    // If it is 'time' to update the pattern, call OU noise update
    // and update the decomposition coefficients; otherwise, simply return.
    // ******************************************************
    // Back up the driving state before the first OU update in this substep.
    if (in_substep && !has_backup && is_update_available(time)) {
      save_state(backup);
      has_backup = true;
    }
    bool pattern_changed = TurbGen::check_for_update(time, v_turb);
    if (pattern_changed)
      sync_to_gpu();
    return pattern_changed;
  };

  void get_turb_vector_unigrid(
      amrex::FArrayBox &fab,
      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &cellSizes,
      amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const &probLo) {
    // ******************************************************
    // Compute physical turbulent vector field on a uniform grid. provided
    // Takes a FArrayBox which contains the index space of the uniform grid,
    // which should have a number of components equal to the dimension.
    // (Integer, not 1.5, 2.5) Also takes the physical sizes of cells on the
    // level. Returns into
    // ******************************************************

    const amrex::Box &box = fab.box();
    amrex::Array4<amrex::Real> fieldArray = fab.array();

    if (verbose > 1)
      TurbGen_printf(FuncSig(__func__) + "entering.\n");

    // pre-compute grid position geometry, and trigonometry, to speed-up loops
    // over modes below
    // Get axis to loop over.
    amrex::Box xSpace(amrex::IntVect(AMREX_D_DECL(box.smallEnd()[0], 0, 0)),
                      amrex::IntVect(AMREX_D_DECL(box.bigEnd()[0], 0, 0)));
    amrex::Box ySpace(amrex::IntVect(AMREX_D_DECL(0, box.smallEnd()[1], 0)),
                      amrex::IntVect(AMREX_D_DECL(0, box.bigEnd()[1], 0)));
    amrex::Box zSpace(amrex::IntVect(AMREX_D_DECL(0, 0, box.smallEnd()[2])),
                      amrex::IntVect(AMREX_D_DECL(0, 0, box.bigEnd()[2])));

    // Along each axis there is a sin and cos component for each mode.
    int comps = nmodes * 2;

    amrex::FArrayBox xPrecompFab(xSpace, comps, amrex::The_Async_Arena());
    amrex::FArrayBox yPrecompFab(ySpace, comps, amrex::The_Async_Arena());
    amrex::FArrayBox zPrecompFab(zSpace, comps, amrex::The_Async_Arena());

    auto xPrecomp = xPrecompFab.array();
    auto yPrecomp = yPrecompFab.array();
    auto zPrecomp = zPrecompFab.array();

    // Loops over the 2D space of x and modes. Fills Array4 which has no y,z
    // size hence effectively a 2d array of x - modes The
    // "modes_pointers=this->modes_pointers,nmodes=this->nmodes" prevents
    // capture of class
    amrex::ParallelFor(
        xSpace, nmodes,
        [=, modesPointers = this->modes_pointers,
         nmodes = this->nmodes] AMREX_GPU_DEVICE(int i, int j, int k, int m) {
          const int SIN_INDEX = m;
          const int COS_INDEX = m + nmodes;
          const amrex::Real x = probLo[X] + (i + 0.5) * cellSizes[X];

          xPrecomp(i, j, k, SIN_INDEX) = sin(modesPointers[X][m] * x);
          xPrecomp(i, j, k, COS_INDEX) = cos(modesPointers[X][m] * x);
        });

    amrex::ParallelFor(
        ySpace, nmodes,
        [=, modesPointers = this->modes_pointers,
         nmodes = this->nmodes] AMREX_GPU_DEVICE(int i, int j, int k, int m) {
          const int SIN_INDEX = m;
          const int COS_INDEX = m + nmodes;
          if (AMREX_SPACEDIM > 1) {
            const amrex::Real y = probLo[Y] + (j + 0.5) * cellSizes[Y];
            yPrecomp(i, j, k, SIN_INDEX) = sin(modesPointers[Y][m] * y);
            yPrecomp(i, j, k, COS_INDEX) = cos(modesPointers[Y][m] * y);
          } else {
            yPrecomp(i, j, k, SIN_INDEX) = 0.0;
            yPrecomp(i, j, k, COS_INDEX) = 1.0;
          }
        });

    amrex::ParallelFor(
        zSpace, nmodes,
        [=, modesPointers = this->modes_pointers,
         nmodes = this->nmodes] AMREX_GPU_DEVICE(int i, int j, int k, int m) {
          const int SIN_INDEX = m;
          const int COS_INDEX = m + nmodes;
          if (AMREX_SPACEDIM > 2) {
            const amrex::Real z = probLo[Z] + (k + 0.5) * cellSizes[Z];
            zPrecomp(i, j, k, SIN_INDEX) = sin(modesPointers[Z][m] * z);
            zPrecomp(i, j, k, COS_INDEX) = cos(modesPointers[Z][m] * z);
          } else {
            zPrecomp(i, j, k, SIN_INDEX) = 0.0;
            zPrecomp(i, j, k, COS_INDEX) = 1.0;
          }
        });

    // Get pointers to pass to parallelFor (Necessary for GPU)
    double *ampl_factorGPU_prt = ampl_factor_gpu.data();
    double *ampGPU_prt = ampl_gpu.data();

    // Calculate forcing field for every point on the uniform grid using the
    // precomputed information.
    amrex::ParallelFor(
        box,
        [=, akaPointers = this->aka_pointers, akbPointers = this->akb_pointers,
         modesPointers = this->modes_pointers,
         nmodes = this->nmodes] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          amrex::Real real, imag;

          amrex::Real v[3];

          v[X] = 0.0;
          v[Y] = 0.0;
          v[Z] = 0.0;
          // loop over modes
          for (int m = 0; m < nmodes; m++) {

            const int SIN_INDEX = m;
            const int COS_INDEX = m + nmodes;

            // these are the real and imaginary parts, respectively, of
            //  e^{ i \vec{k} \cdot \vec{x} } = cos(kx*x + ky*y + kz*z) + i
            //  sin(kx*x + ky*y + kz*z)

            real =
                (xPrecomp(i, 0, 0, COS_INDEX) * yPrecomp(0, j, 0, COS_INDEX) -
                 xPrecomp(i, 0, 0, SIN_INDEX) * yPrecomp(0, j, 0, SIN_INDEX)) *
                    zPrecomp(0, 0, k, COS_INDEX) -
                (xPrecomp(i, 0, 0, SIN_INDEX) * yPrecomp(0, j, 0, COS_INDEX) +
                 xPrecomp(i, 0, 0, COS_INDEX) * yPrecomp(0, j, 0, SIN_INDEX)) *
                    zPrecomp(0, 0, k, SIN_INDEX);

            imag =
                (yPrecomp(0, j, 0, COS_INDEX) * zPrecomp(0, 0, k, SIN_INDEX) +
                 yPrecomp(0, j, 0, SIN_INDEX) * zPrecomp(0, 0, k, COS_INDEX)) *
                    xPrecomp(i, 0, 0, COS_INDEX) +
                (yPrecomp(0, j, 0, COS_INDEX) * zPrecomp(0, 0, k, COS_INDEX) -
                 yPrecomp(0, j, 0, SIN_INDEX) * zPrecomp(0, 0, k, SIN_INDEX)) *
                    xPrecomp(i, 0, 0, SIN_INDEX);

            // accumulate total v as sum over modes
            v[X] += ampGPU_prt[m] *
                    (akaPointers[X][m] * real - akbPointers[X][m] * imag);
            if constexpr (AMREX_SPACEDIM > 1)
              v[Y] += ampGPU_prt[m] *
                      (akaPointers[Y][m] * real - akbPointers[Y][m] * imag);
            if constexpr (AMREX_SPACEDIM > 2)
              v[Z] += ampGPU_prt[m] *
                      (akaPointers[Z][m] * real - akbPointers[Z][m] * imag);
          }
          // copy into return grid
          fieldArray(i, j, k, 0) = v[X] * ampl_factorGPU_prt[X];
          if constexpr (AMREX_SPACEDIM > 1)
            fieldArray(i, j, k, 1) = v[Y] * ampl_factorGPU_prt[Y];
          if constexpr (AMREX_SPACEDIM > 2)
            fieldArray(i, j, k, 2) = v[Z] * ampl_factorGPU_prt[Z];
        });
  } // get_turb_vector_unigrid (AMReX overload)
};

#endif // TURBULENCE_GEN_AmreX_H *NOT* defined
