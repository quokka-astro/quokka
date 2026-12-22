// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef FACEARRAYS_HPP_
#define FACEARRAYS_HPP_
#include "AMReX_Array4.H"
#include "AMReX_REAL.H"
#include <array>
#include <type_traits>
namespace quokka
{
// Loom kernels cannot index an array of Array4 or take its address, so kernels hold
// the face-centered fields only when MHD needs them.
struct NoFaceArrays {};
using FaceArrays4 = std::array<amrex::Array4<const amrex::Real>, AMREX_SPACEDIM>;
template <bool mhd> using FaceArrays = std::conditional_t<mhd, FaceArrays4, NoFaceArrays>;
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto facePtr(FaceArrays4 const &a) -> FaceArrays4 const * { return &a; }
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto facePtr(NoFaceArrays const & /*a*/) -> FaceArrays4 const * { return nullptr; }
} // namespace quokka
#endif
