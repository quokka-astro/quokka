// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef OPTIONAL_HPP_
#define OPTIONAL_HPP_
/// \file Optional.hpp
/// \brief Implements a minimal GPU-compatible optional class for EOS.hpp usage.

#include "AMReX_GpuQualifiers.H"
#include <utility>

namespace quokka
{

// Holds T directly: the EOS only stores trivially copyable mass-scalar arrays.
template <typename T> class optional
{
      private:
	T value_{};
	bool has_value_{false};

      public:
	AMREX_GPU_HOST_DEVICE constexpr optional() noexcept {}
	// NOLINTNEXTLINE(google-explicit-constructor,hicpp-explicit-conversions)
	AMREX_GPU_HOST_DEVICE constexpr optional(const T &value) : value_(value), has_value_(true) {}
	AMREX_GPU_HOST_DEVICE constexpr explicit operator bool() const noexcept { return has_value_; }
	AMREX_GPU_HOST_DEVICE constexpr auto operator*() const & noexcept -> const T & { return value_; }
};

} // namespace quokka

#endif // OPTIONAL_HPP_