// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef DUSTSTATE_HPP_ // NOLINT
#define DUSTSTATE_HPP_

#include "AMReX_Array.H"
#include "util/valarray.hpp"

namespace quokka
{
struct DustState {
	double rho = 0;		  // density
	double u = 0;		  // normal velocity component
	double v = 0;		  // transverse velocity component
	double w = 0;		  // 2nd transverse velocity component
	double numberDensity = 0; // grain number density (GSD only)
};

} // namespace quokka

#endif // DUSTSTATE_HPP_
