// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef AGB_RETURNS_HPP_
#define AGB_RETURNS_HPP_

/// \file agb_returns.hpp
/// \brief Host-side AGB returns of a coeval population from the solar-metallicity Karakas & Lugaro (2016) models.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <iterator>
#include <locale>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "util/time_units.hpp"

namespace quokka::agb
{

struct Ejecta {
	double mass = 0.;
	std::vector<double> isotopes;
};

struct Model {
	double initialMass; // solar masses
	double lifetime;    // seconds
	Ejecta ejecta;	    // solar masses per star, in the requested isotope order
};

namespace detail
{
// Integral of m^(-1-p) over [m, m+width]. Retain the width even when m+width rounds to m.
inline auto powerIntegral(double m, double width, double p) -> double { return -std::pow(m, -p) * std::expm1(-p * std::log1p(width / m)) / p; }

// Interpolate log lifetime in log mass and gross ejecta in mass. Integrate the two weights
// once for all isotopes. Only stars with lifetimes in (begin, end] contribute.
inline void addBin(Model const &low, Model const &high, double begin, double end, Ejecta &out)
{
	const double first = std::max(begin, high.lifetime);
	const double last = std::min(end, low.lifetime);
	if (first >= last) {
		return;
	}
	const double dm = high.initialMass - low.initialMass;
	// m(t) is proportional to t^(-beta). Compute small mass differences directly,
	// including the gaps to both bin edges, to retain precision for short steps.
	const double beta = std::log(high.initialMass / low.initialMass) / std::log(low.lifetime / high.lifetime);
	const double lowerGap = low.initialMass * std::expm1(beta * std::log1p((low.lifetime - last) / last));
	const double upperGap = -high.initialMass * std::expm1(-beta * std::log1p((first - high.lifetime) / high.lifetime));
	const double m = low.initialMass + lowerGap;
	const double width = m * std::expm1(beta * std::log1p((last - first) / first));

	// Kroupa (2001), continuous at 0.5 solar masses, normalized to the entire birth mass over [0.1,100].
	static const double formed = (std::pow(0.5, 0.7) - std::pow(0.1, 0.7)) / 0.7 + 0.5 * powerIntegral(0.5, 99.5, 0.3);
	const double number = powerIntegral(m, width, 1.3);
	// The IMF-weighted mean lies between m and m+width. Expand its offset for short steps to avoid cancellation.
	const double offset =
	    width < 1.e-4 * m ? width * (0.5 - (2.3 / 12.) * (width / m) * (1. - 0.5 * width / m)) : powerIntegral(m, width, 0.3) / number - m;
	const double scale = 0.5 * number / formed;
	const double left = scale * (upperGap + (width - offset)) / dm;
	const double right = scale * (lowerGap + offset) / dm;
	out.mass += left * low.ejecta.mass + right * high.ejecta.mass;
	for (std::size_t i = 0; i < out.isotopes.size(); ++i) {
		out.isotopes[i] += left * low.ejecta.isotopes[i] + right * high.ejecta.isotopes[i];
	}
}

// FNV-1a guards against accidentally reading a different model revision.
// The offline generator checks the full SHA-256 digest before writing the extract.
inline auto readExtract(std::string const &path, std::string &text) -> std::string
{
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return std::format("Cannot open K16 extract '{}'", path);
	}
	text.resize(41183, '\0');
	if (!file.read(text.data(), static_cast<std::streamsize>(text.size())) || file.peek() != std::char_traits<char>::eof() || file.bad()) {
		return "Incorrect K16 extract size or read error";
	}
	std::uint64_t hash = 0xcbf29ce484222325ULL;
	for (const char c : text) {
		hash = (hash ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
	}
	if (hash != 0x5eac449b0f393794ULL) {
		return "K16_Z014_v2 extract checksum mismatch";
	}
	return {};
}

inline constexpr std::size_t species_count = 296;

inline auto selectColumns(std::vector<std::string> const &species, std::vector<std::string> const &names, std::vector<std::size_t> &columns) -> std::string
{
	for (auto name : names) {
		std::ranges::transform(name, name.begin(), [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; });
		const auto it = std::ranges::find(species, name);
		if (it == species.end()) {
			return std::format("Unknown K16 isotope '{}'", name);
		}
		const auto index = static_cast<std::size_t>(it - species.begin());
		if (std::ranges::find(columns, index) != columns.end()) {
			return std::format("Duplicate K16 isotope '{}'", name);
		}
		columns.push_back(index);
	}
	return {};
}

// Integrate models in increasing initial mass and decreasing lifetime order.
inline auto integrate(std::vector<Model> const &models, double begin, double end, double metallicity, double birthMass, double availableMass, Ejecta &out)
    -> std::string
{
	if (models.empty()) {
		return "Load a K16 table before calculating returns";
	}
	const bool validAges = begin >= models.back().lifetime && begin <= end && end <= models.front().lifetime;
	if (metallicity != 0.014 || !validAges) {
		return "K16 requires Z = 0.014 and ordered ages within the tabulated lifetimes";
	}
	const bool validMasses = std::isfinite(birthMass) && birthMass > 0. && availableMass >= 0. && availableMass <= birthMass;
	if (!validMasses) {
		return "Invalid stellar mass budget";
	}
	Ejecta release;
	release.isotopes.resize(models.front().ejecta.isotopes.size());
	for (std::size_t i = 1; i < models.size(); ++i) {
		addBin(models[i - 1], models[i], begin, end, release);
	}
	release.mass *= birthMass;
	if (!(release.mass <= availableMass)) {
		return "AGB return exceeds available stellar mass";
	}
	for (auto &value : release.isotopes) {
		value *= birthMass;
	}
	out = std::move(release);
	return {};
}
} // namespace detail

class K16
{
      public:
	/// Read the exact extract produced by prepare_k16.py. A failed reload leaves the previous table intact.
	[[nodiscard]] auto load(std::string const &path, std::vector<std::string> const &names) -> std::string
	{
		std::string text;
		if (auto error = detail::readExtract(path, text); !error.empty()) {
			return error;
		}
		std::istringstream input(text);
		input.imbue(std::locale::classic());
		std::string line;
		std::getline(input, line);
		constexpr std::string_view prefix = "K16_Z014_v2 mass_Msun lifetime_yr remnant_Msun returned_Msun ";
		if (!line.starts_with(prefix)) {
			return "Incorrect K16 header";
		}
		std::istringstream header(line.substr(prefix.size()));
		const std::vector<std::string> species{std::istream_iterator<std::string>(header), std::istream_iterator<std::string>()};
		if (species.size() != detail::species_count) {
			return "Incorrect K16 isotope count";
		}
		std::vector<std::size_t> columns;
		if (auto error = detail::selectColumns(species, names, columns); !error.empty()) {
			return error;
		}

		std::vector<Model> models;
		for (int j = 0; j < 11; ++j) {
			Model row{};
			double remnant = 0.;
			if (!(input >> row.initialMass >> row.lifetime >> remnant >> row.ejecta.mass) || row.initialMass != 1. + 0.25 * j ||
			    !(row.lifetime > 0.) || remnant <= 0. || row.ejecta.mass <= 0. || std::abs(row.initialMass - remnant - row.ejecta.mass) > 1.e-12) {
				return "Invalid K16 stellar mass or lifetime";
			}
			row.lifetime *= quokka::yr_in_s;
			if (!models.empty() && row.lifetime >= models.back().lifetime) {
				return "K16 lifetimes must decrease with initial mass";
			}
			std::array<double, detail::species_count> ejecta{};
			double sum = 0.;
			for (auto &value : ejecta) {
				if (!(input >> value) || !(value >= 0.)) {
					return "Invalid K16 gross ejecta";
				}
				sum += value;
			}
			if (sum > row.ejecta.mass) {
				return "K16 isotope masses exceed gas mass";
			}
			for (auto index : columns) {
				row.ejecta.isotopes.push_back(ejecta.at(index));
			}
			models.push_back(std::move(row));
		}
		models_ = std::move(models);
		return {};
	}

	/// Ages in seconds. Birth mass, remaining budget and result use the same mass unit.
	/// A caller that needs returns per unit formed mass can pass one for both masses.
	[[nodiscard]] auto returns(double begin, double end, double metallicity, double birthMass, double availableMass, Ejecta &out) const -> std::string
	{
		return detail::integrate(models_, begin, end, metallicity, birthMass, availableMass, out);
	}

      private:
	std::vector<Model> models_;
};
} // namespace quokka::agb

#endif // AGB_RETURNS_HPP_
