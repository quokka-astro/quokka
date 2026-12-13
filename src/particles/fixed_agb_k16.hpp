// SPDX-FileCopyrightText: © The Quokka Authors
// SPDX-License-Identifier: MIT

#ifndef FIXED_AGB_K16_HPP_
#define FIXED_AGB_K16_HPP_

/// \file fixed_agb_k16.hpp
/// \brief Response table of the continuous (AGB) return of one simple stellar population, built from one pinned
/// external extract of the Karakas & Lugaro (2016) Z = 0.014 models.
///
/// Input: one ASCII file, given by an explicit path and accepted only if its contents are the pinned ones (k16_bytes,
/// k16_fnv1a64; SHA-256 1a301f9e7c931cfeb8f8affa8627809a8bbede452f196ea984137cef2cb16e00). Its first line is the tag
/// K16_Z014_v2 and the column names: mass_Msun, lifetime_yr, remnant_Msun, returned_Msun and 296 species in lowercase
/// (c12, n14, al26m, ...). Then one row per initial mass 1.0, 1.25, ..., 3.5 Msun: masses in Msun, the lifetime in
/// yr, and the total ejected mass of every species (total ejecta, not net yields). The file is not packaged with
/// the code and there is no default path.
///
/// The tracked isotopes are chosen at setup: a layout names them in the order of the state, and each name is matched,
/// in ASCII lowercase, to a species column. Only the requested curves are built. Nothing is clipped or renormalized.
///
/// Conventions (engineering test conventions, not a calibrated production model):
///  - Kroupa initial mass function over 0.1 - 100 Msun, dN/dm proportional to m^-1.3 below 0.5 Msun and to m^-2.3
///    above, continuous at 0.5 Msun, normalized to unit formed mass over the whole range.
///  - Death-time approximation: a star returns all of its ejecta at the end of its lifetime.
///  - Lifetime and ejecta are linear in initial mass between the tabulated masses.
///  - Closed age range 0.300 - 12.185 Gyr, inside the tabulated lifetimes; nothing is extrapolated. F is cumulative
///    from 0.300 Gyr, F(0.300 Gyr) = 0: earlier returns are not part of this table.
///
/// With m(a) the initial mass whose lifetime is a, the return over an age interval (a0, a1] is the integral of
/// E(m) dN/dm over [m(a1), m(a0)], which is evaluated in closed form for every pair of adjacent age nodes. The nodes
/// are 0.300 Gyr + k * 0.25 Myr and the tabulated lifetimes inside the range (where the slope of m(a) jumps); between
/// nodes the table is linear in age, as defined by ssp_response::View. Ages are stored in seconds (quokka::yr_in_s).
///
/// The table's model_id, isotope order and provenance (pin and conventions) enter ssp_response::hash, so a checkpoint
/// that stores this hash is bound to the data, the conventions and the layout.

#include <algorithm>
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

#include "particles/ssp_response_table.hpp"
#include "util/time_units.hpp"

namespace quokka::fixed_disk
{

inline constexpr std::string_view k16_model_id = "K16_Z014_v2";
inline constexpr std::size_t k16_bytes = 41183;			    // pinned size of the file
inline constexpr std::uint64_t k16_fnv1a64 = 0x5eac449b0f393794ULL; // pinned 64-bit FNV-1a of the file
inline constexpr double k16_metallicity = 0.014;
inline constexpr int k16_rows = 11;				// initial masses 1.0, 1.25, ..., 3.5 Msun
inline constexpr int k16_first_species = 4;			// columns: mass, lifetime, remnant, returned, species ...
inline constexpr double k16_age_step = 0.25 * quokka::Myr_in_s; // [s] spacing of the regular age nodes
inline constexpr int k16_first_step = 1200;			// first age node, 0.300 Gyr, in units of k16_age_step
inline constexpr int k16_last_step = 48740;			// last age node, 12.185 Gyr, in units of k16_age_step
// Largest accepted |remnant + returned - initial mass| / initial mass of a row (decimal input rounding).
inline constexpr double k16_mass_budget_rtol = 1.0e-9;

namespace detail
{
// 64-bit FNV-1a of the file contents.
inline auto k16Hash(std::string_view text) -> std::uint64_t
{
	std::uint64_t h = 0xcbf29ce484222325ULL;
	for (const char c : text) {
		h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
	}
	return h;
}

// Neumaier-compensated running sum, for the cumulative response.
struct K16Sum {
	double sum = 0.0;
	double carry = 0.0;
	void add(double x)
	{
		const double t = sum + x;
		carry += (std::abs(sum) >= std::abs(x)) ? ((sum - t) + x) : ((x - t) + sum);
		sum = t;
	}
	[[nodiscard]] auto value() const -> double { return sum + carry; }
};

// Integral of the integrand m^(-p - 1) over [a, a + w], equal to (a^-p - (a + w)^-p) / p, for p > 0, a > 0 and
// w >= 0. Evaluated without subtracting the two nearly equal powers of a narrow interval.
inline auto k16PowerIntegral(double a, double w, double p) -> double { return std::pow(a, -p) * (-std::expm1(-p * std::log1p(w / a))) / p; }
} // namespace detail

/// Build the response table from the contents of the pinned K16 file (format and conventions: see the file comment).
/// `layout` lists the tracked isotopes in the order of the state layout; each name must match one species column in
/// ASCII lowercase ("C12" -> c12), and no column may be requested twice. Returns an empty string and fills `table`
/// on success; otherwise returns a description of the first problem and leaves `table` unchanged.
inline auto k16Table(std::string_view text, std::vector<std::string> const &layout, ssp_response::Table &table) -> std::string
{
	// The contents are pinned: anything else is rejected before it is parsed.
	if (text.size() != k16_bytes || detail::k16Hash(text) != k16_fnv1a64) {
		return std::format("K16 table: {} bytes with FNV-1a {:016x} are not the pinned {} file ({} bytes, {:016x})", text.size(), detail::k16Hash(text),
				   k16_model_id, k16_bytes, k16_fnv1a64);
	}

	// Header: the tag, then the column names. Rows: one number per column.
	std::istringstream file{std::string(text)};
	std::string line;
	std::getline(file, line);
	std::istringstream header(line);
	std::vector<std::string> names{std::istream_iterator<std::string>(header), std::istream_iterator<std::string>()};
	if (names.size() <= static_cast<std::size_t>(k16_first_species) + 1 || names.front() != k16_model_id) {
		return std::format("K16 table: the first line must hold {} and the column names", k16_model_id);
	}
	names.erase(names.begin());
	std::vector<std::vector<double>> row;
	while (std::getline(file, line)) {
		std::istringstream numbers(line);
		numbers.imbue(std::locale::classic());
		std::vector<double> values{std::istream_iterator<double>(numbers), std::istream_iterator<double>()};
		if (!numbers.eof() || values.size() != names.size() || !std::ranges::all_of(values, [](double v) { return std::isfinite(v); })) {
			return std::format("K16 table: data line {} must hold exactly {} finite numbers", row.size() + 1, names.size());
		}
		row.push_back(std::move(values));
	}
	if (row.size() != static_cast<std::size_t>(k16_rows)) {
		return std::format("K16 table: {} data lines, expected exactly {}", row.size(), k16_rows);
	}

	// Layout: each name selects one species column.
	std::vector<std::size_t> column;
	for (auto const &name : layout) {
		std::string lower = name;
		std::ranges::transform(lower, lower.begin(), [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; });
		const auto found = std::find(names.begin() + k16_first_species, names.end(), lower);
		if (found == names.end()) {
			return std::format("K16 table: isotope '{}' is not a species of the file", name);
		}
		const auto col = static_cast<std::size_t>(found - names.begin());
		if (std::ranges::find(column, col) != column.end()) {
			return std::format("K16 table: isotope {} is requested twice", name);
		}
		column.push_back(col);
	}

	// Physical content of the rows.
	for (int j = 0; j < k16_rows; ++j) {
		const auto &r = row[j];
		if (r[0] != 1.0 + (0.25 * j)) {
			return std::format("K16 table: data line {} has initial mass {}, expected {}", j + 1, r[0], 1.0 + (0.25 * j));
		}
		if (!(r[1] > 0.0) || (j > 0 && !(r[1] < row[j - 1][1]))) {
			return std::format("K16 table: lifetimes must be positive and strictly decreasing with mass (data line {})", j + 1);
		}
		if (!(r[2] > 0.0) || !(r[3] > 0.0) || !(std::abs((r[2] + r[3]) - r[0]) <= k16_mass_budget_rtol * r[0])) {
			return std::format("K16 table: remnant and returned mass must be positive and add up to the initial mass (data line {})", j + 1);
		}
		double species = 0.0;
		for (std::size_t c = k16_first_species; c < r.size(); ++c) {
			if (r[c] < 0.0) {
				return std::format("K16 table: negative ejecta of {} (data line {})", names[c], j + 1);
			}
			species += r[c];
		}
		if (!(species <= r[3])) {
			return std::format("K16 table: the species ejecta exceed the returned mass (data line {})", j + 1);
		}
	}

	// Age nodes [s]: the regular grid, with every tabulated lifetime inside the range as a node of its own.
	const auto tau = [&row](int j) { return row[j][1] * quokka::yr_in_s; };
	const int n_regular = k16_last_step - k16_first_step + 1;
	std::vector<double> ages(static_cast<std::size_t>(n_regular));
	for (int k = 0; k < n_regular; ++k) {
		ages[static_cast<std::size_t>(k)] = static_cast<double>(k16_first_step + k) * k16_age_step;
	}
	if (!(tau(k16_rows - 1) <= ages.front()) || !(tau(0) >= ages.back())) {
		return "K16 table: the tabulated lifetimes do not cover 0.300 - 12.185 Gyr";
	}
	std::vector<double> knots;
	for (int j = 1; j < k16_rows - 1; ++j) {
		const double t = tau(j);
		if (t <= ages.front() || t >= ages.back()) {
			continue;
		}
		const auto k = static_cast<std::size_t>(std::llround((t - ages.front()) / k16_age_step));
		if (k > 0 && k + 1 < ages.size() && std::abs(ages[k] - t) <= 1.0e-9 * k16_age_step) {
			ages[k] = t; // the lifetime replaces the regular node it coincides with
		} else {
			knots.push_back(t);
		}
	}
	ages.insert(ages.end(), knots.begin(), knots.end());
	std::ranges::sort(ages);

	// Stars per unit formed mass and unit initial mass above 0.5 Msun: imf * m^-2.3.
	const double formed = ((std::pow(0.5, 0.7) - std::pow(0.1, 0.7)) / 0.7) + (0.5 * (std::pow(0.5, -0.3) - std::pow(100.0, -0.3)) / 0.3);
	const double imf = 0.5 / formed;

	// Cumulative response. Between adjacent nodes all dying stars lie in one mass interval [m_j, m_j+1], in which
	// E(m) = e_a + slope (m - a) is linear; its integral against m^-2.3 over [a, a + w] is
	// (e_a - slope a) I(2.3) + slope I(1.3), with I(q) the integral of m^-q.
	const std::size_t nA = ages.size();
	const std::size_t nI = column.size();
	std::vector<double> F_mass(nA, 0.0);
	std::vector<double> F_iso(nI * nA, 0.0);
	std::vector<detail::K16Sum> total(1 + nI);
	int j = k16_rows - 2; // mass interval [m_j, m_j+1] with tau(j+1) <= age <= tau(j)
	for (std::size_t k = 0; k + 1 < nA; ++k) {
		while (j > 0 && ages[k] >= tau(j)) {
			--j;
		}
		if (!(ages[k] >= tau(j + 1)) || !(ages[k + 1] <= tau(j))) {
			return "K16 table: an age interval is not inside one lifetime interval";
		}
		const double dm = row[j + 1][0] - row[j][0];
		const double dtau = tau(j) - tau(j + 1);
		const double x = (tau(j) - ages[k + 1]) / dtau; // position of the lower mass limit in the interval, in [0, 1)
		const double a = row[j][0] + (x * dm);		// lower mass limit, dying at ages[k + 1]
		const double w = (ages[k + 1] - ages[k]) * (dm / dtau);
		const double i23 = detail::k16PowerIntegral(a, w, 1.3);
		const double i13 = detail::k16PowerIntegral(a, w, 0.3);
		for (std::size_t c = 0; c <= nI; ++c) {
			const std::size_t col = (c == 0) ? 3 : column[c - 1];
			const double slope = (row[j + 1][col] - row[j][col]) / dm;
			const double e_a = row[j][col] + (x * (row[j + 1][col] - row[j][col]));
			const double dF = imf * (((e_a - (slope * a)) * i23) + (slope * i13));
			if (!std::isfinite(dF) || dF < 0.0) {
				return std::format("K16 table: invalid return {} between age nodes {} and {}", dF, k, k + 1);
			}
			total[c].add(dF);
			(c == 0 ? F_mass[k + 1] : F_iso[((c - 1) * nA) + k + 1]) = total[c].value();
		}
	}

	ssp_response::Table t;
	t.model_id = k16_model_id;
	t.covers = "AGB total ejecta of stars dying at ages 0.300-12.185 Gyr, cumulative from 0.300 Gyr";
	t.ages = std::move(ages);
	t.metallicities = {k16_metallicity};
	t.isotopes = layout;
	t.F_mass = std::move(F_mass);
	t.F_iso = std::move(F_iso);
	t.provenance = std::format("file {} bytes fnv1a64 {:016x}; Kroupa 0.1-0.5-100 Msun, slopes -1.3/-2.3, unit formed mass; death-time "
				   "approximation; lifetime and ejecta linear in initial mass; age nodes every 0.25 Myr plus lifetimes; yr = {} s",
				   k16_bytes, k16_fnv1a64, quokka::yr_in_s);
	if (const std::string error = ssp_response::validate(t); !error.empty()) {
		return "K16 table: " + error;
	}
	table = std::move(t);
	return {};
}

/// Read the K16 file at `path` and build its response table with k16Table. A file that cannot be opened or read is
/// an error like any other: there is no fallback.
inline auto readK16(std::string const &path, std::vector<std::string> const &layout, ssp_response::Table &table) -> std::string
{
	std::ifstream stream(path, std::ios::binary);
	if (!stream.is_open()) {
		return std::format("K16 table: cannot open '{}'", path);
	}
	const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
	if (stream.bad()) {
		return std::format("K16 table: cannot read '{}'", path);
	}
	return k16Table(text, layout, table);
}

} // namespace quokka::fixed_disk

#endif // FIXED_AGB_K16_HPP_
