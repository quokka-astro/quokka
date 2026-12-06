#include "CompositeGridTopology.H"

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BaseFab.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_FabArray.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

// The row masks are int (they are stored in an iMultiFab); these do their bit operations on unsigned values.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr auto mask_bit(int n) noexcept -> int { return static_cast<int>(1U << static_cast<unsigned>(n)); }

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr auto with_mask_bits(int value, int flags) noexcept -> int
{
	return static_cast<int>(static_cast<unsigned>(value) | static_cast<unsigned>(flags));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr auto has_mask_bits(int value, int flags) noexcept -> bool
{
	return (static_cast<unsigned>(value) & static_cast<unsigned>(flags)) != 0U;
}

using LongFabArray = FabArray<BaseFab<Long>>;

auto topology_host_info() -> MFInfo { return MFInfo().SetArena(The_Pinned_Arena()); }

auto make_partition_rows(Long local_rows) -> Vector<Long>
{
	int const nprocs = ParallelDescriptor::NProcs();
	int const root = ParallelDescriptor::IOProcessorNumber();
	Vector<Long> counts(nprocs, static_cast<Long>(0));
	ParallelDescriptor::Gather(&local_rows, 1, counts.data(), 1, root);
	ParallelDescriptor::Bcast(counts.data(), counts.size(), root);
	Vector<Long> rows(nprocs + 1, static_cast<Long>(0));
	std::partial_sum(counts.begin(), counts.end(), rows.begin() + 1);
	return rows;
}

auto cell_volume(Geometry const &geometry) noexcept -> Real
{
	auto const dx = geometry.CellSizeArray();
	return AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
}

auto is_robin(LinOpBCType type) noexcept -> bool { return type == LinOpBCType::Robin || type == LinOpBCType::Marshak; }

auto parse_cf_stencil(std::string const &name) -> CoarseFineStencil
{
	if (name == "two_point") {
		return CoarseFineStencil::TwoPoint;
	}
	if (name == "hypre") {
		return CoarseFineStencil::Hypre;
	}
	amrex::Abort("Unknown mlabeclap_amg.cf_stencil '" + name + "' (two_point or hypre)");
	return CoarseFineStencil::TwoPoint;
}

// Weights of the fine ghost value across a coarse/fine face, in fine-cell
// units from the face: the coarse value at -rr/2 and the fine cells at 0.5
// and 1.5, evaluated at the ghost cell center -0.5 (as in HypreMLABecLap).
auto ghost_weights(int rr) -> Array<Real, 3>
{
	Real const x = static_cast<Real>(-0.5);
	Array<Real, 3> const xs{static_cast<Real>(-0.5) * static_cast<Real>(rr), static_cast<Real>(0.5), static_cast<Real>(1.5)};
	Array<Real, 3> weights{};
	for (int m = 0; m < 3; ++m) {
		Real weight = static_cast<Real>(1);
		for (int n = 0; n < 3; ++n) {
			if (n != m) {
				weight *= (x - xs[n]) / (xs[m] - xs[n]);
			}
		}
		weights[m] = weight;
	}
	return weights;
}

// Coarse value at the transverse center of a fine face, interpolated from
// the coarse cell across the face and its uncovered transverse neighbors
// (row_of(iv) >= 0).  Quadratic where both neighbors are available, else
// linear, plus the 3-D cross term, as in HypreMLABecLap's fine-side kernel.
template <class RowOf>
auto coarse_face_interpolation(IntVect const &coarse, IntVect const &fine_cell, int direction, IntVect const &rr, RowOf const &row_of)
    -> Vector<std::pair<IntVect, Real>>
{
	Vector<std::pair<IntVect, Real>> weights{{coarse, static_cast<Real>(1)}};
	auto add = [&weights](IntVect const &cell, Real weight) {
		for (auto &[existing, value] : weights) {
			if (existing == cell) {
				value += weight;
				return;
			}
		}
		weights.emplace_back(cell, weight);
	};
	Array<Real, AMREX_SPACEDIM> xt{};
	for (int t = 1; t < AMREX_SPACEDIM; ++t) {
		int const d = (direction + t) % AMREX_SPACEDIM;
		int const r = rr[d];
		Real const x = static_cast<Real>(-0.5) +
			       (static_cast<Real>(fine_cell[d] - amrex::coarsen(fine_cell[d], r) * r) + static_cast<Real>(0.5)) / static_cast<Real>(r);
		xt[t] = x;
		IntVect const e = IntVect::TheDimensionVector(d);
		bool const lo = row_of(coarse - e) >= 0;
		bool const hi = row_of(coarse + e) >= 0;
		if (lo && hi) {
			add(coarse - e, static_cast<Real>(0.5) * x * (x - static_cast<Real>(1)));
			add(coarse + e, static_cast<Real>(0.5) * x * (x + static_cast<Real>(1)));
			add(coarse, -x * x);
		} else if (hi) {
			add(coarse + e, x);
			add(coarse, -x);
		} else if (lo) {
			add(coarse - e, -x);
			add(coarse, x);
		}
	}
#if (AMREX_SPACEDIM == 3)
	IntVect const e1 = IntVect::TheDimensionVector((direction + 1) % 3);
	IntVect const e2 = IntVect::TheDimensionVector((direction + 2) % 3);
	if (row_of(coarse - e1 - e2) >= 0 && row_of(coarse + e1 - e2) >= 0 && row_of(coarse - e1 + e2) >= 0 && row_of(coarse + e1 + e2) >= 0) {
		Real const cross = static_cast<Real>(0.25) * xt[1] * xt[2];
		add(coarse - e1 - e2, cross);
		add(coarse + e1 + e2, cross);
		add(coarse - e1 + e2, -cross);
		add(coarse + e1 - e2, -cross);
	}
#endif
	return weights;
}

} // namespace

CompositeGridTopology::CompositeGridTopology(Vector<Geometry> geom, Vector<BoxArray> grids, Vector<DistributionMapping> dmap)
    : m_geom(std::move(geom)), m_grids(std::move(grids)), m_dmap(std::move(dmap))
{
	BL_PROFILE("FLD::composite_topology"); // NOLINT(misc-const-correctness)
	static_assert(AMREX_SPACEDIM == 2 || AMREX_SPACEDIM == 3);
	std::string cf_stencil = "hypre";
	ParmParse("mlabeclap_amg").query("cf_stencil", cf_stencil);
	m_cf_stencil = parse_cf_stencil(cf_stencil);
	{
		BL_PROFILE("FLD::composite_topology::validate"); // NOLINT(misc-const-correctness)
		validateHierarchy();
	}
	{
		BL_PROFILE("FLD::composite_topology::rows_connections"); // NOLINT(misc-const-correctness)
		buildRowsAndConnections();
	}
	{
		BL_PROFILE("FLD::composite_topology::pattern"); // NOLINT(misc-const-correctness)
		buildPattern();
	}
}

void CompositeGridTopology::validateHierarchy()
{
	int const nlevels = numLevels();
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nlevels > 0 && static_cast<int>(m_grids.size()) == nlevels && static_cast<int>(m_dmap.size()) == nlevels,
					 "CompositeGridTopology requires matching, nonempty hierarchy vectors");
	m_ref_ratio.resize(nlevels - 1);
	m_refined_coarse.resize(nlevels - 1);
	for (int level = 0; level < nlevels; ++level) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_grids[level].ixType().cellCentered(), "CompositeGridTopology supports only cell-centered grids");
		AMREX_ALWAYS_ASSERT(m_geom[level].Domain().contains(m_grids[level].minimalBox()));
		if (level + 1 < nlevels) {
			m_ref_ratio[level] = m_geom[level + 1].Domain().length() / m_geom[level].Domain().length();
			AMREX_ALWAYS_ASSERT(m_ref_ratio[level].allGT(1));
			AMREX_ALWAYS_ASSERT(m_geom[level + 1].Domain() == amrex::refine(m_geom[level].Domain(), m_ref_ratio[level]));
			m_refined_coarse[level] = m_grids[level];
			m_refined_coarse[level].refine(m_ref_ratio[level]);
		}
	}
}

void CompositeGridTopology::buildRowsAndConnections()
{
	// Every per-cell step runs on the device: the row numbering, the
	// classification of each cell's faces, and (in buildPattern) the
	// pattern of the rows with only regular faces.  The host resolves the
	// records of the irregular rows (coarse/fine and physical faces) only.
	int const nlevels = numLevels();
	int const myproc = ParallelDescriptor::MyProc();
	m_residual_workspace = std::make_unique<ResidualWorkspace>();
	auto &w = *m_residual_workspace;
	w.box_offset.assign(nlevels + 1, 0);
	for (int level = 0; level < nlevels; ++level) {
		// MFIter's local indices follow the global box order.
		int local = 0;
		for (int box = 0; box < static_cast<int>(m_dmap[level].size()); ++box) {
			local += m_dmap[level][box] == myproc ? 1 : 0;
		}
		w.box_offset[level + 1] = w.box_offset[level] + local;
	}

	Vector<iMultiFab> active(nlevels);
	Long local_count = 0;
	for (int level = 0; level < nlevels; ++level) {
		if (level + 1 < nlevels) {
			active[level] = amrex::makeFineMask(m_grids[level], m_dmap[level], IntVect(2), m_grids[level + 1], m_ref_ratio[level],
							    m_geom[level].periodicity(), 1, 0, MFInfo());
		} else {
			active[level].define(m_grids[level], m_dmap[level], 1, 2);
			active[level].setVal(1);
		}
		local_count += active[level].sum(0, 0, true);
	}

	m_partition.define(make_partition_rows(local_count));
	Long const begin = m_partition[myproc];

	// Rows box by box, in cell order: a scan of each box's active mask.
	m_row_ids.resize(nlevels);
	Long next_row = begin;
	for (int level = 0; level < nlevels; ++level) {
		m_row_ids[level] = std::make_unique<LongFabArray>(m_grids[level], m_dmap[level], 1, 2);
		m_row_ids[level]->setVal(static_cast<Long>(-1));
		for (MFIter mfi(active[level]); mfi.isValid(); ++mfi) {
			Box const bx = mfi.validbox();
			BoxIndexer const indexer(bx);
			auto const mask = active[level].const_array(mfi);
			auto const rows = m_row_ids[level]->array(mfi);
			Long const first = next_row;
			next_row += Scan::PrefixSum<Long>(
			    static_cast<int>(bx.numPts()), [=] AMREX_GPU_DEVICE(int i) -> Long { return mask(indexer.intVect(i)) != 0 ? 1 : 0; },
			    [=] AMREX_GPU_DEVICE(int i, Long const &s) {
				    IntVect const iv = indexer.intVect(i);
				    if (mask(iv) != 0) {
					    rows(iv) = first + s;
				    }
			    },
			    Scan::Type::exclusive, Scan::retSum);
		}
		m_row_ids[level]->FillBoundary(m_geom[level].periodicity());
	}
	AMREX_ALWAYS_ASSERT(next_row == m_partition[myproc + 1]);

	// Classify each cell's faces.  A regular face (to a same-level
	// neighbor with a row) stores the neighbor's row; a row with any other
	// face is irregular (bit kIrregularRow of its mask).
	w.cells.resize(local_count);
	m_row_length.resize(local_count + 1);
	w.regular_mask.resize(nlevels);
	m_regular_column.resize(nlevels);
	Gpu::DeviceVector<Long> irregular_list(local_count);
	Gpu::DeviceVector<Long> irregular_count(1, 0);
	{
		auto *cells = w.cells.data();
		auto *row_length = m_row_length.data();
		auto *list = irregular_list.data();
		auto *count = irregular_count.data();
		for (int level = 0; level < nlevels; ++level) {
			Real const volume = cell_volume(m_geom[level]);
			Box const domain = m_geom[level].Domain();
			GpuArray<int, AMREX_SPACEDIM> periodic{};
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				periodic[d] = m_geom[level].isPeriodic(d) ? 1 : 0;
			}
			m_regular_column[level] = std::make_unique<LongFabArray>(m_grids[level], m_dmap[level], 2 * AMREX_SPACEDIM, 0);
			w.regular_mask[level] = std::make_unique<iMultiFab>(m_grids[level], m_dmap[level], 1, 0);
			for (MFIter mfi(active[level]); mfi.isValid(); ++mfi) {
				auto const rows = m_row_ids[level]->const_array(mfi);
				auto const columns = m_regular_column[level]->array(mfi);
				auto const mask = w.regular_mask[level]->array(mfi);
				int const box = w.box_offset[level] + mfi.LocalIndex();
				ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					IntVect const iv(AMREX_D_DECL(i, j, k));
					Long const row = rows(iv);
					if (row < 0) {
						mask(iv) = -1;
						for (int n = 0; n < 2 * AMREX_SPACEDIM; ++n) {
							columns(iv, n) = -1;
						}
						return;
					}
					Long const local_row = row - begin;
					int neighbor_bits = 0;
					int nregular = 0;
					for (int d = 0; d < AMREX_SPACEDIM; ++d) {
						for (int side = 0; side < 2; ++side) {
							int const n = 2 * d + side;
							IntVect neighbor = iv;
							neighbor[d] += side == 0 ? -1 : 1;
							bool const outside = neighbor[d] < domain.smallEnd(d) || neighbor[d] > domain.bigEnd(d);
							Long const column = outside && periodic[d] == 0 ? static_cast<Long>(-1) : rows(neighbor);
							columns(iv, n) = column;
							if (column >= 0) {
								neighbor_bits = with_mask_bits(neighbor_bits, mask_bit(n));
								++nregular;
							}
						}
					}
					bool const irregular = nregular < 2 * AMREX_SPACEDIM;
					mask(iv) = irregular ? with_mask_bits(neighbor_bits, kIrregularRow) : neighbor_bits;
					cells[local_row] = DeviceCell{.index = iv, .box = box, .volume = volume, .diagonal_slot = static_cast<Long>(-1)};
					row_length[local_row] = 1 + nregular;
					if (irregular) {
						list[Gpu::Atomic::Add(count, static_cast<Long>(1))] = local_row;
					}
				});
			}
		}
	}

	// The irregular rows in row order, and their cells.
	Long nirregular = 0;
	Gpu::copy(Gpu::deviceToHost, irregular_count.begin(), irregular_count.end(), &nirregular);
	m_irregular_rows.resize(nirregular);
	Gpu::copy(Gpu::deviceToHost, irregular_list.begin(), irregular_list.begin() + nirregular, m_irregular_rows.begin());
	std::sort(m_irregular_rows.begin(), m_irregular_rows.end());
	w.irregular_rows.resize(nirregular);
	Gpu::copy(Gpu::hostToDevice, m_irregular_rows.begin(), m_irregular_rows.end(), w.irregular_rows.begin());
	Gpu::DeviceVector<DeviceCell> irregular_cells_device(nirregular);
	{
		auto const *rows = w.irregular_rows.data();
		auto const *cells = w.cells.data();
		auto *out = irregular_cells_device.data();
		ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long i) noexcept { out[i] = cells[rows[i]]; });
	}
	Vector<DeviceCell> irregular_cells(nirregular);
	Gpu::copy(Gpu::deviceToHost, irregular_cells_device.begin(), irregular_cells_device.end(), irregular_cells.begin());

	// The rows the irregular rows' records reach, on the host.
	bool const hypre_cf = m_cf_stencil == CoarseFineStencil::Hypre;
	int const fine_ghost = fineStateGhost();
	Vector<std::unique_ptr<LongFabArray>> host_rows(nlevels);
	for (int level = 0; level < nlevels; ++level) {
		host_rows[level] = std::make_unique<LongFabArray>(m_grids[level], m_dmap[level], 1, 2, topology_host_info());
		host_rows[level]->LocalCopy(*m_row_ids[level], 0, 0, 1, IntVect(2));
	}
	Vector<std::unique_ptr<LongFabArray>> fine_rows_on_coarse(nlevels - 1);
	Vector<std::unique_ptr<LongFabArray>> coarse_rows_on_fine(nlevels - 1);
	for (int level = 0; level + 1 < nlevels; ++level) {
		fine_rows_on_coarse[level] = std::make_unique<LongFabArray>(m_refined_coarse[level], m_dmap[level], 1, fine_ghost, topology_host_info());
		fine_rows_on_coarse[level]->setVal(static_cast<Long>(-1));
		fine_rows_on_coarse[level]->ParallelCopy(*m_row_ids[level + 1], 0, 0, 1, IntVect(0), IntVect(fine_ghost), m_geom[level + 1].periodicity());

		BoxArray coarsened_fine = m_grids[level + 1];
		coarsened_fine.coarsen(m_ref_ratio[level]);
		coarse_rows_on_fine[level] = std::make_unique<LongFabArray>(coarsened_fine, m_dmap[level + 1], 1, 2, topology_host_info());
		coarse_rows_on_fine[level]->setVal(static_cast<Long>(-1));
		coarse_rows_on_fine[level]->ParallelCopy(*m_row_ids[level], 0, 0, 1, IntVect(0), IntVect(2), m_geom[level].periodicity());
	}
	Gpu::streamSynchronize();

	BL_PROFILE_VAR("FLD::composite_topology::connections", connections_timer); // NOLINT(misc-const-correctness)
	// The records of each irregular row, in row order (so grouped by
	// irregular row), and its sorted, duplicate-free columns.
	m_irregular_connection_offset.assign(1, 0);
	m_irregular_cf_offset.assign(1, 0);
	m_irregular_physical_offset.assign(1, 0);
	m_irregular_stencil_offset.assign(1, 0);
	m_irregular_column_offset.assign(1, 0);
	m_irregular_columns.clear();
	for (Long irow = 0; irow < nirregular; ++irow) {
		Long const local_row = m_irregular_rows[irow];
		Long const global_row = begin + local_row;
		DeviceCell const &cell = irregular_cells[irow];
		int const level = static_cast<int>(std::upper_bound(w.box_offset.begin(), w.box_offset.end(), cell.box) - w.box_offset.begin()) - 1;
		int const local_grid = cell.box - w.box_offset[level];
		IntVect const iv = cell.index;
		auto const &row_fab = host_rows[level]->atLocalIdx(local_grid);
		Real const volume = cell_volume(m_geom[level]);
		auto const dx = m_geom[level].CellSizeArray();
		Box const domain = m_geom[level].Domain();
		auto const first_connection = m_connections.size();
		auto const first_cf = m_cf_fluxes.size();
		auto const first_stencil = m_stencil_neighbors.size();
		auto const first_column = m_irregular_columns.size();
		m_irregular_columns.push_back(global_row);

		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			Real const area = volume / dx[direction];
			for (int const side : {-1, 1}) {
				IntVect neighbor = iv;
				neighbor[direction] += side;
				IntVect face = iv;
				if (side > 0) {
					face[direction] += 1;
				}
				bool const outside = neighbor[direction] < domain.smallEnd(direction) || neighbor[direction] > domain.bigEnd(direction);
				if (outside && !m_geom[level].isPeriodic(direction)) {
					IntVect exterior = iv;
					exterior[direction] += side;
					m_physical_faces.push_back(PhysicalFace{.local_row = local_row,
										.level = level,
										.direction = direction,
										.side = side,
										.cell = iv,
										.face = face,
										.exterior = exterior,
										.area = area,
										.distance = static_cast<Real>(0.5) * dx[direction]});
					continue;
				}

				int const stencil_component = 2 * direction + (side > 0 ? 1 : 0);
				Long const same_level_row = row_fab(neighbor);
				if (same_level_row >= 0) {
					// A regular face, assembled from the per-cell columns.
					m_irregular_columns.push_back(same_level_row);
					continue;
				}

				int fine_neighbor_count = 0;
				int expected_fine_neighbor_count = 0;
				if (level + 1 < nlevels) {
					auto const rr = m_ref_ratio[level];
					auto const &fine_rows = fine_rows_on_coarse[level]->atLocalIdx(local_grid);
					auto const dxf = m_geom[level + 1].CellSizeArray();
					Real const fine_volume = cell_volume(m_geom[level + 1]);
					Real const fine_area = fine_volume / dxf[direction];
					Real const distance = static_cast<Real>(0.5) * (dx[direction] + dxf[direction]);
					int const transverse_a = (direction + 1) % AMREX_SPACEDIM;
					int const transverse_b = (direction + 2) % AMREX_SPACEDIM;
					int const count_b = AMREX_SPACEDIM == 3 ? rr[transverse_b] : 1;
					expected_fine_neighbor_count = rr[transverse_a] * count_b;
					for (int offset_a = 0; offset_a < rr[transverse_a]; ++offset_a) {
						for (int offset_b = 0; offset_b < count_b; ++offset_b) {
							IntVect fine_cell = IntVect::TheZeroVector();
							for (int d = 0; d < AMREX_SPACEDIM; ++d) {
								fine_cell[d] = iv[d] * rr[d];
							}
							fine_cell[transverse_a] += offset_a;
							if (AMREX_SPACEDIM == 3) {
								fine_cell[transverse_b] += offset_b;
							}
							fine_cell[direction] =
							    side < 0 ? iv[direction] * rr[direction] - 1 : (iv[direction] + 1) * rr[direction];
							IntVect fine_face = fine_cell;
							if (side < 0) {
								fine_face[direction] += 1;
							}
							AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fine_rows.box().contains(fine_cell),
											 "CompositeGridTopology fine-row metadata "
											 "does not contain a requested interface cell");
							Long const fine_row = fine_rows(fine_cell);
							if (fine_row >= 0) {
								m_stencil_neighbors.push_back(StencilNeighbor{
								    .local_row = local_row,
								    .column = fine_row,
								    .matrix_slot = static_cast<Long>(-1),
								    .component = stencil_component,
								    .fraction = static_cast<Real>(1) / static_cast<Real>(expected_fine_neighbor_count)});
							}
							// The fine side falls back to the
							// two-point flux under the same test.
							// Only the Hypre stencil has the second
							// ghost layer that holds `second`.
							IntVect const second = fine_cell + side * IntVect::TheDimensionVector(direction);
							Long const second_row = hypre_cf ? fine_rows(second) : static_cast<Long>(-1);
							if (fine_row >= 0 && second_row >= 0) {
								// Reflux: minus the fine cell's flux
								// K (phi_f0 - phi_ghost).
								auto const cc = ghost_weights(rr[direction]);
								int const first = static_cast<int>(m_cf_entries.size());
								m_cf_entries.push_back(StencilEntry{.column = fine_row,
												    .matrix_slot = static_cast<Long>(-1),
												    .weight = cc[1] - static_cast<Real>(1),
												    .source = StateSource::FineOnCoarse,
												    .index = fine_cell});
								m_cf_entries.push_back(StencilEntry{.column = second_row,
												    .matrix_slot = static_cast<Long>(-1),
												    .weight = cc[2],
												    .source = StateSource::FineOnCoarse,
												    .index = second});
								auto const coarse_weights = coarse_face_interpolation(
								    iv, fine_cell, direction, rr, [&row_fab](IntVect const &c) { return row_fab(c); });
								for (auto const &[coarse, weight] : coarse_weights) {
									m_cf_entries.push_back(StencilEntry{.column = row_fab(coarse),
													    .matrix_slot = static_cast<Long>(-1),
													    .weight = cc[0] * weight,
													    .source = StateSource::SameLevel,
													    .index = coarse});
								}
								m_cf_fluxes.push_back(
								    CoarseFineFlux{.local_row = local_row,
										   .level = level,
										   .direction = direction,
										   .face = fine_face,
										   .geometric_weight = fine_area / dxf[direction],
										   .fine_coefficient_on_coarse_layout = true,
										   .first_entry = first,
										   .num_entries = static_cast<int>(m_cf_entries.size()) - first});
								++fine_neighbor_count;
							} else if (fine_row >= 0) {
								m_connections.push_back(Connection{.local_row = local_row,
												   .matrix_slot = static_cast<Long>(-1),
												   .column = fine_row,
												   .level = level,
												   .direction = direction,
												   .face = fine_face,
												   .target = fine_cell,
												   .geometric_weight = fine_area / distance,
												   .fine_coefficient_on_coarse_layout = true,
												   .coarse_fine = true});
								++fine_neighbor_count;
							}
						}
					}
				}
				if (fine_neighbor_count > 0) {
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fine_neighbor_count == expected_fine_neighbor_count,
									 "CompositeGridTopology found a partial "
									 "coarse-face refinement");
					continue;
				}

				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(level > 0, "CompositeGridTopology could not resolve an "
									    "interior composite-grid neighbor");
				IntVect const coarse_neighbor = amrex::coarsen(neighbor, m_ref_ratio[level - 1]);
				auto const &coarse_rows = coarse_rows_on_fine[level - 1]->atLocalIdx(local_grid);
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coarse_rows.box().contains(coarse_neighbor), "CompositeGridTopology coarse-row metadata does "
													      "not contain a requested interface cell");
				Long const coarse_row = coarse_rows(coarse_neighbor);
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(coarse_row >= 0, "CompositeGridTopology is missing a coarse row at "
										  "a coarse/fine interface");
				m_stencil_neighbors.push_back(StencilNeighbor{.local_row = local_row,
									      .column = coarse_row,
									      .matrix_slot = static_cast<Long>(-1),
									      .component = stencil_component,
									      .fraction = static_cast<Real>(1)});
				// K (phi_f0 - phi_ghost), with the ghost value from
				// the coarse value and two fine cells.  Where the
				// second cell has no row (covered by a finer level,
				// or outside a non-periodic domain), both sides of
				// the face use the two-point flux instead.
				IntVect const second = iv - side * IntVect::TheDimensionVector(direction);
				Long const second_row = row_fab(second);
				if (hypre_cf && second_row >= 0) {
					auto const cc = ghost_weights(m_ref_ratio[level - 1][direction]);
					int const first = static_cast<int>(m_cf_entries.size());
					m_cf_entries.push_back(StencilEntry{.column = global_row,
									    .matrix_slot = static_cast<Long>(-1),
									    .weight = static_cast<Real>(1) - cc[1],
									    .source = StateSource::SameLevel,
									    .index = iv});
					m_cf_entries.push_back(StencilEntry{.column = second_row,
									    .matrix_slot = static_cast<Long>(-1),
									    .weight = -cc[2],
									    .source = StateSource::SameLevel,
									    .index = second});
					auto const coarse_weights = coarse_face_interpolation(coarse_neighbor, iv, direction, m_ref_ratio[level - 1],
											      [&coarse_rows](IntVect const &c) { return coarse_rows(c); });
					for (auto const &[coarse, weight] : coarse_weights) {
						m_cf_entries.push_back(StencilEntry{.column = coarse_rows(coarse),
										    .matrix_slot = static_cast<Long>(-1),
										    .weight = -cc[0] * weight,
										    .source = StateSource::CoarseOnFine,
										    .index = coarse});
					}
					m_cf_fluxes.push_back(CoarseFineFlux{.local_row = local_row,
									     .level = level,
									     .direction = direction,
									     .face = face,
									     .geometric_weight = area / dx[direction],
									     .fine_coefficient_on_coarse_layout = false,
									     .first_entry = first,
									     .num_entries = static_cast<int>(m_cf_entries.size()) - first});
					continue;
				}
				Real const coarse_dx = m_geom[level - 1].CellSize(direction);
				Real const distance = static_cast<Real>(0.5) * (dx[direction] + coarse_dx);
				m_connections.push_back(Connection{.local_row = local_row,
								   .matrix_slot = static_cast<Long>(-1),
								   .column = coarse_row,
								   .level = level,
								   .direction = direction,
								   .face = face,
								   .target = coarse_neighbor,
								   .geometric_weight = area / distance,
								   .fine_coefficient_on_coarse_layout = false,
								   .coarse_fine = true});
			}
		}

		// Every face neighbor is already a column of the diffusion stencil;
		// the stencil neighbors keep that true for any coarse/fine stencil.
		for (auto i = first_connection; i < m_connections.size(); ++i) {
			m_irregular_columns.push_back(m_connections[i].column);
		}
		for (auto i = first_cf; i < m_cf_fluxes.size(); ++i) {
			auto const &flux = m_cf_fluxes[i];
			for (int e = flux.first_entry; e < flux.first_entry + flux.num_entries; ++e) {
				m_irregular_columns.push_back(m_cf_entries[e].column);
			}
		}
		for (auto i = first_stencil; i < m_stencil_neighbors.size(); ++i) {
			m_irregular_columns.push_back(m_stencil_neighbors[i].column);
		}
		auto const segment = m_irregular_columns.begin() + static_cast<std::ptrdiff_t>(first_column);
		std::sort(segment, m_irregular_columns.end());
		m_irregular_columns.erase(std::unique(segment, m_irregular_columns.end()), m_irregular_columns.end());

		m_irregular_connection_offset.push_back(m_connections.size());
		m_irregular_cf_offset.push_back(m_cf_fluxes.size());
		m_irregular_physical_offset.push_back(m_physical_faces.size());
		m_irregular_stencil_offset.push_back(m_stencil_neighbors.size());
		m_irregular_column_offset.push_back(m_irregular_columns.size());
	}
	BL_PROFILE_VAR_STOP(connections_timer);
}

void CompositeGridTopology::buildPattern()
{
	auto &w = *m_residual_workspace;
	Long const nlocal = localRows();
	Long const begin = m_partition[ParallelDescriptor::MyProc()];
	Long const nirregular = m_irregular_rows.size();
	int constexpr center = 2 * AMREX_SPACEDIM;

	// Row lengths (the irregular rows' from their host columns), offsets.
	Gpu::DeviceVector<Long> column_offset(m_irregular_column_offset.size());
	Gpu::copy(Gpu::hostToDevice, m_irregular_column_offset.begin(), m_irregular_column_offset.end(), column_offset.begin());
	Gpu::DeviceVector<Long> irregular_columns(m_irregular_columns.size());
	Gpu::copy(Gpu::hostToDevice, m_irregular_columns.begin(), m_irregular_columns.end(), irregular_columns.begin());
	auto const *irregular_rows = w.irregular_rows.data();
	auto const *offset = column_offset.data();
	auto const *columns_in = irregular_columns.data();
	auto *row_length = m_row_length.data();
	ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long irow) noexcept { row_length[irregular_rows[irow]] = offset[irow + 1] - offset[irow]; });
	w.row_offset.resize(nlocal + 1);
	auto *row_offset = w.row_offset.data();
	Long const nnz = Scan::PrefixSum<Long>(
	    nlocal, [=] AMREX_GPU_DEVICE(Long i) -> Long { return row_length[i]; }, [=] AMREX_GPU_DEVICE(Long i, Long const &s) { row_offset[i] = s; },
	    Scan::Type::exclusive, Scan::retSum);
	ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept { row_offset[nlocal] = nnz; });
	w.col_index.resize(nnz);
	auto *col_index = w.col_index.data();
	ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long irow) noexcept {
		Long const start = row_offset[irregular_rows[irow]];
		for (Long k = offset[irow]; k < offset[irow + 1]; ++k) {
			col_index[start + k - offset[irow]] = columns_in[k];
		}
	});

	// Per cell, the slots of the regular faces and of the diagonal: from a
	// sort of the (at most 2*AMREX_SPACEDIM + 1) columns of a regular row,
	// or a search of an irregular row's columns.
	auto *cells = w.cells.data();
	int const nlevels = numLevels();
	w.regular_slot.resize(nlevels);
	for (int level = 0; level < nlevels; ++level) {
		w.regular_slot[level] = std::make_unique<LongFabArray>(m_grids[level], m_dmap[level], 2 * AMREX_SPACEDIM + 1, 0);
		w.regular_slot[level]->setVal(static_cast<Long>(-1));
		for (MFIter mfi(*w.regular_slot[level]); mfi.isValid(); ++mfi) {
			auto const rows = m_row_ids[level]->const_array(mfi);
			auto const mask = w.regular_mask[level]->const_array(mfi);
			auto const columns = m_regular_column[level]->const_array(mfi);
			auto const slot = w.regular_slot[level]->array(mfi);
			ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				IntVect const iv(AMREX_D_DECL(i, j, k));
				int const m = mask(iv);
				if (m < 0) {
					return;
				}
				Long const row = rows(iv);
				Long const local_row = row - begin;
				Long const start = row_offset[local_row];
				Long const end = row_offset[local_row + 1];
				if (has_mask_bits(m, kIrregularRow)) {
					auto const find = [&](Long column) {
						Long s = start;
						while (s < end && col_index[s] != column) {
							++s;
						}
						return s;
					};
					for (int n = 0; n < 2 * AMREX_SPACEDIM; ++n) {
						if (has_mask_bits(m, mask_bit(n))) {
							slot(iv, n) = find(columns(iv, n));
						}
					}
					slot(iv, center) = find(row);
				} else {
					GpuArray<Long, 2 * AMREX_SPACEDIM + 1> column{};
					GpuArray<int, 2 * AMREX_SPACEDIM + 1> component{};
					column[0] = row;
					component[0] = center;
					for (int n = 0; n < 2 * AMREX_SPACEDIM; ++n) {
						column[n + 1] = columns(iv, n);
						component[n + 1] = n;
					}
					for (int a = 1; a <= 2 * AMREX_SPACEDIM; ++a) {
						Long const c = column[a];
						int const comp = component[a];
						int b = a;
						for (; b > 0 && column[b - 1] > c; --b) {
							column[b] = column[b - 1];
							component[b] = component[b - 1];
						}
						column[b] = c;
						component[b] = comp;
					}
					for (int a = 0; a <= 2 * AMREX_SPACEDIM; ++a) {
						col_index[start + a] = column[a];
						slot(iv, component[a]) = start + a;
					}
				}
				cells[local_row].diagonal_slot = slot(iv, center);
			});
		}
	}

	// The records' slots, from the irregular rows' first slots.
	Gpu::DeviceVector<Long> irregular_start_device(nirregular);
	{
		auto *out = irregular_start_device.data();
		ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long irow) noexcept { out[irow] = row_offset[irregular_rows[irow]]; });
	}
	Vector<Long> irregular_start(nirregular);
	Gpu::copy(Gpu::deviceToHost, irregular_start_device.begin(), irregular_start_device.end(), irregular_start.begin());
	Gpu::PinnedVector<Long> cf_slots;
	for (Long irow = 0; irow < nirregular; ++irow) {
		auto const first = m_irregular_columns.begin() + m_irregular_column_offset[irow];
		auto const last = m_irregular_columns.begin() + m_irregular_column_offset[irow + 1];
		auto const slot_of = [&](Long column) {
			auto const found = std::lower_bound(first, last, column);
			AMREX_ALWAYS_ASSERT(found != last && *found == column);
			return irregular_start[irow] + static_cast<Long>(found - first);
		};
		for (Long i = m_irregular_connection_offset[irow]; i < m_irregular_connection_offset[irow + 1]; ++i) {
			m_connections[i].matrix_slot = slot_of(m_connections[i].column);
		}
		for (Long i = m_irregular_stencil_offset[irow]; i < m_irregular_stencil_offset[irow + 1]; ++i) {
			m_stencil_neighbors[i].matrix_slot = slot_of(m_stencil_neighbors[i].column);
		}
		for (Long i = m_irregular_cf_offset[irow]; i < m_irregular_cf_offset[irow + 1]; ++i) {
			auto const &flux = m_cf_fluxes[i];
			for (int e = flux.first_entry; e < flux.first_entry + flux.num_entries; ++e) {
				auto &entry = m_cf_entries[e];
				entry.matrix_slot = slot_of(entry.column);
				cf_slots.push_back(entry.matrix_slot);
			}
		}
	}
	w.cf_slot.resize(nnz);
	auto *cf_slot = w.cf_slot.data();
	ParallelFor(nnz, [=] AMREX_GPU_DEVICE(Long i) noexcept { cf_slot[i] = 0; });
	Gpu::DeviceVector<Long> cf_slots_device(cf_slots.size());
	Gpu::copy(Gpu::hostToDevice, cf_slots.begin(), cf_slots.end(), cf_slots_device.begin());
	auto const *cf_slots_ptr = cf_slots_device.data();
	ParallelFor(static_cast<Long>(cf_slots.size()), [=] AMREX_GPU_DEVICE(Long i) noexcept { cf_slot[cf_slots_ptr[i]] = 1; });
	Gpu::streamSynchronize();

	// Only the workspace's device copies are kept.
	m_row_ids.clear();
	m_regular_column.clear();
	m_row_length.clear();
	m_irregular_columns.clear();
	m_irregular_columns.shrink_to_fit();
	m_irregular_column_offset.clear();
}

auto CompositeGridTopology::workspace() const -> CompositeGridTopology::ResidualWorkspace &
{
	// The rows, the pattern and the regular faces come from construction.
	auto &w = *m_residual_workspace;
	if (w.complete) {
		return w;
	}
	BL_PROFILE("FLD::composite_topology::workspace"); // NOLINT(misc-const-correctness)
	int const nlevels = numLevels();
	w.state.resize(nlevels);
	w.fine_state_on_coarse.resize(nlevels);
	w.coarse_state_on_fine.resize(nlevels);
	w.fine_b_on_coarse.resize(nlevels);
	for (int level = 0; level < nlevels; ++level) {
		w.state[level] = std::make_unique<MultiFab>(m_grids[level], m_dmap[level], 1, 1);
		if (level + 1 < nlevels) {
			w.fine_state_on_coarse[level] = std::make_unique<MultiFab>(m_refined_coarse[level], m_dmap[level], 1, fineStateGhost());
			for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
				BoxArray face_layout = m_refined_coarse[level];
				face_layout.convert(IntVect::TheDimensionVector(direction));
				w.fine_b_on_coarse[level][direction] = std::make_unique<MultiFab>(face_layout, m_dmap[level], 1, 0);
			}
		}
		if (level > 0) {
			BoxArray coarsened_fine = m_grids[level];
			coarsened_fine.coarsen(m_ref_ratio[level - 1]);
			w.coarse_state_on_fine[level] = std::make_unique<MultiFab>(coarsened_fine, m_dmap[level], 1, 2);
		}
	}

	// The irregular rows' records, already grouped by irregular row.
	Gpu::PinnedVector<DeviceConnection> connections;
	connections.reserve(m_connections.size());
	w.coarse_fine_connections = 0;
	for (Connection const &c : m_connections) {
		int source = static_cast<int>(StateSource::CoarseOnFine);
		if (!c.coarse_fine) {
			source = static_cast<int>(StateSource::SameLevel);
		} else if (c.fine_coefficient_on_coarse_layout) {
			source = static_cast<int>(StateSource::FineOnCoarse);
		}
		connections.push_back(DeviceConnection{.face = c.face,
						       .target = c.target,
						       .weight = c.geometric_weight,
						       .matrix_slot = c.matrix_slot,
						       .direction = c.direction,
						       .target_source = source,
						       .fine_coefficient = c.fine_coefficient_on_coarse_layout ? 1 : 0});
		w.coarse_fine_connections += c.coarse_fine ? 1 : 0;
	}
	Gpu::PinnedVector<DeviceCoarseFineFlux> cf_fluxes;
	cf_fluxes.reserve(m_cf_fluxes.size());
	for (CoarseFineFlux const &f : m_cf_fluxes) {
		cf_fluxes.push_back(DeviceCoarseFineFlux{.face = f.face,
							 .weight = f.geometric_weight,
							 .direction = f.direction,
							 .fine_coefficient = f.fine_coefficient_on_coarse_layout ? 1 : 0,
							 .first_entry = f.first_entry,
							 .num_entries = f.num_entries});
	}
	w.coarse_fine_connections += m_cf_fluxes.size();
	Gpu::PinnedVector<DeviceEntry> cf_entries;
	cf_entries.reserve(m_cf_entries.size());
	for (auto const &e : m_cf_entries) {
		cf_entries.push_back(DeviceEntry{.index = e.index, .weight = e.weight, .matrix_slot = e.matrix_slot, .source = static_cast<int>(e.source)});
	}
	Gpu::PinnedVector<DevicePhysicalFace> physical_faces;
	physical_faces.reserve(m_physical_faces.size());
	for (PhysicalFace const &f : m_physical_faces) {
		physical_faces.push_back(DevicePhysicalFace{
		    .face = f.face, .exterior = f.exterior, .area = f.area, .distance = f.distance, .direction = f.direction, .side = f.side});
	}
	Gpu::PinnedVector<DeviceStencilNeighbor> stencil_neighbors;
	stencil_neighbors.reserve(m_stencil_neighbors.size());
	for (StencilNeighbor const &n : m_stencil_neighbors) {
		stencil_neighbors.push_back(DeviceStencilNeighbor{.matrix_slot = n.matrix_slot, .fraction = n.fraction, .component = n.component});
	}
	auto copy = [](auto &device, auto const &host) {
		device.resize(host.size());
		if (!host.empty()) {
			Gpu::copyAsync(Gpu::hostToDevice, host.begin(), host.end(), device.begin());
		}
	};
	copy(w.irregular_connection_offset, m_irregular_connection_offset);
	copy(w.irregular_connections, connections);
	copy(w.irregular_cf_offset, m_irregular_cf_offset);
	copy(w.cf_fluxes, cf_fluxes);
	copy(w.cf_entries, cf_entries);
	copy(w.irregular_physical_offset, m_irregular_physical_offset);
	copy(w.physical_faces, physical_faces);
	copy(w.irregular_stencil_offset, m_irregular_stencil_offset);
	copy(w.irregular_stencil_neighbors, stencil_neighbors);
	w.fields.resize(w.box_offset[nlevels]);
	Gpu::streamSynchronize();
	w.complete = true;
	return w;
}

auto CompositeGridTopology::deviceCells() const -> CompositeGridTopology::DeviceCell const * { return workspace().cells.data(); }

auto CompositeGridTopology::boxOffset(int level) const -> int { return workspace().box_offset[level]; }

auto CompositeGridTopology::localBoxes() const -> int { return workspace().box_offset[numLevels()]; }

void CompositeGridTopology::exchangeFineCoefficients(ABecCoefficients const &coefficients) const
{
	std::vector<CompositeExchange::Op> ops;
	fineCoefficientOps(coefficients, ops);
	if (ops.empty()) {
		return;
	}
	BL_PROFILE("FLD::composite_fine_coefficient_exchange"); // NOLINT(misc-const-correctness)
	m_exchange->execute(ops);
}

void CompositeGridTopology::fineCoefficientOps(ABecCoefficients const &coefficients, std::vector<CompositeExchange::Op> &ops) const
{
	if (coefficients.bcoef_generation >= 0 && coefficients.bcoef_generation == m_fine_b_generation && coefficients.bcoef == m_fine_b_source) {
		return;
	}
	auto &w = workspace();
	if (!m_exchange) {
		m_exchange = std::make_unique<CompositeExchange>();
	}
	for (int level = 0; level + 1 < numLevels(); ++level) {
		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			auto &dst = *w.fine_b_on_coarse[level][direction];
			// Uncovered faces must stay zero.
			dst.setVal(static_cast<Real>(0));
			ops.push_back(CompositeExchange::parallelCopy(dst, *coefficients.bcoef[level + 1][direction], 0, 0, 1, IntVect(0), IntVect(0),
								      m_geom[level + 1].periodicity()));
		}
	}
	m_fine_b_source = coefficients.bcoef;
	m_fine_b_generation = coefficients.bcoef_generation;
}

void CompositeGridTopology::fillFieldTable(ABecCoefficients const &coefficients, Vector<MultiFab const *> const &state, Vector<MultiFab const *> const &rhs,
					   Vector<MultiFab *> const &output, Vector<MultiFab const *> const &stencil) const
{
	auto &w = workspace();
	int const nlevels = numLevels();
	bool const have_level_bc = static_cast<int>(coefficients.level_bc.size()) == nlevels;
	bool const have_robin = static_cast<int>(coefficients.robin.a.size()) == nlevels;
	Gpu::PinnedVector<BoxFields> fields(w.fields.size());
	for (int level = 0; level < nlevels; ++level) {
		for (MFIter mfi(*w.state[level]); mfi.isValid(); ++mfi) {
			BoxFields f{};
			if (!state.empty()) {
				f.state = w.state[level]->const_array(mfi);
			}
			if (!rhs.empty()) {
				f.rhs = rhs[level]->const_array(mfi);
			}
			if (!output.empty()) {
				f.output = output[level]->array(mfi);
			}
			if (!stencil.empty()) {
				f.stencil = stencil[level]->const_array(mfi);
			}
			f.acoef = coefficients.acoef[level]->const_array(mfi);
			if (level + 1 < nlevels) {
				if (!state.empty()) {
					f.fine_on_coarse = w.fine_state_on_coarse[level]->const_array(mfi);
				}
				for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
					f.fine_bcoef[direction] = w.fine_b_on_coarse[level][direction]->const_array(mfi);
				}
			}
			if (level > 0 && !state.empty()) {
				f.coarse_on_fine = w.coarse_state_on_fine[level]->const_array(mfi);
			}
			if (have_level_bc) {
				f.level_bc = coefficients.level_bc[level]->const_array(mfi);
			}
			if (have_robin) {
				f.robin_a = coefficients.robin.a[level]->const_array(mfi);
				f.robin_b = coefficients.robin.b[level]->const_array(mfi);
				f.robin_f = coefficients.robin.f[level]->const_array(mfi);
			}
			for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
				f.bcoef[direction] = coefficients.bcoef[level][direction]->const_array(mfi);
			}
			fields[w.box_offset[level] + mfi.LocalIndex()] = f;
		}
	}
	Gpu::copyAsync(Gpu::hostToDevice, fields.begin(), fields.end(), w.fields.begin());
	// The pinned staging buffer is freed on return, and the arena hands it out again at once (a
	// later table can overwrite it on the host before this copy runs): wait for the copy.
	Gpu::streamSynchronize();
}

namespace
{

// 0 Neumann, 1 Dirichlet, 2 Robin, by face 2 * direction + side; periodic
// faces are not physical.
auto boundary_codes(ABecCoefficients const &coefficients, int nlevels) -> GpuArray<int, 2 * AMREX_SPACEDIM>
{
	bool const have_level_bc = static_cast<int>(coefficients.level_bc.size()) == nlevels;
	bool const have_robin = static_cast<int>(coefficients.robin.a.size()) == nlevels;
	GpuArray<int, 2 * AMREX_SPACEDIM> boundary{};
	for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
		for (int side = 0; side < 2; ++side) {
			LinOpBCType const type = side == 0 ? coefficients.lobc[direction] : coefficients.hibc[direction];
			int code = 0;
			if (type == LinOpBCType::Dirichlet) {
				code = 1;
			} else if (is_robin(type)) {
				code = 2;
			}
			AMREX_ALWAYS_ASSERT(code != 1 || have_level_bc);
			AMREX_ALWAYS_ASSERT(code != 2 || have_robin);
			boundary[2 * direction + side] = code;
		}
	}
	return boundary;
}

} // namespace

void CompositeGridTopology::residualWithoutAssembly(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &state,
						    Vector<MultiFab const *> const &rhs, ABecCoefficients const &coefficients)
{
	BL_PROFILE("FLD::composite_residual_without_assembly"); // NOLINT(misc-const-correctness)
	Real const ascalar = coefficients.ascalar;
	Real const bscalar = coefficients.bscalar;
	int const nlevels = numLevels();
	AMREX_ALWAYS_ASSERT(static_cast<int>(state.size()) == nlevels && static_cast<int>(rhs.size()) == nlevels &&
			    static_cast<int>(output.size()) == nlevels && static_cast<int>(coefficients.acoef.size()) == nlevels &&
			    static_cast<int>(coefficients.bcoef.size()) == nlevels);
	auto const boundary = boundary_codes(coefficients, nlevels);
	auto &w = workspace();

	// The state with its halo, and the coarse/fine exchanges.
	// One exchange: the halos, the coarse/fine state copies (which read only valid cells, which
	// the halo fills do not write) and the fine face coefficients.
	{
		BL_PROFILE("FLD::residual::exchange"); // NOLINT(misc-const-correctness)
		std::vector<CompositeExchange::Op> ops;
		for (int level = 0; level < nlevels; ++level) {
			MultiFab::Copy(*w.state[level], *state[level], 0, 0, 1, 0);
			ops.push_back(CompositeExchange::fillBoundary(*w.state[level], 0, 1, w.state[level]->nGrowVect(), m_geom[level].periodicity()));
		}
		for (int level = 0; level + 1 < nlevels; ++level) {
			w.fine_state_on_coarse[level]->setVal(static_cast<Real>(0));
			ops.push_back(CompositeExchange::parallelCopy(*w.fine_state_on_coarse[level], *w.state[level + 1], 0, 0, 1, IntVect(0),
								      IntVect(fineStateGhost()), m_geom[level + 1].periodicity()));
			w.coarse_state_on_fine[level + 1]->setVal(static_cast<Real>(0));
			ops.push_back(CompositeExchange::parallelCopy(*w.coarse_state_on_fine[level + 1], *w.state[level], 0, 0, 1, IntVect(0), IntVect(2),
								      m_geom[level].periodicity()));
		}
		fineCoefficientOps(coefficients, ops);
		if (!m_exchange) {
			m_exchange = std::make_unique<CompositeExchange>();
		}
		m_exchange->execute(ops);
	}
	fillFieldTable(coefficients, state, rhs, output, {});

	// The reaction, the right-hand side and the regular faces: a 7-point
	// stencil per box, with the fields as kernel arguments.
	{
		BL_PROFILE("FLD::residual::regular"); // NOLINT(misc-const-correctness)
		for (int level = 0; level < nlevels; ++level) {
			auto const dx = m_geom[level].CellSizeArray();
			GpuArray<Real, AMREX_SPACEDIM> idx2{};
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				idx2[d] = bscalar / (dx[d] * dx[d]);
			}
			for (MFIter mfi(*w.state[level]); mfi.isValid(); ++mfi) {
				auto const phi = w.state[level]->const_array(mfi);
				auto const a = coefficients.acoef[level]->const_array(mfi);
				auto const r = rhs[level]->const_array(mfi);
				auto const mask = w.regular_mask[level]->const_array(mfi);
				auto const out = output[level]->array(mfi);
				GpuArray<Array4<Real const>, AMREX_SPACEDIM> b{};
				for (int d = 0; d < AMREX_SPACEDIM; ++d) {
					b[d] = coefficients.bcoef[level][d]->const_array(mfi);
				}
				ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
					int const m = mask(i, j, k);
					if (m < 0) {
						return;
					} // covered: no row
					IntVect const c(AMREX_D_DECL(i, j, k));
					Real const p = phi(c);
					Real result = ascalar * a(c) * p - r(c);
					for (int d = 0; d < AMREX_SPACEDIM; ++d) {
						IntVect const e = IntVect::TheDimensionVector(d);
						if (has_mask_bits(m, mask_bit(2 * d))) {
							result += idx2[d] * b[d](c) * (p - phi(c - e));
						}
						if (has_mask_bits(m, mask_bit(2 * d + 1))) {
							result += idx2[d] * b[d](c + e) * (p - phi(c + e));
						}
					}
					out(c) = result;
				});
			}
		}
	}

	BL_PROFILE("FLD::residual::rows"); // NOLINT(misc-const-correctness)
	auto const *cells = w.cells.data();
	auto const *irregular_rows = w.irregular_rows.data();
	auto const *connection_offset = w.irregular_connection_offset.data();
	auto const *connections = w.irregular_connections.data();
	auto const *cf_offset = w.irregular_cf_offset.data();
	auto const *cf_fluxes = w.cf_fluxes.data();
	auto const *cf_entries = w.cf_entries.data();
	auto const *physical_offset = w.irregular_physical_offset.data();
	auto const *physical_faces = w.physical_faces.data();
	auto const *box_fields = w.fields.data();
	int constexpr same_level = static_cast<int>(StateSource::SameLevel);
	int constexpr fine_on_coarse = static_cast<int>(StateSource::FineOnCoarse);
	Long const nirregular = static_cast<Long>(w.irregular_rows.size());
	ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long irow) noexcept {
		Long const row = irregular_rows[irow];
		DeviceCell const cell = cells[row];
		BoxFields const &f = box_fields[cell.box];
		Real const phi = f.state(cell.index);
		auto const values = [&](int source) -> Array4<Real const> const & {
			if (source == same_level) {
				return f.state;
			}
			if (source == fine_on_coarse) {
				return f.fine_on_coarse;
			}
			return f.coarse_on_fine;
		};
		auto const face_coefficient = [&](int fine, int direction, IntVect const &face) {
			return fine != 0 ? f.fine_bcoef[direction](face) : f.bcoef[direction](face);
		};
		Real result = static_cast<Real>(0);
		for (Long i = connection_offset[irow]; i < connection_offset[irow + 1]; ++i) {
			DeviceConnection const &c = connections[i];
			Real const k = bscalar * face_coefficient(c.fine_coefficient, c.direction, c.face) * c.weight;
			result += k * (phi - values(c.target_source)(c.target));
		}
		for (Long i = cf_offset[irow]; i < cf_offset[irow + 1]; ++i) {
			DeviceCoarseFineFlux const &flux = cf_fluxes[i];
			Real const k = bscalar * face_coefficient(flux.fine_coefficient, flux.direction, flux.face) * flux.weight;
			Real sum = static_cast<Real>(0);
			for (int e = flux.first_entry; e < flux.first_entry + flux.num_entries; ++e) {
				DeviceEntry const &entry = cf_entries[e];
				sum += entry.weight * values(entry.source)(entry.index);
			}
			result += k * sum;
		}
		for (Long i = physical_offset[irow]; i < physical_offset[irow + 1]; ++i) {
			DevicePhysicalFace const &p = physical_faces[i];
			int const type = boundary[2 * p.direction + (p.side < 0 ? 0 : 1)];
			if (type == 0) {
				continue;
			}
			Real const k = f.bcoef[p.direction](p.face);
			if (type == 1) {
				result += bscalar * k * p.area / p.distance * (phi - f.level_bc(p.exterior));
			} else {
				Real const aa = f.robin_a(p.exterior);
				Real const bb = f.robin_b(p.exterior);
				Real const ff = f.robin_f(p.exterior);
				result += bscalar * k * p.area / (bb + aa * p.distance) * (aa * phi - ff);
			}
		}
		f.output(cell.index) += result / cell.volume;
	});
	Gpu::streamSynchronize();
}

auto CompositeGridTopology::assemble(ABecCoefficients const &coefficients, Vector<MultiFab const *> const &stencil, bool require_m_matrix) const
    -> CompositeGridTopology::NumericalAssembly
{
	BL_PROFILE("FLD::composite_assembly"); // NOLINT(misc-const-correctness)
	Real const ascalar = coefficients.ascalar;
	Real const bscalar = coefficients.bscalar;
	int const nlevels = numLevels();
	AMREX_ALWAYS_ASSERT(static_cast<int>(coefficients.acoef.size()) == nlevels && static_cast<int>(coefficients.bcoef.size()) == nlevels);
	bool const have_stencil = !stencil.empty();
	if (have_stencil) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(stencil.size()) == nlevels, "A stencil correction needs one field per level");
		for (auto const *field : stencil) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(field != nullptr && field->nComp() == 2 * AMREX_SPACEDIM + 1,
							 "A stencil correction needs 2*AMREX_SPACEDIM + 1 components");
		}
	}
	auto const boundary = boundary_codes(coefficients, nlevels);
	auto &w = workspace();
	exchangeFineCoefficients(coefficients);
	fillFieldTable(coefficients, {}, {}, {}, stencil);

	NumericalAssembly result;
	Long const nnz = static_cast<Long>(w.col_index.size());
	result.matrix.mat.resize(nnz);
	result.matrix.col_index.resize(nnz);
	result.matrix.row_offset.resize(w.row_offset.size());
	result.matrix.nnz = nnz;
	if (nnz > 0) {
		Gpu::copyAsync(Gpu::deviceToDevice, w.col_index.begin(), w.col_index.end(), result.matrix.col_index.begin());
	}
	Gpu::copyAsync(Gpu::deviceToDevice, w.row_offset.begin(), w.row_offset.end(), result.matrix.row_offset.begin());
	result.boundary_rhs.resize(localRows());
	auto *mat = result.matrix.mat.data();
	auto *boundary_rhs = result.boundary_rhs.data();
	ParallelFor(nnz, [=] AMREX_GPU_DEVICE(Long i) noexcept { mat[i] = 0; });
	ParallelFor(localRows(), [=] AMREX_GPU_DEVICE(Long i) noexcept { boundary_rhs[i] = 0; });

	auto const *cells = w.cells.data();
	auto const *row_offset = w.row_offset.data();
	auto const *cf_slot = w.cf_slot.data();
	auto const *cf_offset = w.irregular_cf_offset.data();
	auto const *cf_fluxes = w.cf_fluxes.data();
	auto const *cf_entries = w.cf_entries.data();
	auto const *physical_offset = w.irregular_physical_offset.data();
	auto const *physical_faces = w.physical_faces.data();
	auto const *box_fields = w.fields.data();
	int constexpr center = 2 * AMREX_SPACEDIM;
	Real const huge = std::numeric_limits<Real>::max();

	// The regular faces as a 7-point stencil per box (the fields as kernel
	// arguments), then the irregular rows' other terms.  Each kernel adds
	// to its rows' slots.
	for (int level = 0; level < nlevels; ++level) {
		auto const dx = m_geom[level].CellSizeArray();
		Real const volume = cell_volume(m_geom[level]);
		GpuArray<Real, AMREX_SPACEDIM> kscale{};
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			kscale[d] = bscalar * volume / (dx[d] * dx[d]);
		}
		for (MFIter mfi(*w.regular_mask[level]); mfi.isValid(); ++mfi) {
			auto const acoef = coefficients.acoef[level]->const_array(mfi);
			auto const mask = w.regular_mask[level]->const_array(mfi);
			auto const slot = w.regular_slot[level]->const_array(mfi);
			Array4<Real const> st{};
			if (have_stencil) {
				st = stencil[level]->const_array(mfi);
			}
			GpuArray<Array4<Real const>, AMREX_SPACEDIM> b{};
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				b[d] = coefficients.bcoef[level][d]->const_array(mfi);
			}
			ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
				int const m = mask(i, j, k);
				if (m < 0) {
					return;
				}
				IntVect const c(AMREX_D_DECL(i, j, k));
				Real diagonal = ascalar * acoef(c) * volume;
				for (int d = 0; d < AMREX_SPACEDIM; ++d) {
					IntVect const e = IntVect::TheDimensionVector(d);
					for (int side = 0; side < 2; ++side) {
						int const bit = 2 * d + side;
						if (!has_mask_bits(m, mask_bit(bit))) {
							continue;
						}
						Real const kf = kscale[d] * b[d](side == 0 ? c : c + e);
						diagonal += kf;
						Real off = -kf;
						if (have_stencil) {
							off += volume * st(c, bit);
						}
						mat[slot(c, bit)] += off;
					}
				}
				if (have_stencil) {
					diagonal += volume * st(c, center);
				}
				mat[slot(c, center)] += diagonal;
			});
		}
	}
	auto const *irregular_rows = w.irregular_rows.data();
	auto const *irregular_connection_offset = w.irregular_connection_offset.data();
	auto const *irregular_connections = w.irregular_connections.data();
	auto const *irregular_stencil_offset = w.irregular_stencil_offset.data();
	auto const *irregular_stencil_neighbors = w.irregular_stencil_neighbors.data();
	Long const nirregular = static_cast<Long>(w.irregular_rows.size());
	ParallelFor(nirregular, [=] AMREX_GPU_DEVICE(Long irow) noexcept {
		Long const row = irregular_rows[irow];
		DeviceCell const cell = cells[row];
		BoxFields const &f = box_fields[cell.box];
		auto const face_coefficient = [&](int fine, int direction, IntVect const &face) {
			return fine != 0 ? f.fine_bcoef[direction](face) : f.bcoef[direction](face);
		};
		Real diagonal = static_cast<Real>(0);
		for (Long i = irregular_connection_offset[irow]; i < irregular_connection_offset[irow + 1]; ++i) {
			DeviceConnection const &c = irregular_connections[i];
			Real const kf = bscalar * face_coefficient(c.fine_coefficient, c.direction, c.face) * c.weight;
			diagonal += kf;
			mat[c.matrix_slot] -= kf;
		}
		for (Long i = cf_offset[irow]; i < cf_offset[irow + 1]; ++i) {
			DeviceCoarseFineFlux const &flux = cf_fluxes[i];
			Real const kf = bscalar * face_coefficient(flux.fine_coefficient, flux.direction, flux.face) * flux.weight;
			for (int e = flux.first_entry; e < flux.first_entry + flux.num_entries; ++e) {
				mat[cf_entries[e].matrix_slot] += kf * cf_entries[e].weight;
			}
		}
		for (Long i = physical_offset[irow]; i < physical_offset[irow + 1]; ++i) {
			DevicePhysicalFace const &p = physical_faces[i];
			int const type = boundary[2 * p.direction + (p.side < 0 ? 0 : 1)];
			if (type == 0) {
				continue;
			}
			Real const kf = f.bcoef[p.direction](p.face);
			if (type == 1) {
				Real const c = bscalar * kf * p.area / p.distance;
				diagonal += c;
				boundary_rhs[row] += c * f.level_bc(p.exterior);
			} else {
				Real const aa = f.robin_a(p.exterior);
				Real const bb = f.robin_b(p.exterior);
				Real const ff = f.robin_f(p.exterior);
				Real const scale = bscalar * kf * p.area / (bb + aa * p.distance);
				diagonal += scale * aa;
				boundary_rhs[row] += scale * ff;
			}
		}
		if (have_stencil) {
			for (Long i = irregular_stencil_offset[irow]; i < irregular_stencil_offset[irow + 1]; ++i) {
				DeviceStencilNeighbor const &n = irregular_stencil_neighbors[i];
				mat[n.matrix_slot] += cell.volume * n.fraction * f.stencil(cell.index, n.component);
			}
		}
		mat[cell.diagonal_slot] += diagonal;
	});

	// The checks of an M-matrix: per row, the reaction diagonal, the smallest
	// face coefficient around the cell (which must not be negative), the
	// diagonal, and the largest off-diagonal overall and outside coarse/fine
	// slots.
	Real minimum_reaction = static_cast<Real>(0);
	Real minimum_coefficient = static_cast<Real>(0);
	Real maximum_plain_off_diagonal = static_cast<Real>(0);
	if (require_m_matrix) {
		ReduceOps<ReduceOpMin, ReduceOpMin, ReduceOpMin, ReduceOpMax, ReduceOpMax> reduce_op;
		ReduceData<Real, Real, Real, Real, Real> reduce_data(reduce_op);
		using Tuple = typename decltype(reduce_data)::Type;
		reduce_op.eval(localRows(), reduce_data, [=] AMREX_GPU_DEVICE(Long row) noexcept -> Tuple {
			DeviceCell const cell = cells[row];
			BoxFields const &f = box_fields[cell.box];
			Real minimum_k = huge;
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				IntVect const e = IntVect::TheDimensionVector(d);
				minimum_k = amrex::min(minimum_k, amrex::min(bscalar * f.bcoef[d](cell.index), bscalar * f.bcoef[d](cell.index + e)));
			}
			Real maximum_off_diagonal = std::numeric_limits<Real>::lowest();
			Real maximum_plain = std::numeric_limits<Real>::lowest();
			for (Long slot = row_offset[row]; slot < row_offset[row + 1]; ++slot) {
				if (slot == cell.diagonal_slot) {
					continue;
				}
				maximum_off_diagonal = amrex::max(maximum_off_diagonal, mat[slot]);
				if (cf_slot[slot] == 0) {
					maximum_plain = amrex::max(maximum_plain, mat[slot]);
				}
			}
			return {ascalar * f.acoef(cell.index) * cell.volume, minimum_k, mat[cell.diagonal_slot], maximum_off_diagonal, maximum_plain};
		});
		auto const values = reduce_data.value(reduce_op);
		minimum_reaction = amrex::get<0>(values);
		minimum_coefficient = amrex::get<1>(values);
		result.local_minimum_diagonal = amrex::get<2>(values);
		result.local_maximum_off_diagonal = amrex::get<3>(values);
		maximum_plain_off_diagonal = amrex::get<4>(values);
	}
	result.local_coarse_fine_connections = w.coarse_fine_connections;
	if (localRows() > 0 && require_m_matrix) {
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(minimum_reaction >= Real(0), "CompositeGridTopology assembled a negative reaction diagonal");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(minimum_coefficient >= Real(0), "CompositeGridTopology assembled a negative face coefficient");
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(result.local_minimum_diagonal > Real(0), "CompositeGridTopology assembled a nonpositive diagonal");
		// The Hypre stencil's interpolation has negative weights.
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(maximum_plain_off_diagonal <= Real(1.e-14), "CompositeGridTopology assembled a positive off-diagonal");
	} else {
		result.local_minimum_diagonal = huge;
		result.local_maximum_off_diagonal = std::numeric_limits<Real>::lowest();
	}
	return result;
}

auto CompositeGridTopology::numLevels() const noexcept -> int { return static_cast<int>(m_geom.size()); }

auto CompositeGridTopology::geometry() const noexcept -> Vector<Geometry> const & { return m_geom; }

auto CompositeGridTopology::grids() const noexcept -> Vector<BoxArray> const & { return m_grids; }

auto CompositeGridTopology::dmap() const noexcept -> Vector<DistributionMapping> const & { return m_dmap; }

auto CompositeGridTopology::refRatio() const noexcept -> Vector<IntVect> const & { return m_ref_ratio; }

auto CompositeGridTopology::partition() const noexcept -> AlgPartition const & { return m_partition; }

auto CompositeGridTopology::globalRows() const noexcept -> Long { return m_partition.numGlobalRows(); }

auto CompositeGridTopology::coarseFineStencil() const noexcept -> CoarseFineStencil { return m_cf_stencil; }

auto CompositeGridTopology::fineStateGhost() const noexcept -> int
{
	// The Hypre stencil reaches the second fine cell from the interface.
	return m_cf_stencil == CoarseFineStencil::Hypre ? 2 : 1;
}

auto CompositeGridTopology::localRows() const noexcept -> Long
{
	int const myproc = ParallelDescriptor::MyProc();
	return m_partition[myproc + 1] - m_partition[myproc];
}

} // namespace quokka::fld
