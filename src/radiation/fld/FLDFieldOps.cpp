#include "FLDFieldOps.H"
#include "CompositeExchange.H"

#include <AMReX.H>
#include <AMReX_BCRec.H>
#include <AMReX_BC_TYPES.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interpolater.H>
#include <AMReX_MFInterpolater.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Reduce.H>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

// Whether `first` and `second` have the same layout (the order does not matter).
void assert_compatible(LevelData const &first, LevelData const &second)
{
	AMREX_ALWAYS_ASSERT(first.size() == second.size());
	for (int level = 0; level < static_cast<int>(first.size()); ++level) {
		AMREX_ALWAYS_ASSERT(first[level] != nullptr && second[level] != nullptr);
		AMREX_ALWAYS_ASSERT(first[level]->boxArray() == second[level]->boxArray());
		AMREX_ALWAYS_ASSERT(first[level]->DistributionMap() == second[level]->DistributionMap());
		AMREX_ALWAYS_ASSERT(first[level]->nComp() == second[level]->nComp());
	}
}

auto cell_volume(Geometry const &geometry) noexcept -> Real
{
	auto const dx = geometry.CellSizeArray();
	return AMREX_D_TERM(dx[0], *dx[1], *dx[2]);
}

} // namespace

auto make_cell_data(DiffusionHierarchy const &hierarchy, int ncomp, int nghost) -> LevelData
{
	AMREX_ALWAYS_ASSERT(ncomp > 0 && nghost >= 0);
	LevelData result(hierarchy.geom.size());
	for (int level = 0; level < static_cast<int>(result.size()); ++level) {
		result[level] = std::make_unique<MultiFab>(hierarchy.grids[level], hierarchy.dmap[level], ncomp, nghost);
	}
	return result;
}

auto make_face_data(DiffusionHierarchy const &hierarchy, int ncomp, int nghost) -> FaceData
{
	AMREX_ALWAYS_ASSERT(ncomp > 0 && nghost >= 0);
	FaceData result(hierarchy.geom.size());
	for (int level = 0; level < static_cast<int>(result.size()); ++level) {
		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			BoxArray face_grids = hierarchy.grids[level];
			face_grids.convert(IntVect::TheDimensionVector(direction));
			result[level][direction] = std::make_unique<MultiFab>(face_grids, hierarchy.dmap[level], ncomp, nghost);
		}
	}
	return result;
}

auto clone_level_data(LevelData const &source) -> LevelData
{
	LevelData result(source.size());
	for (int level = 0; level < static_cast<int>(source.size()); ++level) {
		AMREX_ALWAYS_ASSERT(source[level] != nullptr);
		result[level] =
		    std::make_unique<MultiFab>(source[level]->boxArray(), source[level]->DistributionMap(), source[level]->nComp(), source[level]->nGrowVect());
		// Identical layouts allow a full copy of every valid and ghost cell.
		MultiFab::Copy(*result[level], *source[level], 0, 0, source[level]->nComp(), source[level]->nGrowVect());
	}
	return result;
}

void copy_level_data(LevelData &destination, LevelData const &source, int nghost)
{
	assert_compatible(destination, source);
	for (int level = 0; level < static_cast<int>(source.size()); ++level) {
		AMREX_ALWAYS_ASSERT(nghost <= destination[level]->nGrow() && nghost <= source[level]->nGrow());
		MultiFab::Copy(*destination[level], *source[level], 0, 0, source[level]->nComp(), nghost);
	}
}

void copy_level_data_with_ghosts(LevelData &destination, LevelData const &source)
{
	assert_compatible(destination, source);
	for (int level = 0; level < static_cast<int>(source.size()); ++level) {
		int const nghost = source[level]->nGrow();
		AMREX_ALWAYS_ASSERT(nghost <= destination[level]->nGrow());
		MultiFab::Copy(*destination[level], *source[level], 0, 0, source[level]->nComp(), nghost);
	}
}

void set_level_data(LevelData &data, Real value)
{
	for (auto &field : data) {
		AMREX_ALWAYS_ASSERT(field != nullptr);
		field->setVal(value);
	}
}

void lincomb_level_data(LevelData &destination, Real a, LevelData const &lhs, Real b, LevelData const &rhs)
{
	assert_compatible(destination, lhs);
	assert_compatible(lhs, rhs);
	for (int level = 0; level < static_cast<int>(lhs.size()); ++level) {
		MultiFab::LinComb(*destination[level], a, *lhs[level], 0, b, *rhs[level], 0, 0, lhs[level]->nComp(), 0);
	}
}

void saxpy_level_data(LevelData &destination, Real a, LevelData const &source)
{
	assert_compatible(destination, source);
	for (int level = 0; level < static_cast<int>(source.size()); ++level) {
		MultiFab::Saxpy(*destination[level], a, *source[level], 0, 0, source[level]->nComp(), 0);
	}
}

namespace
{

auto boundary_records_of(Geometry const &geom, int ncomp) -> Vector<BCRec>
{
	Vector<BCRec> records(ncomp);
	for (auto &record : records) {
		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			int const type = geom.isPeriodic(direction) ? BCType::int_dir : BCType::foextrap;
			record.setLo(direction, type);
			record.setHi(direction, type);
		}
	}
	return records;
}

using BoundaryFill = PhysBCFunct<GpuBndryFuncFab<FabFillNoOp>>;

// The ghost fill with AMReX's FillPatch, one level and one exchange at a time: the reference for
// CompositeGhostFill (see fld.check_ghost_fill).
void fill_level_ghosts_amrex(LevelData &data, DiffusionHierarchy const &hierarchy)
{
	AMREX_ALWAYS_ASSERT(data.size() == hierarchy.geom.size());
	// Same-level and periodic ghost cells are copied, coarse/fine ghost cells
	// interpolated (conservative linear, one fused launch per level), and
	// ghost cells outside the domain extrapolated from the nearest valid
	// cell (first-order, BCType::foextrap).
	for (int level = 0; level < static_cast<int>(data.size()); ++level) {
		MultiFab &field = *data[level];
		int const nghost = field.nGrow();
		if (nghost == 0) {
			continue;
		}
		Vector<BCRec> boundary_records = boundary_records_of(hierarchy.geom[level], field.nComp());
		BoundaryFill fine_boundary(hierarchy.geom[level], boundary_records, GpuBndryFuncFab<FabFillNoOp>(FabFillNoOp{}));
		Vector<MultiFab *> const fine_source{&field};
		Vector<Real> const times{static_cast<Real>(0)};
		if (level == 0) {
			BL_PROFILE("FLD::fill_level_ghosts::fill_patch_single_level"); // NOLINT(misc-const-correctness)
			FillPatchSingleLevel(field, IntVect(nghost), static_cast<Real>(0), fine_source, times, 0, 0, field.nComp(), hierarchy.geom[level],
					     fine_boundary, 0);
			continue;
		}
		BL_PROFILE("FLD::fill_level_ghosts::fill_patch_two_levels"); // NOLINT(misc-const-correctness)
		BoundaryFill coarse_boundary(hierarchy.geom[level - 1], boundary_records, GpuBndryFuncFab<FabFillNoOp>(FabFillNoOp{}));
		Vector<MultiFab *> const coarse_source{data[level - 1].get()};
		FillPatchTwoLevels(field, IntVect(nghost), static_cast<Real>(0), coarse_source, times, fine_source, times, 0, 0, field.nComp(),
				   hierarchy.geom[level - 1], hierarchy.geom[level], coarse_boundary, 0, fine_boundary, 0, hierarchy.ref_ratio[level - 1],
				   // Through the base, so that AMReX dispatches to the
				   // MultiFab interpolation at run time.
				   static_cast<InterpBase *>(&mf_cell_cons_interp), boundary_records, 0);
	}
}

// The cells of a field outside the domain (and outside its periodic images), each set to the cell
// nearest it inside the domain: what PhysBCFunct<GpuBndryFuncFab> does with BCType::foextrap
// (faces from the boundary cells, then edges and corners from the faces), in one kernel for all
// boxes instead of a few launches and host-to-device copies per box.
class OutsideCells
{
      public:
	void define(MultiFab &mf, Geometry const &geom, IntVect const &nghost)
	{
		Box const domain = geom.Domain();
		Box gdomain = domain;
		IntVect periodic(0);
		for (int d = 0; d < AMREX_SPACEDIM; ++d) {
			if (geom.isPeriodic(d)) {
				gdomain.grow(d, nghost[d]);
				periodic[d] = 1;
			}
		}
		std::vector<Tag> host;
		std::vector<Long> host_start;
		Long n = 0;
		for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
			Box const gbx = amrex::grow(mfi.validbox(), nghost);
			if (gdomain.contains(gbx)) {
				continue;
			}
			for (Box const &b : amrex::boxDiff(gbx, gdomain)) {
				host.push_back(Tag{mf.array(mfi), b});
				host_start.push_back(n);
				n += b.numPts();
			}
		}
		host_start.push_back(n);
		m_ncells = n;
		m_domain = domain;
		m_periodic = periodic;
		m_tags.resize(host.size());
		m_start.resize(host_start.size());
		if (!host.empty()) {
			Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), m_tags.begin());
		}
		Gpu::copy(Gpu::hostToDevice, host_start.begin(), host_start.end(), m_start.begin());
	}

	void run(int ncomp) const
	{
		if (m_ncells == 0) {
			return;
		}
		Tag const *t = m_tags.data();
		Long const *s = m_start.data();
		int const ntags = static_cast<int>(m_tags.size());
		Box const domain = m_domain;
		IntVect const periodic = m_periodic;
		ParallelFor(m_ncells, [=] AMREX_GPU_DEVICE(Long idx) noexcept {
			int lo = 0;
			int hi = ntags - 1;
			while (lo < hi) {
				int const mid = (lo + hi + 1) / 2;
				if (s[mid] <= idx) {
					lo = mid;
				} else {
					hi = mid - 1;
				}
			}
			Tag const &tag = t[lo];
			Long const r = idx - s[lo];
			IntVect const len = tag.box.length();
			Long const plane = static_cast<Long>(len[0]) * len[1];
			int const k = static_cast<int>(r / plane);
			Long const rem = r - k * plane;
			int const j = static_cast<int>(rem / len[0]);
			int const i = static_cast<int>(rem - static_cast<Long>(j) * len[0]);
			IntVect const iv = tag.box.smallEnd() + IntVect(AMREX_D_DECL(i, j, k));
			IntVect inside = iv;
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				if (periodic[d] == 0) {
					inside[d] = amrex::min(amrex::max(iv[d], domain.smallEnd(d)), domain.bigEnd(d));
				}
			}
			for (int n = 0; n < ncomp; ++n) {
				tag.q(iv, n) = tag.q(inside, n);
			}
		});
	}

      private:
	struct Tag {
		Array4<Real> q;
		Box box;
	};
	Gpu::DeviceVector<Tag> m_tags;
	Gpu::DeviceVector<Long> m_start;
	Long m_ncells = 0;
	Box m_domain;
	IntVect m_periodic;
};

// The ghost fill of a hierarchy field as one exchange: the same-level halos of every level and the
// coarse data for every level's coarse/fine ghost cells travel together (CompositeExchange); then,
// on each rank alone, the coarse data's physical-boundary cells, the interpolation (AMReX's own
// functions, as FillPatchTwoLevels calls them) and the physical-boundary cells of each level.
//
// The coarse patches are cut per destination box, on its rank, so that the interpolated cells go
// straight into their box (FillPatchTwoLevels distributes them by load and copies them back).  The
// interpolated value of a cell depends only on the coarse cells around it, so the result is that
// of FillPatchTwoLevels.  Ghost cells that are periodic images of valid cells are left to the halo
// exchange (FillPatchTwoLevels interpolates them and then overwrites them).
class CompositeGhostFill
{
      public:
	CompositeGhostFill(LevelData const &data, DiffusionHierarchy const &hierarchy) : m_ncomp(data[0]->nComp()), m_ng(data[0]->nGrowVect())
	{
		BL_PROFILE("FLD::CompositeGhostFill::build"); // NOLINT(misc-const-correctness)
		int const nlevels = static_cast<int>(data.size());
		m_identity = identity(data);
		for (auto const &field : data) {
			m_keys.push_back(field->getBDKey());
			m_pinned_ba.push_back(field->boxArray());
			m_pinned_dm.push_back(field->DistributionMap());
		}
		m_patches.resize(nlevels);
		m_outside.resize(nlevels);
		for (int level = 0; level < nlevels; ++level) {
			m_outside[level].define(*data[level], hierarchy.geom[level], m_ng);
		}
		for (int level = 1; level < nlevels; ++level) {
			Geometry const &fgeom = hierarchy.geom[level];
			IntVect const ratio = hierarchy.ref_ratio[level - 1];
			MultiFab &field = *data[level];
			BoxArray const &ba = field.boxArray();
			DistributionMapping const &dm = field.DistributionMap();
			Box dstdomain = fgeom.Domain();
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				if (fgeom.isPeriodic(d)) {
					dstdomain.grow(d, m_ng[d]);
				}
			}
			// the valid cells and their periodic images
			BoxList cover(ba.boxList());
			for (IntVect const &shift : fgeom.periodicity().shiftIntVect(m_ng)) {
				if (shift == IntVect(0)) {
					continue;
				}
				for (int i = 0; i < ba.size(); ++i) {
					Box const b = amrex::shift(ba[i], shift) & dstdomain;
					if (b.ok()) {
						cover.push_back(b);
					}
				}
			}
			BoxArray const cover_ba(std::move(cover));
			BoxList fine_boxes;
			BoxList crse_boxes;
			Vector<int> owners;
			std::vector<int> dst_index;
			for (int i = 0; i < ba.size(); ++i) {
				Box const bx = amrex::grow(ba[i], m_ng) & dstdomain;
				for (Box const &b : cover_ba.complementIn(bx)) {
					fine_boxes.push_back(b);
					crse_boxes.push_back(mf_cell_cons_interp.CoarseBox(b, ratio));
					owners.push_back(dm[i]);
					dst_index.push_back(i);
				}
			}
			if (owners.empty()) {
				continue;
			}
			Patches &p = m_patches[level];
			p.fdomain = dstdomain;
			DistributionMapping const pdm(std::move(owners));
			p.crse.define(BoxArray(std::move(crse_boxes)), pdm, m_ncomp, 0);
			p.fine.define(BoxArray(std::move(fine_boxes)), pdm, m_ncomp, 0);
			std::vector<CompositeExchange::CopyTag> tags;
			for (MFIter mfi(p.fine); mfi.isValid(); ++mfi) {
				tags.push_back(CompositeExchange::CopyTag{p.fine.const_array(mfi), field.array(dst_index[mfi.index()]), mfi.validbox(),
									  IntVect(0), 0, 0, m_ncomp});
			}
			p.copy_in.assign(tags);
			p.outside.define(p.crse, hierarchy.geom[level - 1], IntVect(0));
		}
	}

	[[nodiscard]] auto matches(LevelData const &data) const -> bool
	{
		if (data.size() != m_keys.size()) {
			return false;
		}
		for (std::size_t level = 0; level < data.size(); ++level) {
			if (!(data[level]->getBDKey() == m_keys[level])) {
				return false;
			}
		}
		return identity(data) == m_identity;
	}

	void fill(LevelData &data, DiffusionHierarchy const &hierarchy)
	{
		// AMReX's interpolation would wait for the device after each level: one wait at the end of
		// the exchange is enough (its temporaries are in the asynchronous arena).
		Gpu::NoSyncRegion const no_sync;
		int const nlevels = static_cast<int>(data.size());
		std::vector<CompositeExchange::Op> ops;
		for (int level = 0; level < nlevels; ++level) {
			ops.push_back(CompositeExchange::fillBoundary(*data[level], 0, m_ncomp, m_ng, hierarchy.geom[level].periodicity()));
			Patches &p = m_patches[level];
			if (p.crse.empty()) {
				continue;
			}
			ops.push_back(CompositeExchange::parallelCopy(p.crse, *data[level - 1], 0, 0, m_ncomp, IntVect(0), IntVect(0),
								      hierarchy.geom[level - 1].periodicity()));
		}
		{
			BL_PROFILE("FLD::ghost_fill::exchange"); // NOLINT(misc-const-correctness)
			m_exchange.execute(ops);
		}
		BL_PROFILE("FLD::ghost_fill::interpolate"); // NOLINT(misc-const-correctness)
		for (int level = 0; level < nlevels; ++level) {
			Geometry const &geom = hierarchy.geom[level];
			Patches &p = m_patches[level];
			if (!p.crse.empty()) {
				// (the coarse cells outside the domain in a periodic direction came with the exchange)
				p.outside.run(m_ncomp);
				Vector<BCRec> const records = boundary_records_of(geom, m_ncomp);
				FillPatchInterp(p.fine, 0, p.crse, 0, m_ncomp, IntVect(0), hierarchy.geom[level - 1], geom, p.fdomain,
						hierarchy.ref_ratio[level - 1], static_cast<MFInterpolater *>(&mf_cell_cons_interp), records, 0);
				p.copy_in.run();
			}
			m_outside[level].run(m_ncomp);
		}
	}

      private:
	struct Patches {
		MultiFab crse; // the coarse cells the interpolation reads, per patch
		MultiFab fine; // the interpolated cells: the coarse/fine ghost cells of one box
		Box fdomain;
		CompositeExchange::TagList copy_in; // fine patch -> its box's ghost cells
		OutsideCells outside;		    // of the coarse patches
	};
	// The fields' layouts and data, which the patches' copy tags point into.
	static auto identity(LevelData const &data) -> std::vector<void const *>
	{
		std::vector<void const *> id;
		for (auto const &field : data) {
			id.push_back(field.get());
			id.push_back(reinterpret_cast<void const *>(static_cast<std::uintptr_t>(field->nComp()))); // NOLINT
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				id.push_back(reinterpret_cast<void const *>(static_cast<std::uintptr_t>(field->nGrowVect()[d]))); // NOLINT
			}
			for (int li = 0; li < field->local_size(); ++li) {
				id.push_back(field->atLocalIdx(li).dataPtr());
			}
		}
		return id;
	}

	int m_ncomp;
	IntVect m_ng;
	std::vector<void const *> m_identity;
	std::vector<FabArrayBase::BDKey> m_keys;
	// held so that no other layout is made at the keys' addresses (see CompositeExchange)
	std::vector<BoxArray> m_pinned_ba;
	std::vector<DistributionMapping> m_pinned_dm;
	Vector<Patches> m_patches;
	Vector<OutsideCells> m_outside; // of each level
	CompositeExchange m_exchange;
};

// One ghost fill per field (layout and data), kept until AMReX finalizes.
auto ghost_fills() -> std::vector<std::unique_ptr<CompositeGhostFill>> &
{
	static std::vector<std::unique_ptr<CompositeGhostFill>> fills;
	static bool registered = false;
	if (!registered) {
		registered = true;
		amrex::ExecOnFinalize([] {
			ghost_fills().clear();
			registered = false;
		});
	}
	return fills;
}

auto check_ghost_fill() -> bool
{
	static int const check = [] {
		int value = 0;
		ParmParse("fld").query("check_ghost_fill", value);
		return value;
	}();
	return check != 0;
}

} // namespace

void fill_level_ghosts(LevelData &data, DiffusionHierarchy const &hierarchy)
{
	AMREX_ALWAYS_ASSERT(data.size() == hierarchy.geom.size());
	BL_PROFILE("FLD::fill_level_ghosts"); // NOLINT(misc-const-correctness)
	if (data.empty() || data[0]->nGrowVect() == IntVect(0)) {
		return;
	}
	LevelData reference;
	if (check_ghost_fill()) {
		reference = clone_level_data(data);
		copy_level_data(reference, data);
		fill_level_ghosts_amrex(reference, hierarchy);
	}
	auto &fills = ghost_fills();
	auto it = std::find_if(fills.begin(), fills.end(), [&](auto const &f) { return f->matches(data); });
	if (it == fills.end()) {
		constexpr std::size_t max_fills = 16;
		if (fills.size() >= max_fills) {
			Gpu::streamSynchronize();
			fills.erase(fills.begin());
		}
		fills.push_back(std::make_unique<CompositeGhostFill>(data, hierarchy));
		it = fills.end() - 1;
	} else if (it != fills.end() - 1) { // most recently used last
		std::rotate(it, it + 1, fills.end());
		it = fills.end() - 1;
	}
	(*it)->fill(data, hierarchy);
	if (check_ghost_fill()) {
		for (int level = 0; level < static_cast<int>(data.size()); ++level) {
			MultiFab diff(data[level]->boxArray(), data[level]->DistributionMap(), data[level]->nComp(), data[level]->nGrowVect());
			MultiFab::LinComb(diff, Real(1), *data[level], 0, Real(-1), *reference[level], 0, 0, diff.nComp(), diff.nGrowVect());
			Real const d = diff.norminf(0, diff.nComp(), diff.nGrowVect());
			if (!(d == Real(0))) {
				amrex::Abort("fld.check_ghost_fill: the composite ghost fill differs from FillPatch on level " + std::to_string(level) +
					     " by " + std::to_string(d));
			}
		}
		amrex::Print() << "fld.check_ghost_fill: identical to FillPatch\n";
	}
}

void average_down_hierarchy(LevelData &data, DiffusionHierarchy const &hierarchy)
{
	AMREX_ALWAYS_ASSERT(data.size() == hierarchy.geom.size());
	for (int level = static_cast<int>(data.size()) - 2; level >= 0; --level) {
		amrex::average_down(*data[level + 1], *data[level], hierarchy.geom[level + 1], hierarchy.geom[level], 0, data[level]->nComp(),
				    hierarchy.ref_ratio[level]);
	}
}

auto get_level_ptrs(LevelData &data) -> Vector<MultiFab *>
{
	Vector<MultiFab *> result;
	result.reserve(data.size());
	for (auto &field : data) {
		result.push_back(field.get());
	}
	return result;
}

auto get_level_const_ptrs(LevelData const &data) -> Vector<MultiFab const *>
{
	Vector<MultiFab const *> result;
	result.reserve(data.size());
	for (auto const &field : data) {
		result.push_back(field.get());
	}
	return result;
}

auto get_face_const_ptrs(FaceData const &data) -> Vector<Array<MultiFab const *, AMREX_SPACEDIM>>
{
	Vector<Array<MultiFab const *, AMREX_SPACEDIM>> result(data.size());
	for (int level = 0; level < static_cast<int>(data.size()); ++level) {
		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			result[level][direction] = data[level][direction].get();
		}
	}
	return result;
}

auto composite_weighted_dot(LevelData const &lhs, LevelData const &rhs, DiffusionHierarchy const &hierarchy, Vector<iMultiFab> const &masks, bool local_only)
    -> Real
{
	Vector<Real> result;
	composite_weighted_dots(lhs, {&rhs}, hierarchy, masks, result);
	if (!local_only) {
		ParallelDescriptor::ReduceRealSum(result[0]);
	}
	return result[0];
}

void composite_weighted_dots(LevelData const &lhs, Vector<LevelData const *> const &rhs, DiffusionHierarchy const &hierarchy, Vector<iMultiFab> const &masks,
			     Vector<Real> &result)
{
	AMREX_ALWAYS_ASSERT(lhs.size() == masks.size());
	// Every product is launched (one kernel per level) before the one
	// synchronization of the first value().  Each product needs its own
	// ReduceOps: on GPUs a ReduceOps reduces only the first ReduceData whose
	// value() it is asked for, and returns the others unreduced.
	using Ops = ReduceOps<ReduceOpSum>;
	using Data = ReduceData<Real>;
	using Tuple = typename Data::Type;
	Vector<std::unique_ptr<Ops>> ops;
	Vector<std::unique_ptr<Data>> data;
	ops.reserve(rhs.size());
	data.reserve(rhs.size());
	for (auto const *other : rhs) {
		assert_compatible(lhs, *other);
		ops.push_back(std::make_unique<Ops>());
		data.push_back(std::make_unique<Data>(*ops.back()));
		auto &reduce_op = *ops.back();
		for (int level = 0; level < static_cast<int>(lhs.size()); ++level) {
			auto const volume = cell_volume(hierarchy.geom[level]);
			auto const x = lhs[level]->const_arrays();
			auto const y = (*other)[level]->const_arrays();
			auto const mask = masks[level].const_arrays();
			reduce_op.eval(*lhs[level], IntVect(0), *data.back(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Tuple {
				return {mask[b](i, j, k) ? volume * x[b](i, j, k) * y[b](i, j, k) : static_cast<Real>(0)};
			});
		}
	}
	result.resize(rhs.size());
	for (Long n = 0; n < rhs.size(); ++n) {
		result[n] = amrex::get<0>(data[n]->value(*ops[n]));
	}
}

auto composite_maximum(LevelData const &data, Vector<iMultiFab> const &masks) -> Real
{
	AMREX_ALWAYS_ASSERT(data.size() == masks.size());
	ReduceOps<ReduceOpMax> reduce_op;
	ReduceData<Real> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	Real const low = std::numeric_limits<Real>::lowest();
	for (int level = 0; level < static_cast<int>(data.size()); ++level) {
		auto const array = data[level]->const_arrays();
		auto const mask = masks[level].const_arrays();
		reduce_op.eval(*data[level], IntVect(0), reduce_data,
			       [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Tuple { return {mask[b](i, j, k) ? array[b](i, j, k) : low}; });
	}
	Real result = amrex::get<0>(reduce_data.value(reduce_op));
	ParallelDescriptor::ReduceRealMax(result);
	return result;
}

// Largest |lhs - rhs| over uncovered valid cells.
auto composite_maximum_difference(LevelData const &lhs, LevelData const &rhs, Vector<iMultiFab> const &masks, bool local_only) -> Real
{
	assert_compatible(lhs, rhs);
	AMREX_ALWAYS_ASSERT(lhs.size() == masks.size());
	ReduceOps<ReduceOpMax> reduce_op;
	ReduceData<Real> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	for (int level = 0; level < static_cast<int>(lhs.size()); ++level) {
		auto const x = lhs[level]->const_arrays();
		auto const y = rhs[level]->const_arrays();
		auto const mask = masks[level].const_arrays();
		reduce_op.eval(*lhs[level], IntVect(0), reduce_data, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Tuple {
			return {mask[b](i, j, k) ? amrex::Math::abs(x[b](i, j, k) - y[b](i, j, k)) : static_cast<Real>(0)};
		});
	}
	Real result = amrex::get<0>(reduce_data.value(reduce_op));
	if (!local_only) {
		ParallelDescriptor::ReduceRealMax(result);
	}
	return result;
}

auto composite_all_finite(LevelData const &data, Vector<iMultiFab> const &masks) -> bool
{
	AMREX_ALWAYS_ASSERT(data.size() == masks.size());
	ReduceOps<ReduceOpMin> reduce_op;
	ReduceData<int> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	for (int level = 0; level < static_cast<int>(data.size()); ++level) {
		auto const array = data[level]->const_arrays();
		auto const mask = masks[level].const_arrays();
		reduce_op.eval(*data[level], IntVect(0), reduce_data, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Tuple {
			Real const value = array[b](i, j, k);
			bool const finite = value == value && amrex::Math::abs(value) < std::numeric_limits<Real>::max();
			return {(!mask[b](i, j, k) || finite) ? 1 : 0};
		});
	}
	int result = amrex::get<0>(reduce_data.value(reduce_op));
	ParallelDescriptor::ReduceIntMin(result);
	return result != 0;
}

} // namespace quokka::fld
