#include "FLDFieldOps.H"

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
#include <AMReX_PhysBCFunct.H>
#include <AMReX_Reduce.H>

#include <cmath>
#include <limits>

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

void fill_level_ghosts(LevelData &data, DiffusionHierarchy const &hierarchy)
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
		Vector<BCRec> boundary_records(field.nComp());
		for (auto &record : boundary_records) {
			for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
				int const type = hierarchy.geom[level].isPeriodic(direction) ? BCType::int_dir : BCType::foextrap;
				record.setLo(direction, type);
				record.setHi(direction, type);
			}
		}
		using BoundaryFill = PhysBCFunct<GpuBndryFuncFab<FabFillNoOp>>;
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
