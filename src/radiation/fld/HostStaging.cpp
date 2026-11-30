#include "HostStaging.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Reduce.H>

#include <cmath>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

// Robin data are staged together with their ghost cells, so a periodic
// image of another box's ghost cell can land on an exterior ghost cell.
// The staged exterior ghost cells (outside the domain across a
// non-periodic face) must still equal the input's, which holds only if
// the input agrees on every periodic image of them.  Debug builds only.
void check_staged_robin([[maybe_unused]] MultiFab const &staged, [[maybe_unused]] MultiFab const &source, [[maybe_unused]] Geometry const &geom)
{
#ifdef AMREX_DEBUG
	Box const domain = geom.Domain();
	GpuArray<int, AMREX_SPACEDIM> periodic{};
	for (int d = 0; d < AMREX_SPACEDIM; ++d) {
		periodic[d] = geom.isPeriodic(d) ? 1 : 0;
	}
	int const ncomp = source.nComp();
	ReduceOps<ReduceOpMax> reduce_op;
	ReduceData<Real> reduce_data(reduce_op);
	using Tuple = typename decltype(reduce_data)::Type;
	for (MFIter mfi(staged); mfi.isValid(); ++mfi) {
		auto const s = staged.const_array(mfi);
		auto const in = source.const_array(mfi);
		reduce_op.eval(mfi.fabbox(), reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Tuple {
			IntVect const g(AMREX_D_DECL(i, j, k));
			bool exterior = false;
			for (int d = 0; d < AMREX_SPACEDIM; ++d) {
				exterior = exterior || (periodic[d] == 0 && (g[d] < domain.smallEnd(d) || g[d] > domain.bigEnd(d)));
			}
			Real difference = Real(0);
			if (exterior) {
				for (int n = 0; n < ncomp; ++n) {
					difference = amrex::max(difference, std::abs(s(g, n) - in(g, n)));
				}
			}
			return {difference};
		});
	}
	Real difference = amrex::get<0>(reduce_data.value(reduce_op));
	ParallelDescriptor::ReduceRealMax(difference);
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(difference == Real(0), "Robin data differ between periodic images of an exterior ghost cell");
#endif
}

// Robin data for MLABecLaplacian, which reads them from the exterior ghost
// cells like this wrapper does.
auto stage_robin_coefficient(MultiFab const &source, Geometry const &geom) -> std::unique_ptr<MultiFab>
{
	AMREX_ALWAYS_ASSERT(source.nGrow() >= 1);
	auto result = std::make_unique<MultiFab>(source.boxArray(), source.DistributionMap(), source.nComp(), 1);
	result->setVal(static_cast<Real>(0));
	result->ParallelCopy(source, 0, 0, source.nComp(), IntVect(1), IntVect(1), geom.periodicity());
	Gpu::streamSynchronize();
	check_staged_robin(*result, source, geom);
	return result;
}

auto is_robin(LinOpBCType type) noexcept -> bool { return type == LinOpBCType::Robin || type == LinOpBCType::Marshak; }

} // namespace quokka::fld
