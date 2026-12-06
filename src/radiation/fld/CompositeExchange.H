#ifndef COMPOSITE_EXCHANGE_H_
#define COMPOSITE_EXCHANGE_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Vector.H>

#include <memory>
#include <vector>

namespace quokka::fld
{

/**
 * Several FillBoundary and ParallelCopy operations as one exchange: one
 * kernel for the local copies, one pack kernel, one message to and from each
 * neighbour rank, and one unpack kernel, instead of a separate exchange per
 * operation.  Which cells go where is AMReX's own metadata (FabArrayBase::FB
 * and FabArrayBase::CPC), so the result is that of the operations done one by
 * one, as long as no two of them write the same cell.
 *
 * The plan (tags, buffers, message sizes) is built on the first `execute` of
 * a list of operations and reused while the operations, the fields' layouts
 * and their data stay the same; a few plans are kept.
 */
class CompositeExchange
{
      public:
	struct Op {
		enum class Kind { FillBoundary, ParallelCopy };
		Kind kind = Kind::FillBoundary;
		amrex::MultiFab *dst = nullptr;
		amrex::MultiFab const *src = nullptr; // FillBoundary: dst
		int scomp = 0;
		int dcomp = 0;
		int ncomp = 1;
		amrex::IntVect srcng{0}; // ParallelCopy only
		amrex::IntVect dstng{0}; // FillBoundary: the ghost cells to fill
		amrex::Periodicity period;
	};

	/** dst.FillBoundary(scomp, ncomp, nghost, period) */
	static auto fillBoundary(amrex::MultiFab &mf, int scomp, int ncomp, amrex::IntVect const &nghost, amrex::Periodicity const &period) -> Op;
	/** dst.ParallelCopy(src, scomp, dcomp, ncomp, srcng, dstng, period) */
	static auto parallelCopy(amrex::MultiFab &dst, amrex::MultiFab const &src, int scomp, int dcomp, int ncomp, amrex::IntVect const &srcng,
				 amrex::IntVect const &dstng, amrex::Periodicity const &period) -> Op;

	CompositeExchange();
	~CompositeExchange();
	CompositeExchange(CompositeExchange const &) = delete;
	auto operator=(CompositeExchange const &) -> CompositeExchange & = delete;
	CompositeExchange(CompositeExchange &&) = delete;
	auto operator=(CompositeExchange &&) -> CompositeExchange & = delete;

	/** Do the operations, which must not write the same cells; every rank
	 *  calls this with the same list. */
	void execute(std::vector<Op> const &ops);

	/** A device array of copy tags and the kernel that runs them. */
	struct CopyTag {
		amrex::Array4<amrex::Real const> src;
		amrex::Array4<amrex::Real> dst;
		amrex::Box box;	     // destination cells
		amrex::IntVect soff; // source cell = destination cell + soff
		int scomp = 0;
		int dcomp = 0;
		int ncomp = 0;
	};
	struct TagList {
		amrex::Gpu::DeviceVector<CopyTag> tags;
		amrex::Gpu::DeviceVector<amrex::Long> start; // first cell of each tag, then the total
		amrex::Long ncells = 0;
		void assign(std::vector<CopyTag> const &host);
		void run() const;
	};

      private:
	struct Plan;
	auto find_or_build(std::vector<Op> const &ops) -> Plan &;
	std::vector<std::unique_ptr<Plan>> m_plans;
	amrex::Long m_uses = 0;
};

} // namespace quokka::fld

#endif
