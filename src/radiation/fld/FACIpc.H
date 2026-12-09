#ifndef FAC_IPC_H_
#define FAC_IPC_H_

#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include <memory>

namespace quokka::fld
{

/**
 * Device-initiated communication for the FAC preconditioner on one node (HIP
 * builds): FillBoundary, ParallelCopy and ParallelAdd without MPI calls inside
 * the cycle.
 *
 * Every rank maps the memory of the ranks it exchanges with through HIP IPC.
 * For each (destination, source, kind) a plan is built once, collectively, from
 * AMReX's communication metadata; running it is one kernel whose blocks copy
 * straight into the receivers' memory (FillBoundary, ParallelCopy) or into
 * their staging buffers, from which they add (ParallelAdd), with per-peer
 * ready/done flags in fine-grained memory instead of messages.  The next
 * kernel in the stream sees the received data.
 *
 * A push plan lists, for each local box of a MultiFab, the face-halo cells of
 * other boxes (local or remote) that its valid cells fill, so that a sweep
 * kernel can write each updated boundary cell straight into them;
 * `push_sync` after such a kernel publishes the writes and waits for the
 * neighbours' ones.
 *
 * Plans are keyed by MultiFab address and live as long as this object: use it
 * only for MultiFabs that outlive it, and call every method collectively (all
 * ranks, same order), since the first call for a key builds the plan with MPI.
 * All ranks must share one node.
 */
class FACIpc
{
      public:
	// One face-halo destination of a push plan: the source cells `region` (global indices
	// of the sending box) land at region + shift in the destination fab, whose data starts
	// at its lowest corner flo (halo included) with strides js, ks.
	struct PushTag {
		amrex::Box region;
		amrex::IntVect shift;
		amrex::Real *dst = nullptr;
		amrex::IntVect flo;
		amrex::Long js = 0;
		amrex::Long ks = 0;
	};
	struct PushView {
		PushTag const *tags = nullptr; // device
		int const *tstart = nullptr;   // device: [local box] -> first tag; tstart[nlocal] = number of tags
	};

	FACIpc();
	~FACIpc();
	FACIpc(FACIpc const &) = delete;
	auto operator=(FACIpc const &) -> FACIpc & = delete;
	FACIpc(FACIpc &&) = delete;
	auto operator=(FACIpc &&) -> FACIpc & = delete;

	// True in a HIP build with every rank on one node.
	[[nodiscard]] static auto available() -> bool;

	void fill_boundary(amrex::MultiFab &mf, amrex::Periodicity const &period, bool cross);
	void parallel_copy(amrex::MultiFab &dst, amrex::MultiFab const &src, amrex::IntVect const &src_ng, amrex::IntVect const &dst_ng,
			   amrex::Periodicity const &period);
	void parallel_add(amrex::MultiFab &dst, amrex::MultiFab const &src, amrex::IntVect const &src_ng, amrex::IntVect const &dst_ng,
			  amrex::Periodicity const &period);
	[[nodiscard]] auto push_plan(amrex::MultiFab &mf, amrex::Periodicity const &period) -> PushView;
	void push_sync(amrex::MultiFab &mf, amrex::Periodicity const &period);

      private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace quokka::fld

#endif
