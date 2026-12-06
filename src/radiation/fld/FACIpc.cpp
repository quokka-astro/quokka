#include "FACIpc.H"

#include <AMReX.H>

#ifdef AMREX_USE_HIP
#include <AMReX_Arena.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

#include <hip/hip_runtime.h>
#include <mpi.h>

#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#endif

namespace quokka::fld
{

#ifdef AMREX_USE_HIP

namespace
{
using amrex::Box;
using amrex::IntVect;
using amrex::Long;
using amrex::MultiFab;
using amrex::Periodicity;
using amrex::Real;

void hip_check(hipError_t e, char const *what)
{
	if (e != hipSuccess) {
		amrex::Abort(std::string("FACIpc: ") + what + ": " + hipGetErrorString(e));
	}
}

enum Kind : int { Send = 0, Local = 1, Recv = 2 };

// One strided copy: nx * ny * nz cells from src to dst.
struct Tag {
	Real *dst = nullptr;
	Real const *src = nullptr;
	int nx = 0;
	int ny = 0;
	int nz = 0;
	Long djs = 0;
	Long dks = 0;
	Long sjs = 0;
	Long sks = 0;
	int peer = -1; // Send: receiving rank; Recv: sending rank; Local: -1
	int kind = Local;
	int op = 0; // 0: store, 1: atomic add
};

constexpr int kThreads = 256;
constexpr int kMaxSlots = 4096;

struct Args {
	Tag const *tags;
	int const *btag;   // block -> tag
	int const *bstart; // block -> first cell of its chunk of the tag
	int nsendblocks;   // the first nsendblocks blocks are send blocks
	unsigned *counter; // finished send blocks
	long long epoch;   // this run of the slot (the same on every rank)
	long long *ready;  // this rank's flags for the slot: ready[p], done[p] are written by rank p
	long long *done;
	long long *const *peer_pool; // [rank] -> that rank's flag pool (mapped)
	long long slot;		     // the slot's offset in every pool (ready at slot, done at slot + nranks)
	int nranks;
	int const *recv_from;
	int nrecv;
	int const *send_to;
	int nsend;
	int me;
};

__device__ inline void store_sys(long long *p, long long v) { __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM); }
__device__ inline auto load_sys(long long const *p) -> long long { return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM); }

// Blocks in this order: send blocks (wait until the receiver is ready, i.e. it has finished
// the kernels before its own run of this plan, then copy into its memory; the last one to
// finish tells every receiver "done"), local blocks, receive blocks (wait for the sender's
// "done", then unpack from the staging buffer, or only wait for direct writes).  Block 0
// first tells every sender that this rank is ready.  Send blocks come first in the grid, so
// blocks spinning on "done" never keep them from running.
__global__ void __launch_bounds__(kThreads) fac_exchange_kernel(Args a)
{
	if (blockIdx.x == 0 && threadIdx.x == 0) {
		for (int i = 0; i < a.nrecv; ++i) {
			store_sys(&a.peer_pool[a.recv_from[i]][a.slot + a.me], a.epoch);
		}
	}
	Tag const tg = a.tags[a.btag[blockIdx.x]];
	if (tg.kind != Local) {
		if (threadIdx.x == 0) {
			long long const *flag = tg.kind == Send ? &a.ready[tg.peer] : &a.done[tg.peer];
			while (load_sys(flag) < a.epoch) {
				__builtin_amdgcn_s_sleep(1);
			}
		}
		__syncthreads();
	}
	Long const n = static_cast<Long>(tg.nx) * tg.ny * tg.nz;
	Long const idx = static_cast<Long>(a.bstart[blockIdx.x]) + threadIdx.x;
	if (idx < n) {
		int const i = static_cast<int>(idx % tg.nx);
		Long const q = idx / tg.nx;
		int const j = static_cast<int>(q % tg.ny);
		int const k = static_cast<int>(q / tg.ny);
		Real const v = tg.src[i + j * tg.sjs + k * tg.sks];
		if (tg.op != 0) {
			atomicAdd(&tg.dst[i + j * tg.djs + k * tg.dks], v);
		} else {
			tg.dst[i + j * tg.djs + k * tg.dks] = v;
		}
	}
	__syncthreads();
	if (threadIdx.x == 0 && tg.kind == Send) {
		__threadfence(); // the last send block's system fence publishes every block's writes
		unsigned const prev = atomicAdd(a.counter, 1U);
		if (prev == static_cast<unsigned>(a.nsendblocks) - 1U) {
			__threadfence_system();
			*a.counter = 0; // for the next run (a later kernel)
			for (int s = 0; s < a.nsend; ++s) {
				store_sys(&a.peer_pool[a.send_to[s]][a.slot + a.nranks + a.me], a.epoch);
			}
		}
	}
}

// After a fused sweep (stream order: every block of it has finished): publish its pushes, tell
// the receivers "done" and wait for the senders' "done".  A colour-c sweep reads only the
// other colour's halo cells and pushes only colour-c ones, and a neighbour starts its next
// sweep only after its sync has seen this rank's "done", so no "ready" handshake is needed.
__global__ void fac_push_sync_kernel(long long *pool, long long *const *peer_pool, long long slot, int nranks, int me, long long epoch, int const *send_to,
				     int nsend, int const *recv_from, int nrecv)
{
	if (threadIdx.x != 0) {
		return;
	}
	__threadfence_system();
	for (int s = 0; s < nsend; ++s) {
		store_sys(&peer_pool[send_to[s]][slot + nranks + me], epoch);
	}
	for (int i = 0; i < nrecv; ++i) {
		while (load_sys(&pool[slot + nranks + recv_from[i]]) < epoch) {
			__builtin_amdgcn_s_sleep(1);
		}
	}
}

template <class T> void to_device(std::vector<T> const &h, amrex::Gpu::DeviceVector<T> &d)
{
	d.resize(h.size());
	if (!h.empty()) {
		amrex::Gpu::copy(amrex::Gpu::hostToDevice, h.begin(), h.end(), d.begin());
	}
}

// Process-wide state: the flag pool (kMaxSlots slots of ready[nranks], done[nranks]) and the
// peers' mappings of theirs, the opened IPC mappings, and the slots with their run counts.
// A slot's run count only grows (counted on the host, the same on every rank since plans run
// collectively), so a slot taken over by a new plan never sees an old flag as current.
// Mappings are kept open: the memory they map is the peers' arena blocks, which are not
// released while the program runs.
class Shared
{
      public:
	static auto get() -> Shared &
	{
		static Shared s;
		return s;
	}

	int me = 0;
	int nranks = 1;
	long long *pool = nullptr;
	amrex::Gpu::DeviceVector<long long *> peer_pool;
	std::vector<long long> runs; // per slot

	void init()
	{
		if (initialized_) {
			return;
		}
		initialized_ = true;
		me = amrex::ParallelDescriptor::MyProc();
		nranks = amrex::ParallelDescriptor::NProcs();
		runs.assign(kMaxSlots, 0);
		auto const bytes = static_cast<std::size_t>(kMaxSlots) * 2 * nranks * sizeof(long long);
		hip_check(hipExtMallocWithFlags(reinterpret_cast<void **>(&pool), bytes, hipDeviceMallocFinegrained), "hipExtMallocWithFlags");
		hip_check(hipMemset(pool, 0, bytes), "hipMemset");
		hip_check(hipDeviceSynchronize(), "hipDeviceSynchronize");
		hipIpcMemHandle_t mine;
		hip_check(hipIpcGetMemHandle(&mine, pool), "hipIpcGetMemHandle");
		std::vector<hipIpcMemHandle_t> all(nranks);
		MPI_Allgather(&mine, sizeof(mine), MPI_BYTE, all.data(), sizeof(mine), MPI_BYTE, amrex::ParallelDescriptor::Communicator());
		std::vector<long long *> pp(nranks);
		for (int p = 0; p < nranks; ++p) {
			pp[p] = pool;
			if (p != me) {
				void *q = nullptr;
				hip_check(hipIpcOpenMemHandle(&q, all[p], hipIpcMemLazyEnablePeerAccess), "hipIpcOpenMemHandle (flags)");
				pp[p] = static_cast<long long *>(q);
			}
		}
		to_device(pp, peer_pool);
		amrex::Gpu::streamSynchronize();
	}

	auto take_slot() -> long long
	{
		int s = 0;
		if (!free_.empty()) {
			s = free_.back();
			free_.pop_back();
		} else {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(next_ < kMaxSlots, "FACIpc: too many plans");
			s = next_++;
		}
		return s;
	}
	void release_slot(long long s) { free_.push_back(static_cast<int>(s)); }
	auto offset(long long s) const -> long long { return s * 2 * nranks; }

	auto open(int rank, hipIpcMemHandle_t const &h) -> char *
	{
		std::string const bytes(reinterpret_cast<char const *>(&h), sizeof(h));
		auto const key = std::make_pair(rank, bytes);
		auto it = opened_.find(key);
		if (it != opened_.end()) {
			return it->second;
		}
		void *q = nullptr;
		hip_check(hipIpcOpenMemHandle(&q, h, hipIpcMemLazyEnablePeerAccess), "hipIpcOpenMemHandle");
		opened_[key] = static_cast<char *>(q);
		return static_cast<char *>(q);
	}

      private:
	bool initialized_ = false;
	int next_ = 0;
	std::vector<int> free_;
	std::map<std::pair<int, std::string>, char *> opened_;
};

// Where a fab (or a staging segment) lives: its allocation's IPC handle and the offset in it.
struct Location {
	int key = 0; // global box index, or the receiving rank
	int other = 0;
	hipIpcMemHandle_t handle{};
	unsigned long long offset = 0;
};

void handle_of(void *ptr, hipIpcMemHandle_t &h, unsigned long long &offset)
{
	void *base = nullptr;
	std::size_t size = 0;
	hip_check(hipMemGetAddressRange(&base, &size, ptr), "hipMemGetAddressRange");
	hip_check(hipIpcGetMemHandle(&h, base), "hipIpcGetMemHandle (is the arena managed memory?)");
	offset = static_cast<unsigned long long>(static_cast<char *>(ptr) - static_cast<char *>(base));
}

template <class T> auto allgather(std::vector<T> const &mine) -> std::vector<T>
{
	int const nranks = amrex::ParallelDescriptor::NProcs();
	int const nb = static_cast<int>(mine.size() * sizeof(T));
	std::vector<int> counts(nranks);
	MPI_Allgather(&nb, 1, MPI_INT, counts.data(), 1, MPI_INT, amrex::ParallelDescriptor::Communicator());
	std::vector<int> displs(nranks, 0);
	for (int p = 1; p < nranks; ++p) {
		displs[p] = displs[p - 1] + counts[p - 1];
	}
	std::vector<char> bytes(displs.back() + counts.back());
	MPI_Allgatherv(mine.data(), nb, MPI_BYTE, bytes.data(), counts.data(), displs.data(), MPI_BYTE, amrex::ParallelDescriptor::Communicator());
	std::vector<T> out(bytes.size() / sizeof(T));
	if (!out.empty()) {
		std::memcpy(out.data(), bytes.data(), bytes.size());
	}
	return out;
}

// [global box index] -> where that fab of mf lives (collective)
auto fab_locations(MultiFab const &mf) -> std::map<int, Location>
{
	std::vector<Location> mine;
	for (int li = 0; li < mf.local_size(); ++li) {
		Location e;
		e.key = mf.IndexArray()[li];
		handle_of(const_cast<Real *>(mf.atLocalIdx(li).dataPtr()), e.handle, e.offset);
		mine.push_back(e);
	}
	std::map<int, Location> where;
	for (auto const &e : allgather(mine)) {
		where[e.key] = e;
	}
	return where;
}

struct Plan {
	amrex::Gpu::DeviceVector<Tag> tags;
	amrex::Gpu::DeviceVector<int> btag;
	amrex::Gpu::DeviceVector<int> bstart;
	amrex::Gpu::DeviceVector<int> recv_from;
	amrex::Gpu::DeviceVector<int> send_to;
	unsigned *counter = nullptr; // arena
	Real *stage = nullptr;	     // arena: this rank's staging buffer (ParallelAdd)
	long long slot = 0;
	int nblocks = 0;
	int nsendblocks = 0;
	int nrecv = 0;
	int nsend = 0;
};

struct PushPlan {
	amrex::Gpu::DeviceVector<FACIpc::PushTag> tags;
	amrex::Gpu::DeviceVector<int> tstart;
	amrex::Gpu::DeviceVector<int> recv_from;
	amrex::Gpu::DeviceVector<int> send_to;
	long long slot = 0;
	int nrecv = 0;
	int nsend = 0;
};

} // namespace

struct FACIpc::Impl {
	using Key = std::tuple<void const *, void const *, int, bool>;
	std::map<Key, std::unique_ptr<Plan>> plans;
	std::map<void const *, std::unique_ptr<PushPlan>> push_plans;
	std::vector<long long> slots; // in the order taken: the same on every rank (not the maps' address order)

	// A flag slot for a new plan (collective).  Every rank must take the same slot for the same
	// plan, or each would wait on flags that are never written.
	auto take_slot() -> long long
	{
		long long const s = Shared::get().take_slot();
		Long smin = s;
		Long smax = s;
		amrex::ParallelDescriptor::ReduceLongMin(smin);
		amrex::ParallelDescriptor::ReduceLongMax(smax);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(smin == smax, "FACIpc: ranks disagree on a plan's flag slot");
		slots.push_back(s);
		return s;
	}

	~Impl()
	{
		// Collective: no peer may still be writing into this rank's buffers (or reading the
		// flags) when they go back to the arena.
		amrex::Gpu::streamSynchronize();
		amrex::ParallelDescriptor::Barrier();
		Shared &sh = Shared::get();
		for (auto &kv : plans) {
			Plan &pl = *kv.second;
			if (pl.counter != nullptr) {
				amrex::The_Arena()->free(pl.counter);
			}
			if (pl.stage != nullptr) {
				amrex::The_Arena()->free(pl.stage);
			}
		}
		for (long long const slot : slots) {
			sh.release_slot(slot);
		}
	}

	// kind 0: FillBoundary, 1: ParallelCopy (direct writes), 2: ParallelAdd (staged, atomics)
	template <class Meta> void build(Plan &pl, MultiFab &dst, MultiFab const &src, Meta const &meta, int kind)
	{
		Shared &sh = Shared::get();
		amrex::BoxArray const &dba = dst.boxArray();
		amrex::BoxArray const &sba = src.boxArray();
		IntVect const dng = dst.nGrowVect(); // the fabs' allocated halos
		IntVect const sng = src.nGrowVect();
		int const op = kind == 2 ? 1 : 0;
		auto strided = [](Box const &region, Box const &fab, Real const *base, Long &js, Long &ks) {
			js = fab.length(0);
			ks = js * fab.length(1);
			IntVect const d = region.smallEnd() - fab.smallEnd();
			return const_cast<Real *>(base) + d[0] + d[1] * js + d[2] * ks;
		};
		auto make = [](Box const &region, Real *d, Long djs, Long dks, Real const *s, Long sjs, Long sks, int peer, int k, int o) {
			Tag g;
			g.nx = region.length(0);
			g.ny = region.length(1);
			g.nz = region.length(2);
			g.dst = d;
			g.djs = djs;
			g.dks = dks;
			g.src = s;
			g.sjs = sjs;
			g.sks = sks;
			g.peer = peer;
			g.kind = k;
			g.op = o;
			return g;
		};
		std::vector<Tag> send;
		std::vector<Tag> local;
		std::vector<Tag> recv;
		if (meta.m_LocTags) {
			for (auto const &t : *meta.m_LocTags) {
				Long djs = 0;
				Long dks = 0;
				Long sjs = 0;
				Long sks = 0;
				Real *d = strided(t.dbox, amrex::grow(dba[t.dstIndex], dng), dst[t.dstIndex].dataPtr(), djs, dks);
				Real *s = strided(t.sbox, amrex::grow(sba[t.srcIndex], sng), src[t.srcIndex].dataPtr(), sjs, sks);
				local.push_back(make(t.dbox, d, djs, dks, s, sjs, sks, -1, Local, op));
			}
		}
		std::vector<int> send_to;
		std::vector<int> recv_from;
		if (meta.m_SndTags) {
			for (auto const &kv : *meta.m_SndTags) {
				send_to.push_back(kv.first);
			}
		}
		if (meta.m_RcvTags) {
			for (auto const &kv : *meta.m_RcvTags) {
				recv_from.push_back(kv.first);
			}
		}
		if (kind != 2) { // direct strided writes into the receivers' fabs
			std::map<int, Location> const where = fab_locations(dst);
			if (meta.m_SndTags) {
				for (auto const &[rank, tv] : *meta.m_SndTags) {
					for (auto const &t : tv) {
						Location const &e = where.at(t.dstIndex);
						Long djs = 0;
						Long dks = 0;
						Long sjs = 0;
						Long sks = 0;
						Real *d = strided(t.dbox, amrex::grow(dba[t.dstIndex], dng),
								  reinterpret_cast<Real *>(sh.open(rank, e.handle) + e.offset), djs, dks);
						Real *s = strided(t.sbox, amrex::grow(sba[t.srcIndex], sng), src[t.srcIndex].dataPtr(), sjs, sks);
						send.push_back(make(t.dbox, d, djs, dks, s, sjs, sks, rank, Send, 0));
					}
				}
			}
			for (int q : recv_from) { // wait-only blocks
				Tag g;
				g.peer = q;
				g.kind = Recv;
				recv.push_back(g);
			}
		} else { // contiguous segments of the receivers' staging buffers, added by the receivers
			Long total = 0;
			std::map<int, Long> seg; // sender -> offset in this rank's staging buffer
			if (meta.m_RcvTags) {
				for (auto const &[q, tv] : *meta.m_RcvTags) {
					seg[q] = total;
					for (auto const &t : tv) {
						total += t.dbox.numPts();
					}
				}
			}
			if (total > 0) {
				pl.stage = static_cast<Real *>(amrex::The_Arena()->alloc(static_cast<std::size_t>(total) * sizeof(Real)));
			}
			std::vector<Location> mine;
			if (meta.m_RcvTags) {
				for (auto const &[q, tv] : *meta.m_RcvTags) {
					Long off = seg[q];
					for (auto const &t : tv) {
						Long djs = 0;
						Long dks = 0;
						Real *d = strided(t.dbox, amrex::grow(dba[t.dstIndex], dng), dst[t.dstIndex].dataPtr(), djs, dks);
						Long const nx = t.dbox.length(0);
						recv.push_back(make(t.dbox, d, djs, dks, pl.stage + off, nx, nx * t.dbox.length(1), q, Recv, 1));
						off += t.dbox.numPts();
					}
					Location st;
					st.key = sh.me;
					st.other = q;
					handle_of(pl.stage + seg[q], st.handle, st.offset);
					mine.push_back(st);
				}
			}
			std::map<std::pair<int, int>, Location> stages; // (receiver, sender)
			for (auto const &st : allgather(mine)) {
				stages[{st.key, st.other}] = st;
			}
			if (meta.m_SndTags) {
				for (auto const &[rank, tv] : *meta.m_SndTags) {
					Location const &st = stages.at({rank, sh.me});
					Real *segp = reinterpret_cast<Real *>(sh.open(rank, st.handle) + st.offset);
					Long off = 0;
					for (auto const &t : tv) {
						Long sjs = 0;
						Long sks = 0;
						Real *s = strided(t.sbox, amrex::grow(sba[t.srcIndex], sng), src[t.srcIndex].dataPtr(), sjs, sks);
						Long const nx = t.dbox.length(0);
						// the source box is iterated in the destination box's shape
						send.push_back(make(t.dbox, segp + off, nx, nx * t.dbox.length(1), s, sjs, sks, rank, Send, 0));
						off += t.dbox.numPts();
					}
				}
			}
		}
		std::vector<Tag> tags; // block order: send, local, receive
		tags.insert(tags.end(), send.begin(), send.end());
		tags.insert(tags.end(), local.begin(), local.end());
		tags.insert(tags.end(), recv.begin(), recv.end());
		std::vector<int> btag;
		std::vector<int> bstart;
		int nsendblocks = 0;
		for (int t = 0; t < static_cast<int>(tags.size()); ++t) {
			Long const n = static_cast<Long>(tags[t].nx) * tags[t].ny * tags[t].nz;
			Long s = 0;
			do { // at least one block per tag (wait-only receive tags have no cells)
				btag.push_back(t);
				bstart.push_back(static_cast<int>(s));
				if (tags[t].kind == Send) {
					++nsendblocks;
				}
				s += kThreads;
			} while (s < n);
		}
		pl.nblocks = static_cast<int>(btag.size());
		pl.nsendblocks = nsendblocks;
		pl.nsend = static_cast<int>(send_to.size());
		pl.nrecv = static_cast<int>(recv_from.size());
		to_device(tags, pl.tags);
		to_device(btag, pl.btag);
		to_device(bstart, pl.bstart);
		to_device(send_to, pl.send_to);
		to_device(recv_from, pl.recv_from);
		pl.counter = static_cast<unsigned *>(amrex::The_Arena()->alloc(sizeof(unsigned)));
		hip_check(hipMemsetAsync(pl.counter, 0, sizeof(unsigned), amrex::Gpu::gpuStream()), "hipMemsetAsync");
		pl.slot = take_slot();
		amrex::Gpu::streamSynchronize();
	}

	auto plan(MultiFab &dst, MultiFab const &src, int kind, bool cross, IntVect const &dst_ng, IntVect const &src_ng, Periodicity const &period) -> Plan &
	{
		Shared::get().init();
		Key const key{&dst, &src, kind, cross};
		auto it = plans.find(key);
		if (it != plans.end()) {
			return *it->second;
		}
		auto pl = std::make_unique<Plan>();
		if (kind == 0) {
			build(*pl, dst, dst, dst.getFB(dst.nGrowVect(), period, cross), 0);
		} else {
			build(*pl, dst, src, dst.getCPC(dst_ng, src, src_ng, period), kind);
		}
		Plan &ref = *pl;
		plans[key] = std::move(pl);
		return ref;
	}

	static void run(Plan &pl)
	{
		Shared &sh = Shared::get();
		long long const epoch = ++sh.runs[pl.slot]; // counted on every rank, even with nothing to do
		if (pl.nblocks == 0) {
			return;
		}
		Args a{};
		a.tags = pl.tags.data();
		a.btag = pl.btag.data();
		a.bstart = pl.bstart.data();
		a.nsendblocks = pl.nsendblocks;
		a.counter = pl.counter;
		a.epoch = epoch;
		a.ready = sh.pool + sh.offset(pl.slot);
		a.done = sh.pool + sh.offset(pl.slot) + sh.nranks;
		a.peer_pool = sh.peer_pool.data();
		a.slot = sh.offset(pl.slot);
		a.nranks = sh.nranks;
		a.recv_from = pl.recv_from.data();
		a.nrecv = pl.nrecv;
		a.send_to = pl.send_to.data();
		a.nsend = pl.nsend;
		a.me = sh.me;
		hipLaunchKernelGGL(fac_exchange_kernel, dim3(pl.nblocks), dim3(kThreads), 0, amrex::Gpu::gpuStream(), a);
		AMREX_GPU_ERROR_CHECK();
	}

	auto push_plan(MultiFab &mf, Periodicity const &period) -> PushPlan &
	{
		Shared &sh = Shared::get();
		sh.init();
		auto it = push_plans.find(&mf);
		if (it != push_plans.end()) {
			return *it->second;
		}
		auto pl = std::make_unique<PushPlan>();
		auto const &fb = mf.getFB(IntVect(1), period, true); // face halos, width 1
		amrex::BoxArray const &ba = mf.boxArray();
		IntVect const ng = mf.nGrowVect();
		std::map<int, Location> const where = fab_locations(mf);
		std::vector<std::vector<PushTag>> per(mf.local_size());
		auto add = [&](amrex::FabArrayBase::CopyComTag const &t, Real *dst_fab) {
			Box const dfab = amrex::grow(ba[t.dstIndex], ng);
			PushTag g;
			g.region = t.sbox;
			g.shift = t.dbox.smallEnd() - t.sbox.smallEnd();
			g.dst = dst_fab;
			g.flo = dfab.smallEnd();
			g.js = dfab.length(0);
			g.ks = g.js * dfab.length(1);
			per[mf.localindex(t.srcIndex)].push_back(g);
		};
		if (fb.m_LocTags) {
			for (auto const &t : *fb.m_LocTags) {
				add(t, mf[t.dstIndex].dataPtr());
			}
		}
		std::vector<int> send_to;
		std::vector<int> recv_from;
		if (fb.m_SndTags) {
			for (auto const &[rank, tv] : *fb.m_SndTags) {
				send_to.push_back(rank);
				for (auto const &t : tv) {
					Location const &e = where.at(t.dstIndex);
					add(t, reinterpret_cast<Real *>(sh.open(rank, e.handle) + e.offset));
				}
			}
		}
		if (fb.m_RcvTags) {
			for (auto const &kv : *fb.m_RcvTags) {
				recv_from.push_back(kv.first);
			}
		}
		std::vector<PushTag> tags;
		std::vector<int> tstart;
		for (auto const &v : per) {
			tstart.push_back(static_cast<int>(tags.size()));
			tags.insert(tags.end(), v.begin(), v.end());
		}
		tstart.push_back(static_cast<int>(tags.size()));
		to_device(tags, pl->tags);
		to_device(tstart, pl->tstart);
		to_device(send_to, pl->send_to);
		to_device(recv_from, pl->recv_from);
		pl->nsend = static_cast<int>(send_to.size());
		pl->nrecv = static_cast<int>(recv_from.size());
		pl->slot = take_slot();
		amrex::Gpu::streamSynchronize();
		PushPlan &ref = *pl;
		push_plans[&mf] = std::move(pl);
		return ref;
	}
};

FACIpc::FACIpc() : impl_(std::make_unique<Impl>()) { AMREX_ALWAYS_ASSERT_WITH_MESSAGE(available(), "FACIpc: needs every rank on one node"); }

FACIpc::~FACIpc() = default;

auto FACIpc::available() -> bool
{
	static int const result = [] {
		MPI_Comm node = MPI_COMM_NULL;
		MPI_Comm_split_type(amrex::ParallelDescriptor::Communicator(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
		int n = 0;
		MPI_Comm_size(node, &n);
		MPI_Comm_free(&node);
		int all = n == amrex::ParallelDescriptor::NProcs() ? 1 : 0;
		amrex::ParallelDescriptor::ReduceIntMin(all);
		return all;
	}();
	return result != 0;
}

void FACIpc::fill_boundary(MultiFab &mf, Periodicity const &period, bool cross)
{
	Impl::run(impl_->plan(mf, mf, 0, cross, mf.nGrowVect(), mf.nGrowVect(), period));
}

void FACIpc::parallel_copy(MultiFab &dst, MultiFab const &src, IntVect const &src_ng, IntVect const &dst_ng, Periodicity const &period)
{
	Impl::run(impl_->plan(dst, src, 1, false, dst_ng, src_ng, period));
}

void FACIpc::parallel_add(MultiFab &dst, MultiFab const &src, IntVect const &src_ng, IntVect const &dst_ng, Periodicity const &period)
{
	Impl::run(impl_->plan(dst, src, 2, false, dst_ng, src_ng, period));
}

auto FACIpc::push_plan(MultiFab &mf, Periodicity const &period) -> PushView
{
	PushPlan const &pl = impl_->push_plan(mf, period);
	return PushView{pl.tags.data(), pl.tstart.data()};
}

void FACIpc::push_sync(MultiFab &mf, Periodicity const &period)
{
	PushPlan const &pl = impl_->push_plan(mf, period);
	Shared &sh = Shared::get();
	long long const epoch = ++sh.runs[pl.slot];
	if (pl.nsend == 0 && pl.nrecv == 0) {
		return;
	}
	hipLaunchKernelGGL(fac_push_sync_kernel, dim3(1), dim3(64), 0, amrex::Gpu::gpuStream(), sh.pool, sh.peer_pool.data(), sh.offset(pl.slot), sh.nranks,
			   sh.me, epoch, pl.send_to.data(), pl.nsend, pl.recv_from.data(), pl.nrecv);
	AMREX_GPU_ERROR_CHECK();
}

#else

struct FACIpc::Impl {};

FACIpc::FACIpc() { amrex::Abort("FACIpc: needs a HIP build"); }
FACIpc::~FACIpc() = default;
auto FACIpc::available() -> bool { return false; }
void FACIpc::fill_boundary(amrex::MultiFab & /*mf*/, amrex::Periodicity const & /*period*/, bool /*cross*/) {}
void FACIpc::parallel_copy(amrex::MultiFab & /*dst*/, amrex::MultiFab const & /*src*/, amrex::IntVect const & /*src_ng*/, amrex::IntVect const & /*dst_ng*/,
			   amrex::Periodicity const & /*period*/)
{
}
void FACIpc::parallel_add(amrex::MultiFab & /*dst*/, amrex::MultiFab const & /*src*/, amrex::IntVect const & /*src_ng*/, amrex::IntVect const & /*dst_ng*/,
			  amrex::Periodicity const & /*period*/)
{
}
auto FACIpc::push_plan(amrex::MultiFab & /*mf*/, amrex::Periodicity const & /*period*/) -> PushView { return {}; }
void FACIpc::push_sync(amrex::MultiFab & /*mf*/, amrex::Periodicity const & /*period*/) {}

#endif

} // namespace quokka::fld
