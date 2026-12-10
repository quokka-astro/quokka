#include "CompositeExchange.H"

#include <AMReX_Arena.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <map>
#include <utility>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

auto buffer_array(Real *p, Box const &b, int ncomp) -> Array4<Real>
{
	Dim3 const lo = amrex::lbound(b);
	Dim3 const hi = amrex::ubound(b);
	return Array4<Real>(p, lo, Dim3{hi.x + 1, hi.y + 1, hi.z + 1}, ncomp);
}

// What identifies an operation's plan: the operation, the fields' layouts
// and the data of their local fabs.
struct OpKey {
	int kind;
	void const *dst;
	void const *src;
	FabArrayBase::BDKey dstkey;
	FabArrayBase::BDKey srckey;
	int scomp, dcomp, ncomp;
	IntVect srcng, dstng;
	// the fields' allocations (a field reallocated at the same address can have other ghost
	// widths or components: its fabs' data, and so the plan's offsets, differ)
	IntVect dst_grow, src_grow;
	int dst_ncomp, src_ncomp;
	// Held so that the layouts' shared data, whose addresses the BDKeys are, cannot be freed and
	// another layout made at the same address while this key exists.
	BoxArray dst_ba, src_ba;
	DistributionMapping dst_dm, src_dm;
	Box period_domain;
	IntVect periodic;
	auto operator==(OpKey const &o) const -> bool
	{
		return kind == o.kind && dst == o.dst && src == o.src && dstkey == o.dstkey && srckey == o.srckey && scomp == o.scomp && dcomp == o.dcomp &&
		       ncomp == o.ncomp && srcng == o.srcng && dstng == o.dstng && dst_grow == o.dst_grow && src_grow == o.src_grow &&
		       dst_ncomp == o.dst_ncomp && src_ncomp == o.src_ncomp && period_domain == o.period_domain && periodic == o.periodic;
	}
};

auto make_key(CompositeExchange::Op const &op) -> OpKey
{
	IntVect periodic;
	for (int d = 0; d < AMREX_SPACEDIM; ++d) {
		periodic[d] = op.period.isPeriodic(d) ? 1 : 0;
	}
	return OpKey{.kind = static_cast<int>(op.kind),
		     .dst = op.dst,
		     .src = op.src,
		     .dstkey = op.dst->getBDKey(),
		     .srckey = op.src->getBDKey(),
		     .scomp = op.scomp,
		     .dcomp = op.dcomp,
		     .ncomp = op.ncomp,
		     .srcng = op.srcng,
		     .dstng = op.dstng,
		     .dst_grow = op.dst->nGrowVect(),
		     .src_grow = op.src->nGrowVect(),
		     .dst_ncomp = op.dst->nComp(),
		     .src_ncomp = op.src->nComp(),
		     .dst_ba = op.dst->boxArray(),
		     .src_ba = op.src->boxArray(),
		     .dst_dm = op.dst->DistributionMap(),
		     .src_dm = op.src->DistributionMap(),
		     .period_domain = op.period.Domain(),
		     .periodic = periodic};
}

void append_data_pointers(std::vector<void const *> &out, MultiFab const &mf)
{
	for (int li = 0; li < mf.local_size(); ++li) {
		out.push_back(mf.atLocalIdx(li).dataPtr());
	}
}

} // namespace

auto CompositeExchange::fillBoundary(MultiFab &mf, int scomp, int ncomp, IntVect const &nghost, Periodicity const &period) -> Op
{
	Op op;
	op.kind = Op::Kind::FillBoundary;
	op.dst = &mf;
	op.src = &mf;
	op.scomp = scomp;
	op.dcomp = scomp;
	op.ncomp = ncomp;
	op.dstng = nghost;
	op.period = period;
	return op;
}

auto CompositeExchange::parallelCopy(MultiFab &dst, MultiFab const &src, int scomp, int dcomp, int ncomp, IntVect const &srcng, IntVect const &dstng,
				     Periodicity const &period) -> Op
{
	Op op;
	op.kind = Op::Kind::ParallelCopy;
	op.dst = &dst;
	op.src = &src;
	op.scomp = scomp;
	op.dcomp = dcomp;
	op.ncomp = ncomp;
	op.srcng = srcng;
	op.dstng = dstng;
	op.period = period;
	return op;
}

void CompositeExchange::TagList::assign(std::vector<CopyTag> const &host)
{
	std::vector<Long> host_start(host.size() + 1);
	Long n = 0;
	for (std::size_t t = 0; t < host.size(); ++t) {
		host_start[t] = n;
		n += host[t].box.numPts();
	}
	host_start[host.size()] = n;
	ncells = n;
	tags.resize(host.size());
	start.resize(host_start.size());
	if (!host.empty()) {
		Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), tags.begin());
	}
	Gpu::copy(Gpu::hostToDevice, host_start.begin(), host_start.end(), start.begin());
}

void CompositeExchange::TagList::run() const
{
	if (ncells == 0) {
		return;
	}
	CopyTag const *t = tags.data();
	Long const *s = start.data();
	int const ntags = static_cast<int>(tags.size());
	ParallelFor(ncells, [=] AMREX_GPU_DEVICE(Long idx) noexcept {
		int lo = 0;
		int hi = ntags - 1;
		while (lo < hi) { // the last tag that starts at or before idx
			int const mid = (lo + hi + 1) / 2;
			if (s[mid] <= idx) {
				lo = mid;
			} else {
				hi = mid - 1;
			}
		}
		CopyTag const &tag = t[lo];
		Long const r = idx - s[lo];
		IntVect const len = tag.box.length();
		Long const plane = static_cast<Long>(len[0]) * len[1];
		int const k = static_cast<int>(r / plane);
		Long const rem = r - k * plane;
		int const j = static_cast<int>(rem / len[0]);
		int const i = static_cast<int>(rem - static_cast<Long>(j) * len[0]);
		IntVect const d = tag.box.smallEnd() + IntVect(AMREX_D_DECL(i, j, k));
		IntVect const src = d + tag.soff;
		for (int n = 0; n < tag.ncomp; ++n) {
			tag.dst(d, tag.dcomp + n) = tag.src(src, tag.scomp + n);
		}
	});
}

struct CompositeExchange::Plan {
	std::vector<OpKey> keys;
	std::vector<void const *> data;
	Long last_use = 0;
	TagList local;
	TagList pack;
	TagList unpack;
	std::vector<int> send_rank, recv_rank;
	std::vector<Long> send_offset, send_count, recv_offset, recv_count; // in Reals
	Long send_total = 0;
	Long recv_total = 0;
	Real *send_buffer = nullptr; // device (host builds: host)
	Real *recv_buffer = nullptr;
	Real *send_host = nullptr; // pinned staging when MPI cannot take device memory
	Real *recv_host = nullptr;
	bool staged = false;

	Plan() = default;
	Plan(Plan const &) = delete;
	auto operator=(Plan const &) -> Plan & = delete;
	~Plan()
	{
		// a plan is dropped between exchanges: its buffers are no longer in use once the stream drains
		Gpu::streamSynchronize();
		for (Real *p : {send_buffer, recv_buffer}) {
			if (p != nullptr) {
				The_Comms_Arena()->free(p);
			}
		}
		for (Real *p : {send_host, recv_host}) {
			if (p != nullptr) {
				The_Pinned_Arena()->free(p);
			}
		}
	}
};

CompositeExchange::CompositeExchange() = default;
CompositeExchange::~CompositeExchange() = default;

auto CompositeExchange::find_or_build(std::vector<Op> const &ops) -> Plan &
{
	std::vector<OpKey> keys;
	keys.reserve(ops.size());
	std::vector<void const *> data;
	for (auto const &op : ops) {
		keys.push_back(make_key(op));
		append_data_pointers(data, *op.dst);
		if (op.src != op.dst) {
			append_data_pointers(data, *op.src);
		}
	}
	++m_uses;
	for (auto &p : m_plans) {
		if (p->keys == keys && p->data == data) {
			p->last_use = m_uses;
			return *p;
		}
	}
	BL_PROFILE("FLD::CompositeExchange::build"); // NOLINT(misc-const-correctness)
	constexpr std::size_t max_plans = 8;
	if (m_plans.size() >= max_plans) {
		auto oldest = std::min_element(m_plans.begin(), m_plans.end(), [](auto const &x, auto const &y) { return x->last_use < y->last_use; });
		m_plans.erase(oldest);
	}
	auto plan = std::make_unique<Plan>();
	plan->keys = std::move(keys);
	plan->data = std::move(data);
	plan->last_use = m_uses;

	// The tags of each operation, the remote ones grouped by rank in operation order.
	struct Remote {
		int op;
		FabArrayBase::CopyComTag tag;
	};
	std::map<int, std::vector<Remote>> sends;
	std::map<int, std::vector<Remote>> recvs;
	std::vector<CopyTag> local;
	for (int o = 0; o < static_cast<int>(ops.size()); ++o) {
		Op const &op = ops[o];
		FabArrayBase::CommMetaData const *md = nullptr;
		if (op.kind == Op::Kind::FillBoundary) {
			md = &op.dst->getFB(op.dstng, op.period);
		} else {
			md = &op.dst->getCPC(op.dstng, *op.src, op.srcng, op.period);
		}
		for (auto const &tag : *md->m_LocTags) {
			local.push_back(CopyTag{op.src->const_array(tag.srcIndex), op.dst->array(tag.dstIndex), tag.dbox,
						tag.sbox.smallEnd() - tag.dbox.smallEnd(), op.scomp, op.dcomp, op.ncomp});
		}
		for (auto const &[rank, tags] : *md->m_SndTags) {
			for (auto const &tag : tags) {
				sends[rank].push_back(Remote{o, tag});
			}
		}
		for (auto const &[rank, tags] : *md->m_RcvTags) {
			for (auto const &tag : tags) {
				recvs[rank].push_back(Remote{o, tag});
			}
		}
	}
	plan->local.assign(local);

	for (auto const &[rank, list] : sends) {
		Long n = 0;
		for (auto const &r : list) {
			n += r.tag.sbox.numPts() * ops[r.op].ncomp;
		}
		plan->send_rank.push_back(rank);
		plan->send_offset.push_back(plan->send_total);
		plan->send_count.push_back(n);
		plan->send_total += n;
	}
	for (auto const &[rank, list] : recvs) {
		Long n = 0;
		for (auto const &r : list) {
			n += r.tag.dbox.numPts() * ops[r.op].ncomp;
		}
		plan->recv_rank.push_back(rank);
		plan->recv_offset.push_back(plan->recv_total);
		plan->recv_count.push_back(n);
		plan->recv_total += n;
	}
	auto const bytes = [](Long n) { return static_cast<std::size_t>(n) * sizeof(Real); };
	if (plan->send_total > 0) {
		plan->send_buffer = static_cast<Real *>(The_Comms_Arena()->alloc(bytes(plan->send_total)));
	}
	if (plan->recv_total > 0) {
		plan->recv_buffer = static_cast<Real *>(The_Comms_Arena()->alloc(bytes(plan->recv_total)));
	}
#ifdef AMREX_USE_GPU
	plan->staged = !ParallelDescriptor::UseGpuAwareMpi();
	if (plan->staged) {
		if (plan->send_total > 0) {
			plan->send_host = static_cast<Real *>(The_Pinned_Arena()->alloc(bytes(plan->send_total)));
		}
		if (plan->recv_total > 0) {
			plan->recv_host = static_cast<Real *>(The_Pinned_Arena()->alloc(bytes(plan->recv_total)));
		}
	}
#endif

	std::vector<CopyTag> pack;
	std::size_t r = 0;
	for (auto const &[rank, list] : sends) {
		Real *p = plan->send_buffer + plan->send_offset[r++];
		for (auto const &x : list) {
			Op const &op = ops[x.op];
			pack.push_back(
			    CopyTag{op.src->const_array(x.tag.srcIndex), buffer_array(p, x.tag.sbox, op.ncomp), x.tag.sbox, IntVect(0), op.scomp, 0, op.ncomp});
			p += x.tag.sbox.numPts() * op.ncomp;
		}
	}
	plan->pack.assign(pack);
	std::vector<CopyTag> unpack;
	r = 0;
	for (auto const &[rank, list] : recvs) {
		Real *p = plan->recv_buffer + plan->recv_offset[r++];
		for (auto const &x : list) {
			Op const &op = ops[x.op];
			Array4<Real const> const buf = buffer_array(p, x.tag.dbox, op.ncomp);
			unpack.push_back(CopyTag{buf, op.dst->array(x.tag.dstIndex), x.tag.dbox, IntVect(0), 0, op.dcomp, op.ncomp});
			p += x.tag.dbox.numPts() * op.ncomp;
		}
	}
	plan->unpack.assign(unpack);
	m_plans.push_back(std::move(plan));
	return *m_plans.back();
}

void CompositeExchange::execute(std::vector<Op> const &ops)
{
	BL_PROFILE("FLD::CompositeExchange::execute"); // NOLINT(misc-const-correctness)
	if (ops.empty()) {
		return;
	}
	Plan &plan = find_or_build(ops);
#ifdef AMREX_USE_MPI
	bool const remote = !plan.send_rank.empty() || !plan.recv_rank.empty();
	// every rank takes a sequence number, so that the tags agree
	int const tag = ParallelDescriptor::SeqNum();
	std::vector<MPI_Request> recv_requests(plan.recv_rank.size(), MPI_REQUEST_NULL);
	std::vector<MPI_Request> send_requests(plan.send_rank.size(), MPI_REQUEST_NULL);
	MPI_Comm const comm = ParallelDescriptor::Communicator();
	MPI_Datatype const type = ParallelDescriptor::Mpi_typemap<Real>::type();
	Real *const recv_target = plan.staged ? plan.recv_host : plan.recv_buffer;
	Real *const send_source = plan.staged ? plan.send_host : plan.send_buffer;
	for (std::size_t i = 0; i < plan.recv_rank.size(); ++i) {
		MPI_Irecv(recv_target + plan.recv_offset[i], static_cast<int>(plan.recv_count[i]), type, plan.recv_rank[i], tag, comm, &recv_requests[i]);
	}
	if (!plan.send_rank.empty()) {
		plan.pack.run();
		Gpu::streamSynchronize(); // the buffer must be complete before MPI reads it
#ifdef AMREX_USE_GPU
		if (plan.staged) {
			Gpu::dtoh_memcpy(plan.send_host, plan.send_buffer, static_cast<std::size_t>(plan.send_total) * sizeof(Real));
		}
#endif
		for (std::size_t i = 0; i < plan.send_rank.size(); ++i) {
			MPI_Isend(send_source + plan.send_offset[i], static_cast<int>(plan.send_count[i]), type, plan.send_rank[i], tag, comm,
				  &send_requests[i]);
		}
	}
	plan.local.run();
	if (remote) {
		MPI_Waitall(static_cast<int>(recv_requests.size()), recv_requests.data(), MPI_STATUSES_IGNORE);
#ifdef AMREX_USE_GPU
		if (plan.staged && plan.recv_total > 0) {
			Gpu::htod_memcpy_async(plan.recv_buffer, plan.recv_host, static_cast<std::size_t>(plan.recv_total) * sizeof(Real));
		}
#endif
		plan.unpack.run();
		MPI_Waitall(static_cast<int>(send_requests.size()), send_requests.data(), MPI_STATUSES_IGNORE);
#ifdef AMREX_USE_GPU
		if (plan.staged && plan.recv_total > 0) {
			Gpu::streamSynchronize(); // the next exchange receives into the staging buffer again
		}
#endif
	}
#else
	plan.local.run();
#endif
}

} // namespace quokka::fld
