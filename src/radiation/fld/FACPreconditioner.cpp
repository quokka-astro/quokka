#include "FACPreconditioner.H"
#include "CompositeABecOperator.H"
#include "CompositeGridTopology.H"
#include "FACIpc.H"
#include "HostStaging.H"

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_iMultiFab.H>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

// Physical boundary of each face (lo x, hi x, lo y, ...).
enum FaceBC : int { BCPeriodic = 0, BCDirichlet = 1, BCNeumann = 2, BCRobin = 3 };

// What a stencil kernel needs, by value.
struct FACCtx {
	Box domain;
	Box cdomain; // the coarser level's domain (coarse/fine interpolation)
	GpuArray<int, 3> periodic{};
	GpuArray<Real, 3> dx{};
	GpuArray<Real, 3> dxinv2{};
	Real alpha = 0;
	Real beta = 1;
	GpuArray<int, 6> bc{};
	int has_cf = 0; // the level has coarse/fine ghost cells
	int cfmode = 0; // coarse/fine ghost cells: 0 zero, 1 interpolated from the coarse patch
	int ng = 1;	// halo width of the solution arrays (valid box = array box shrunk by ng)
	// coarse/fine ghost cells as the composite operator's Hypre stencil (CompositeGridTopology):
	// quadratic in the normal direction through the transversely interpolated coarse value and
	// the first two fine cells, with these weights (refinement ratio 2); else linear coarse
	// interpolation
	int cf_hypre = 1;
	Real wc = Real(8.0 / 15.0);
	Real wf1 = Real(2.0 / 3.0);
	Real wf2 = Real(-1.0 / 5.0);
};

// One cell's view of a level's arrays: the MultiArray4 handles and the box index, looked up
// on access (a per-thread copy of a dozen Array4 descriptors, indexed by direction at run
// time, went to scratch memory on the GPU).
struct FACCell {
	MultiArray4<Real const> xm;
	MultiArray4<Real const> am;
	MultiArray4<Real const> B0, B1, B2;
	MultiArray4<int const> cfmm;  // 0 valid / same-level halo, 1 coarse/fine ghost (with has_cf)
	MultiArray4<Real const> cpm;  // coarse patch (with has_cf)
	MultiArray4<int const> cum;   // 1 where the coarse patch cell is an uncovered coarse cell
	MultiArray4<Real const> cfm3; // coarse/fine ghost cells: wc * coarse_face_value per direction
	MultiArray4<Real const> ram;  // Robin a, b in the exterior ghost cells
	MultiArray4<Real const> rbm;
	int b = 0;

	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto xa() const noexcept -> Array4<Real const> const & { return xm[b]; }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto x(IntVect const &n) const noexcept -> Real { return xm[b](n); }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto a(IntVect const &n) const noexcept -> Real { return am[b](n); }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto B(int d, IntVect const &n) const noexcept -> Real
	{
		return d == 0 ? B0[b](n) : (d == 1 ? B1[b](n) : B2[b](n));
	}
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto cfm(IntVect const &n) const noexcept -> int { return cfmm[b](n); }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto cp() const noexcept -> Array4<Real const> const & { return cpm[b]; }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto cf(IntVect const &n, int d) const noexcept -> Real { return cfm3[b](n, d); }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto ra(IntVect const &n) const noexcept -> Real { return ram[b](n); }
	[[nodiscard]] AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto rb(IntVect const &n) const noexcept -> Real { return rbm[b](n); }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto outside(FACCtx const &c, IntVect const &n) noexcept -> bool
{
	for (int d = 0; d < 3; ++d) {
		if (c.periodic[d] == 0 && (n[d] < c.domain.smallEnd(d) || n[d] > c.domain.bigEnd(d))) {
			return true;
		}
	}
	return false;
}

// Linear interpolation of the coarse patch at the centre of fine cell n; one-sided slopes
// next to a non-periodic boundary of the coarse domain.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto interp_coarse(FACCtx const &c, Array4<Real const> const &cp, IntVect const &n) noexcept -> Real
{
	IntVect const ic(n[0] >> 1, n[1] >> 1, n[2] >> 1);
	Real const v0 = cp(ic);
	Real v = v0;
	for (int d = 0; d < 3; ++d) {
		IntVect e(0);
		e[d] = 1;
		IntVect const lo = ic - e;
		IntVect const hi = ic + e;
		bool const okl = c.periodic[d] != 0 || lo[d] >= c.cdomain.smallEnd(d);
		bool const okh = c.periodic[d] != 0 || hi[d] <= c.cdomain.bigEnd(d);
		Real s = 0;
		if (okl && okh) {
			s = Real(0.5) * (cp(hi) - cp(lo));
		} else if (okh) {
			s = cp(hi) - v0;
		} else if (okl) {
			s = v0 - cp(lo);
		}
		v += ((n[d] & 1) ? Real(0.25) : Real(-0.25)) * s;
	}
	return v;
}

// The coarse value at the transverse centre of the fine face of cell iv in direction d, side
// `side`: from the coarse cell across the face and its uncovered transverse neighbours,
// quadratic where both are available, else linear, plus the 3-D cross term (as
// coarse_face_interpolation in CompositeGridTopology.cpp, after HypreMLABecLap).
// It depends only on the ghost cell g (the fine cell's transverse offsets are g's) and on d.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto coarse_face_value(Array4<Real const> const &cp, Array4<int const> const &cu, IntVect const &g, int d) noexcept -> Real
{
	IntVect const iv = g;
	IntVect const coarse(g[0] >> 1, g[1] >> 1, g[2] >> 1);
	Real v = cp(coarse);
	Real xt[3] = {0, 0, 0};
	for (int t = 1; t < 3; ++t) {
		int const dd = (d + t) % 3;
		Real const x = Real(-0.5) + (static_cast<Real>(iv[dd] - (iv[dd] >> 1) * 2) + Real(0.5)) * Real(0.5);
		xt[t] = x;
		IntVect e(0);
		e[dd] = 1;
		bool const lo = cu(coarse - e) != 0;
		bool const hi = cu(coarse + e) != 0;
		if (lo && hi) {
			v += Real(0.5) * x * (x - Real(1)) * cp(coarse - e) + Real(0.5) * x * (x + Real(1)) * cp(coarse + e) - x * x * cp(coarse);
		} else if (hi) {
			v += x * (cp(coarse + e) - cp(coarse));
		} else if (lo) {
			v += -x * (cp(coarse - e) - cp(coarse));
		}
	}
	IntVect e1(0);
	e1[(d + 1) % 3] = 1;
	IntVect e2(0);
	e2[(d + 2) % 3] = 1;
	if (cu(coarse - e1 - e2) != 0 && cu(coarse + e1 - e2) != 0 && cu(coarse - e1 + e2) != 0 && cu(coarse + e1 + e2) != 0) {
		Real const cross = Real(0.25) * xt[1] * xt[2];
		v += cross * (cp(coarse - e1 - e2) + cp(coarse + e1 + e2) - cp(coarse - e1 + e2) - cp(coarse + e1 - e2));
	}
	return v;
}

// Homogeneous physical boundary: exterior ghost = c1 * x(iv) across face (d, side).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto bc_c1(FACCtx const &c, FACCell const &A, IntVect const &iv, int d, int side) noexcept -> Real
{
	int const type = c.bc[2 * d + (side > 0 ? 1 : 0)];
	if (type == BCDirichlet) {
		return Real(-1);
	}
	if (type == BCRobin) { // a phi + b dphi/dn = 0, with a and b in the exterior ghost cell
		IntVect n = iv;
		n[d] += side;
		Real const a = A.ra(n);
		Real const b = A.rb(n);
		Real const den = Real(0.5) * a + b / c.dx[d];
		return den != Real(0) ? -(Real(0.5) * a - b / c.dx[d]) / den : Real(1);
	}
	return Real(1); // Neumann
}

// 0: interior or same-level halo, 1: coarse/fine ghost, 2: physical boundary
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto nbr_kind(FACCtx const &c, FACCell const &A, IntVect const &n) noexcept -> int
{
	if (outside(c, n)) {
		return 2;
	}
	if (c.has_cf != 0 && A.cfm(n) == 1) {
		return 1;
	}
	return 0;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto nbr_val(FACCtx const &c, FACCell const &A, IntVect const &iv, int d, int side) noexcept -> Real
{
	IntVect n = iv;
	n[d] += side;
	int const k = nbr_kind(c, A, n);
	if (k == 0) {
		return A.x(n);
	}
	if (k == 1) {
		if (c.cf_hypre != 0) {
			IntVect f2 = iv;
			f2[d] -= side;
			Real const coarse = c.cfmode != 0 ? A.cf(n, d) : Real(0); // precomputed (fill_cf)
			return coarse + c.wf1 * A.x(iv) + c.wf2 * A.x(f2);
		}
		return c.cfmode != 0 ? interp_coarse(c, A.cp(), n) : Real(0);
	}
	return bc_c1(c, A, iv, d, side) * A.x(iv);
}

// (L x)(iv)
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto apply_cell(FACCtx const &c, FACCell const &A, IntVect const &iv) noexcept -> Real
{
	Array4<Real const> const &xa = A.xa();
	Real const xi = xa(iv);
	Real ax = c.alpha * A.a(iv) * xi;
	int const g = c.ng;
	if (iv[0] > xa.begin[0] + g && iv[0] < xa.end[0] - 1 - g && iv[1] > xa.begin[1] + g && iv[1] < xa.end[1] - 1 - g && iv[2] > xa.begin[2] + g &&
	    iv[2] < xa.end[2] - 1 - g) { // all six neighbours in this box
		int const i = iv[0];
		int const j = iv[1];
		int const k = iv[2];
		Array4<Real const> const &b0 = A.B0[A.b];
		Array4<Real const> const &b1 = A.B1[A.b];
		Array4<Real const> const &b2 = A.B2[A.b];
		ax += c.beta * c.dxinv2[0] * (b0(i, j, k) * (xi - xa(i - 1, j, k)) - b0(i + 1, j, k) * (xa(i + 1, j, k) - xi));
		ax += c.beta * c.dxinv2[1] * (b1(i, j, k) * (xi - xa(i, j - 1, k)) - b1(i, j + 1, k) * (xa(i, j + 1, k) - xi));
		ax += c.beta * c.dxinv2[2] * (b2(i, j, k) * (xi - xa(i, j, k - 1)) - b2(i, j, k + 1) * (xa(i, j, k + 1) - xi));
		return ax;
	}
	for (int d = 0; d < 3; ++d) {
		IntVect e(0);
		e[d] = 1;
		Real const xl = nbr_val(c, A, iv, d, -1);
		Real const xh = nbr_val(c, A, iv, d, +1);
		ax += c.beta * (A.B(d, iv) * (xi - xl) - A.B(d, iv + e) * (xh - xi)) * c.dxinv2[d];
	}
	return ax;
}

// The level matrix's diagonal (physical-boundary ghosts folded in).
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto diag_cell(FACCtx const &c, FACCell const &A, IntVect const &iv) noexcept -> Real
{
	Real diag = c.alpha * A.a(iv);
	for (int d = 0; d < 3; ++d) {
		IntVect e(0);
		e[d] = 1;
		for (int side = -1; side <= 1; side += 2) {
			IntVect n = iv;
			n[d] += side;
			Real const w = c.beta * (side < 0 ? A.B(d, iv) : A.B(d, iv + e)) * c.dxinv2[d];
			int const k = nbr_kind(c, A, n);
			if (k == 2) {
				diag += w * (Real(1) - bc_c1(c, A, iv, d, side));
			} else if (k == 1 && c.cf_hypre != 0) {
				diag += w * (Real(1) - c.wf1); // the ghost carries wf1 x(iv)
			} else {
				diag += w;
			}
		}
	}
	return diag;
}

// Restriction onto an uncovered coarse cell C across the coarse/fine face (D, side) of the
// coarsened fine box vb: minus the divergence over C of the fine correction's flux through
// that face (the mean of its four fine face fluxes; the coarse correction is zero).
template <int D>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE auto cf_ring_divergence(FACCtx const &c, FACCell const &A, Box const &vb, IntVect const &C, int side) noexcept -> Real
{
	constexpr int d1 = (D + 1) % 3;
	constexpr int d2 = (D + 2) % 3;
	int const fd = side > 0 ? 2 * vb.bigEnd(D) + 1 : 2 * vb.smallEnd(D);
	Real fsum = 0;
	for (int a2 = 0; a2 < 2; ++a2) {
		for (int a1 = 0; a1 < 2; ++a1) {
			IntVect f;
			f[D] = fd;
			f[d1] = 2 * C[d1] + a1;
			f[d2] = 2 * C[d2] + a2;
			IntVect g = f;
			g[D] += side;
			if (A.cfm(g) != 1) {
				continue; // a fine/fine face or the domain boundary
			}
			Real const xg = nbr_val(c, A, f, D, side);
			Real const xf = A.x(f);
			IntVect const face = side > 0 ? g : f;
			// flux in +D: -beta B (x_right - x_left) / dx_fine
			fsum += -c.beta * A.B(D, face) * (side > 0 ? (xg - xf) : (xf - xg)) / c.dx[D];
		}
	}
	return (side > 0 ? Real(1) : Real(-1)) * Real(0.25) * fsum / (Real(2) * c.dx[D]);
}

struct FACArrays {
	MultiArray4<Real const> a;
	GpuArray<MultiArray4<Real const>, 3> B;
	MultiArray4<int const> cfm;
	MultiArray4<Real const> cp;
	MultiArray4<int const> cu;
	MultiArray4<Real const> cf;
	MultiArray4<Real const> ra;
	MultiArray4<Real const> rb;
	bool has_cf = false;
	bool has_robin = false;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE auto cell_arrays(FACArrays const &m, MultiArray4<Real const> const &x, int b) -> FACCell
{
	FACCell A;
	A.xm = x;
	A.am = m.a;
	A.B0 = m.B[0];
	A.B1 = m.B[1];
	A.B2 = m.B[2];
	A.cfmm = m.cfm;
	A.cpm = m.cp;
	A.cum = m.cu;
	A.cfm3 = m.cf;
	A.ram = m.ra;
	A.rbm = m.rb;
	A.b = b;
	return A;
}

struct FACLevel {
	Geometry geom;
	BoxArray ba;
	DistributionMapping dm;
	MultiFab a; // coefficients: valid cells / faces only (the stencil reads nothing else)
	std::array<MultiFab, 3> B;
	MultiFab dinv;
	MultiFab ra; // Robin a, b (exterior ghost cells)
	MultiFab rb;
	bool has_cf = false;
	iMultiFab cfmask; // 1 ghost: 0 valid / same-level halo, 1 coarse/fine ghost, 2 outside the domain
	iMultiFab umask;  // 1 uncovered, 0 covered by the next finer level
	MultiFab cpatch;  // coarse data over each (coarsened, grown) box
	iMultiFab cumask; // on cpatch's boxes: 1 where the coarse cell is an uncovered cell of the coarse level
	MultiFab cfval;	  // 3 components, 1 ghost: the coarse part of each coarse/fine ghost value, per direction
	MultiFab crs;	  // the boxes coarsened, 1 ghost: the restriction sent to the coarse level
	Box cdomain;
	MultiFab res;	  // level residual
	MultiFab rhs;	  // MG levels: restricted residual
	MultiFab corr;	  // MG levels: correction
	bool agg = false; // gathered onto one box: reached through aggtmp (the finer level's boxes coarsened)
	MultiFab aggtmp;
};

class FACPreconditioner final : public CompositePreconditioner
{
      public:
	FACPreconditioner(CompositeABecOperator const &a_op, ABecCoefficients const &coefficients, MLABecAMGOptions const &options, int verbose)
	    : op(a_op), topology(a_op.topology()), nu1(options.mlmg_pre_smooth), nu2(options.mlmg_post_smooth), bottom(options.fac_bottom_sweeps),
	      agglomerate(options.fac_agglomerate != 0), verbose_(verbose), debug(options.fac_debug), fuse(options.fac_fuse != 0)
	{
		BL_PROFILE("FLD::FACPreconditioner::setup"); // NOLINT(misc-const-correctness)
		set_boundaries(coefficients);
		define_levels();
		set_coefficients(coefficients);
		if (debug >= 4) {
			check_operator(coefficients);
		}
		if (options.fac_ipc != 0) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(FACIpc::available(), "FAC preconditioner: fac_ipc needs a HIP build with every rank on one node");
			ipc = std::make_unique<FACIpc>();
		}
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!fuse || ipc, "FAC preconditioner: fac_fuse needs fac_ipc");
		if (fuse) { // a periodic image keeps a cell's colour only across an even domain
			for (auto const &lev : amr) {
				for (int d = 0; d < 3; ++d) {
					AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!lev.geom.isPeriodic(d) || lev.geom.Domain().length(d) % 2 == 0,
									 "FAC preconditioner: fac_fuse needs even periodic domains");
				}
			}
		}
		if (verbose_ > 0) {
			amrex::Print() << "FAC preconditioner: " << amr.size() << " AMR levels, " << mg.size() << " geometric levels on level 0 (coarsest "
				       << mg.back().geom.Domain().length(0) << "^3" << (mg.back().agg ? ", agglomerated" : "") << "), smoothing " << nu1 << "/"
				       << nu2 << ", bottom " << bottom << (ipc ? (fuse ? ", IPC exchanges, fused sweeps" : ", IPC exchanges") : "") << "\n";
		}
	}

	auto update(ABecCoefficients const &coefficients) -> bool override
	{
		BL_PROFILE("FLD::FACPreconditioner::update"); // NOLINT(misc-const-correctness)
		bool const had_robin = has_robin;
		set_boundaries(coefficients);
		AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_robin == had_robin, "FAC preconditioner: the boundary types changed; build it anew");
		set_coefficients(coefficients);
		return true;
	}

	// The rows are volume weighted (like the matrix): scatter them to the composite cells divided by
	// the cell volume, run one cycle, and gather the correction.
	void apply(AlgVector<Real> &lhs, AlgVector<Real> const &rhs) override
	{
		BL_PROFILE("FLD::FACPreconditioner::apply"); // NOLINT(misc-const-correctness)
		int const L = static_cast<int>(amr.size());
		Vector<MultiFab *> rptr(L);
		for (int l = 0; l < L; ++l) {
			rptr[l] = &rint[l];
		}
		op.toFields(rptr, rhs, CompositeABecOperator::RowScale::InverseVolume);
		cycle_on(GetVecOfConstPtrs(rint));
		op.toAlgebra(lhs, GetVecOfConstPtrs(eint), CompositeABecOperator::RowScale::None);
	}

	[[nodiscard]] auto appliesToFields() const noexcept -> bool override { return true; }

	void applyFields(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &input) override
	{
		BL_PROFILE("FLD::FACPreconditioner::apply"); // NOLINT(misc-const-correctness)
		int const L = static_cast<int>(amr.size());
		AMREX_ALWAYS_ASSERT(static_cast<int>(output.size()) == L && static_cast<int>(input.size()) == L);
		cycle_on(input);
		for (int l = 0; l < L; ++l) {
			MultiFab::Copy(*output[l], eint[l], 0, 0, 1, 0);
		}
	}

	void setVerbose(int verbose) override { verbose_ = verbose; }

      private:
	CompositeABecOperator const &op;
	CompositeGridTopology const &topology;
	int nu1;
	int nu2;
	int bottom;
	bool agglomerate;
	int verbose_;
	int debug;
	int ndebug_apply = 0;
	bool fuse;		     // red-black sweeps that push their boundary cells into the neighbours' halos (needs ipc)
	std::unique_ptr<FACIpc> ipc; // device-initiated exchanges on one node (HIP), or null: AMReX's (MPI)
	Real alpha = 0;
	Real beta = 1;
	GpuArray<int, 6> bc{};
	bool has_robin = false;
	std::vector<FACLevel> amr; // AMR levels, 0 = coarsest
	std::vector<FACLevel> mg;  // geometric levels on level 0 (mg[0] has amr[0]'s boxes)
	Vector<MultiFab> eint;	   // the cycle's correction (1 ghost) and residual
	Vector<MultiFab> rint;

	// --------------------------------------------------------------- setup
	void set_boundaries(ABecCoefficients const &coefficients)
	{
		alpha = coefficients.ascalar;
		beta = coefficients.bscalar;
		has_robin = false;
		for (int d = 0; d < 3; ++d) {
			for (int side = 0; side < 2; ++side) {
				LinOpBCType const t = side == 0 ? coefficients.lobc[d] : coefficients.hibc[d];
				int code = 0;
				if (t == LinOpBCType::Periodic) {
					code = BCPeriodic;
				} else if (t == LinOpBCType::Dirichlet) {
					code = BCDirichlet;
				} else if (t == LinOpBCType::Neumann) {
					code = BCNeumann;
				} else if (is_robin(t)) {
					code = BCRobin;
					has_robin = true;
				} else {
					amrex::Abort("FAC preconditioner: unsupported boundary type");
				}
				bc[2 * d + side] = code;
			}
		}
	}

	void define_level(FACLevel &L, Geometry const &geom, BoxArray const &ba, DistributionMapping const &dm) const
	{
		L.geom = geom;
		L.ba = ba;
		L.dm = dm;
		L.a.define(ba, dm, 1, 0);
		L.dinv.define(ba, dm, 1, 0);
		for (int d = 0; d < 3; ++d) {
			L.B[d].define(amrex::convert(ba, IntVect::TheDimensionVector(d)), dm, 1, 0);
		}
		if (has_robin) {
			L.ra.define(ba, dm, 1, 1);
			L.rb.define(ba, dm, 1, 1);
			L.ra.setVal(0);
			L.rb.setVal(0);
		}
		L.res.define(ba, dm, 1, 0);
		L.rhs.define(ba, dm, 1, 0);
		L.corr.define(ba, dm, 1, 1);
		L.corr.setVal(0);
	}

	void define_levels()
	{
		auto const &geom = topology.geometry();
		auto const &grids = topology.grids();
		auto const &dmap = topology.dmap();
		int const L = topology.numLevels();
		for (int l = 0; l + 1 < L; ++l) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(topology.refRatio()[l] == IntVect(2), "FAC preconditioner: refinement ratio 2 only");
		}
		amr.clear();
		amr.reserve(L);
		for (int l = 0; l < L; ++l) {
			amr.emplace_back();
			define_level(amr.back(), geom[l], grids[l], dmap[l]);
		}
		for (int l = 0; l < L; ++l) {
			FACLevel &lev = amr[l];
			if (l + 1 < L) {
				lev.umask = makeFineMask(lev.ba, lev.dm, amr[l + 1].ba, IntVect(2), 1, 0);
			} else {
				lev.umask.define(lev.ba, lev.dm, 1, 0);
				lev.umask.setVal(1);
			}
			if (l > 0) {
				lev.has_cf = true;
				lev.cdomain = amr[l - 1].geom.Domain();
				lev.cfmask.define(lev.ba, lev.dm, 1, 1);
				lev.cfmask.setVal(1);
				lev.cfmask.setVal(0, 0, 1, 0);
				lev.cfmask.FillBoundary(lev.geom.periodicity());
				FACCtx const c = ctx(lev, 0);
				auto const &m = lev.cfmask.arrays();
				ParallelFor(lev.cfmask, IntVect(1), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					if (outside(c, IntVect(i, j, k))) {
						m[b](i, j, k) = 2;
					}
				});
				BoxList bl;
				for (int ib = 0; ib < lev.ba.size(); ++ib) {
					bl.push_back(amrex::coarsen(amrex::grow(lev.ba[ib], 1), 2).grow(1));
				}
				lev.cpatch.define(BoxArray(std::move(bl)), lev.dm, 1, 0);
				lev.cpatch.setVal(0);
				lev.cumask.define(lev.cpatch.boxArray(), lev.dm, 1, 0);
				lev.cumask.setVal(0); // stays 0 outside the coarse domain
				lev.cumask.ParallelCopy(amr[l - 1].umask, 0, 0, 1, IntVect(0), IntVect(0), amr[l - 1].geom.periodicity());
				lev.cfval.define(lev.ba, lev.dm, 3, 1);
				lev.cfval.setVal(0);
				lev.crs.define(amrex::coarsen(lev.ba, 2), lev.dm, 1, 1);
				lev.crs.setVal(0);
			}
		}
		// geometric levels on level 0
		mg.clear();
		mg.reserve(32);
		mg.emplace_back();
		define_level(mg[0], amr[0].geom, amr[0].ba, amr[0].dm);
		while (true) {
			FACLevel const &f = mg.back();
			bool coarsenable = true;
			for (int ib = 0; ib < f.ba.size(); ++ib) {
				for (int d = 0; d < 3; ++d) {
					if (f.ba[ib].length(d) % 2 != 0 || f.ba[ib].length(d) / 2 < 2) {
						coarsenable = false;
					}
				}
			}
			Box const cdom = amrex::coarsen(f.geom.Domain(), 2);
			bool gather = false;
			if (!coarsenable) {
				bool even = true;
				for (int d = 0; d < 3; ++d) {
					even = even && f.geom.Domain().length(d) % 2 == 0 && cdom.length(d) >= 2;
				}
				if (!agglomerate || f.ba.size() == 1 || !even) {
					break;
				}
				gather = true;
			}
			BoxArray cba = f.ba;
			cba.coarsen(2);
			Geometry const cgeom(cdom, f.geom.ProbDomain(), f.geom.Coord(), f.geom.isPeriodic());
			DistributionMapping const fdm = f.dm;
			mg.emplace_back();
			FACLevel &c = mg.back();
			if (gather) {
				c.agg = true;
				c.aggtmp.define(cba, fdm, 1, has_robin ? 1 : 0);
				define_level(c, cgeom, BoxArray(cgeom.Domain()), DistributionMapping(Vector<int>{0}));
			} else {
				define_level(c, cgeom, cba, fdm);
			}
		}
		for (auto &lev : mg) {
			lev.umask.define(lev.ba, lev.dm, 1, 0);
			lev.umask.setVal(1);
		}
		eint.resize(L);
		rint.resize(L);
		for (int l = 0; l < L; ++l) {
			eint[l].define(amr[l].ba, amr[l].dm, 1, 1);
			rint[l].define(amr[l].ba, amr[l].dm, 1, 0);
			eint[l].setVal(0);
			rint[l].setVal(0);
		}
	}

	[[nodiscard]] auto ctx(FACLevel const &lev, int cfmode) const -> FACCtx
	{
		FACCtx c;
		c.domain = lev.geom.Domain();
		c.cdomain = lev.cdomain;
		for (int d = 0; d < 3; ++d) {
			c.periodic[d] = lev.geom.isPeriodic(d) ? 1 : 0;
			c.dx[d] = lev.geom.CellSize(d);
			c.dxinv2[d] = Real(1) / (c.dx[d] * c.dx[d]);
		}
		c.alpha = alpha;
		c.beta = beta;
		c.bc = bc;
		c.has_cf = lev.has_cf ? 1 : 0;
		c.cfmode = cfmode;
		c.ng = 1;
		c.cf_hypre = topology.coarseFineStencil() == CoarseFineStencil::Hypre ? 1 : 0;
		return c;
	}

	[[nodiscard]] auto arrays(FACLevel const &lev) const -> FACArrays
	{
		FACArrays m;
		m.a = lev.a.const_arrays();
		for (int d = 0; d < 3; ++d) {
			m.B[d] = lev.B[d].const_arrays();
		}
		m.has_cf = lev.has_cf;
		if (lev.has_cf) {
			m.cfm = lev.cfmask.const_arrays();
			m.cp = lev.cpatch.const_arrays();
			m.cu = lev.cumask.const_arrays();
			m.cf = lev.cfval.const_arrays();
		}
		m.has_robin = has_robin;
		if (has_robin) {
			m.ra = lev.ra.const_arrays();
			m.rb = lev.rb.const_arrays();
		}
		return m;
	}

	// Coefficients of the AMR levels from the fields, then averaged onto the geometric levels.
	void set_coefficients(ABecCoefficients const &coefficients)
	{
		int const L = static_cast<int>(amr.size());
		AMREX_ALWAYS_ASSERT(static_cast<int>(coefficients.acoef.size()) == L && static_cast<int>(coefficients.bcoef.size()) == L);
		// No host sync after each AMReX average-down: one at the end.
		Gpu::NoSyncRegion const no_sync;
		// The coefficient fields are on the AMR levels' layout: a local copy (the Robin data with
		// each box's own exterior ghost cells, which it computes itself, and which are the only
		// ghost cells the stencil reads).
		auto const copy_in = [](MultiFab &dst, MultiFab const &src, int ng, Periodicity const &period) {
			if (dst.boxArray() == src.boxArray() && dst.DistributionMap() == src.DistributionMap() && src.nGrow() >= ng) {
				MultiFab::Copy(dst, src, 0, 0, 1, ng);
			} else {
				dst.ParallelCopy(src, 0, 0, 1, IntVect(ng), IntVect(ng), period);
			}
		};
		for (int l = 0; l < L; ++l) {
			FACLevel &lev = amr[l];
			copy_in(lev.a, *coefficients.acoef[l], 0, lev.geom.periodicity());
			for (int d = 0; d < 3; ++d) {
				copy_in(lev.B[d], *coefficients.bcoef[l][d], 0, lev.geom.periodicity());
			}
			if (has_robin) {
				AMREX_ALWAYS_ASSERT_WITH_MESSAGE(static_cast<int>(coefficients.robin.a.size()) == L &&
								     static_cast<int>(coefficients.robin.b.size()) == L,
								 "FAC preconditioner: Robin boundaries need robin.a and robin.b on every level");
				lev.ra.setVal(0);
				lev.rb.setVal(0);
				copy_in(lev.ra, *coefficients.robin.a[l], 1, lev.geom.periodicity());
				copy_in(lev.rb, *coefficients.robin.b[l], 1, lev.geom.periodicity());
			}
		}
		// As MLMG: the coarse AMR levels see the fine levels' coefficients averaged down where they are
		// covered (cells and the faces of the coarsened fine boxes), so that their corrections solve
		// the averaged fine operator there.  The composite rows read no coefficient of a covered cell
		// or of a coarse/fine face, so the operator is unchanged.
		for (int l = L - 1; l > 0; --l) {
			amrex::average_down(amr[l].a, amr[l - 1].a, 0, 1, IntVect(2));
			average_down_faces(Array<MultiFab const *, 3>{&amr[l].B[0], &amr[l].B[1], &amr[l].B[2]},
					   Array<MultiFab *, 3>{&amr[l - 1].B[0], &amr[l - 1].B[1], &amr[l - 1].B[2]}, IntVect(2), amr[l - 1].geom);
		}
		// mg[0] has amr[0]'s boxes
		MultiFab::Copy(mg[0].a, amr[0].a, 0, 0, 1, 0);
		for (int d = 0; d < 3; ++d) {
			MultiFab::Copy(mg[0].B[d], amr[0].B[d], 0, 0, 1, 0);
		}
		if (has_robin) {
			MultiFab::Copy(mg[0].ra, amr[0].ra, 0, 0, 1, 1);
			MultiFab::Copy(mg[0].rb, amr[0].rb, 0, 0, 1, 1);
		}
		for (std::size_t m = 1; m < mg.size(); ++m) {
			average_coefficients(mg[m - 1], mg[m]);
		}
		for (auto &lev : amr) {
			compute_diag(lev);
		}
		for (auto &lev : mg) {
			compute_diag(lev);
		}
		if (debug != 0) {
			for (std::size_t l = 0; l < amr.size(); ++l) {
				report_level("amr", static_cast<int>(l), amr[l]);
			}
			for (std::size_t m = 0; m < mg.size(); ++m) {
				report_level("mg", static_cast<int>(m), mg[m]);
			}
		}
		// The coefficient fields are borrowed for this call only, and average_coefficients' temporaries
		// are freed on return: wait for the kernels that read them.
		Gpu::streamSynchronize();
	}

	// Coarse geometric level from the finer one: cell and face averages, and Robin coefficients
	// averaged over the four fine exterior ghost cells of each coarse one.
	// Unless c is agglomerated, its boxes are f's coarsened, on f's ranks: the averages go straight
	// into c (no temporaries, no copies); otherwise through temporaries on f's layout.
	void average_coefficients(FACLevel const &f, FACLevel &c) const
	{
		bool const direct = !c.agg;
		BoxArray const cba = amrex::coarsen(f.ba, 2);
		MultiFab ta;
		std::array<MultiFab, 3> tb;
		MultiFab *pa = &c.a;
		Array<MultiFab *, 3> pb{&c.B[0], &c.B[1], &c.B[2]};
		if (!direct) {
			ta.define(cba, f.dm, 1, 0);
			pa = &ta;
			for (int d = 0; d < 3; ++d) {
				tb[d].define(amrex::convert(cba, IntVect::TheDimensionVector(d)), f.dm, 1, 0);
				pb[d] = &tb[d];
			}
		}
		amrex::average_down(f.a, *pa, 0, 1, IntVect(2));
		average_down_faces(Array<MultiFab const *, 3>{&f.B[0], &f.B[1], &f.B[2]}, pb, IntVect(2));
		if (!direct) {
			c.a.ParallelCopy(ta);
			for (int d = 0; d < 3; ++d) {
				c.B[d].ParallelCopy(tb[d]);
			}
			Gpu::streamSynchronize(); // ta, tb are freed on return
		}
		if (!has_robin) {
			return;
		}
		Box const fdom = f.geom.Domain();
		Box const cdom = c.geom.Domain();
		GpuArray<int, 3> per{};
		for (int d = 0; d < 3; ++d) {
			per[d] = c.geom.isPeriodic(d) ? 1 : 0;
		}
		for (int which = 0; which < 2; ++which) {
			MultiFab const &fr = which == 0 ? f.ra : f.rb;
			MultiFab &cr = which == 0 ? c.ra : c.rb;
			// Direct: each box writes its own exterior ghost cells straight across a face from its
			// valid cells, the only ones the stencil reads.
			MultiFab tr;
			if (!direct) {
				tr.define(cba, f.dm, 1, 1);
			}
			MultiFab &dst = direct ? cr : tr;
			dst.setVal(0);
			auto const &fa = fr.const_arrays();
			auto const &ta4 = dst.arrays();
			ParallelFor(dst, IntVect(1), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
				IntVect const n(i, j, k);
				// only the exterior ghost cells straight across a face from the box's valid cells (the
				// stencil reads no others): their fine children lie in the fine fab's ghost layer
				Box const vb = Box(ta4[b]).grow(-1);
				int nbox = 0;
				for (int d = 0; d < 3; ++d) {
					if (n[d] < vb.smallEnd(d) || n[d] > vb.bigEnd(d)) {
						++nbox;
					}
				}
				if (nbox != 1) {
					return;
				}
				int nout = 0;
				int dd = 0;
				int side = 0;
				for (int d = 0; d < 3; ++d) {
					if (per[d] == 0 && n[d] < cdom.smallEnd(d)) {
						++nout;
						dd = d;
						side = -1;
					} else if (per[d] == 0 && n[d] > cdom.bigEnd(d)) {
						++nout;
						dd = d;
						side = +1;
					}
				}
				if (nout != 1) {
					return;
				}
				int const d1 = (dd + 1) % 3;
				int const d2 = (dd + 2) % 3;
				Real s = 0;
				for (int a2 = 0; a2 < 2; ++a2) {
					for (int a1 = 0; a1 < 2; ++a1) {
						IntVect g;
						g[dd] = side < 0 ? fdom.smallEnd(dd) - 1 : fdom.bigEnd(dd) + 1;
						g[d1] = 2 * n[d1] + a1;
						g[d2] = 2 * n[d2] + a2;
						s += fa[b](g);
					}
				}
				ta4[b](n) = Real(0.25) * s;
			});
			// Each exterior ghost cell of the coarse level is straight across from exactly one box of tr;
			// tr's other ghost cells (edges, corners, next to neighbouring boxes) are zero and overlap it,
			// so add instead of copy (a copy lets a neighbour's zero land last: a = b = 0, a Neumann face).
			if (!direct) {
				cr.setVal(0);
				cr.ParallelAdd(tr, 0, 0, 1, IntVect(1), IntVect(1), c.geom.periodicity());
				Gpu::streamSynchronize(); // tr is freed at the end of this iteration
			}
		}
	}

	void compute_diag(FACLevel &lev) const
	{
		FACCtx const c = ctx(lev, 0);
		FACArrays const m = arrays(lev);
		auto const &di = lev.dinv.arrays();
		auto const &x = lev.corr.const_arrays(); // the diagonal does not depend on x
		ParallelFor(lev.dinv, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
			FACCell const A = cell_arrays(m, x, b);
			di[b](i, j, k) = Real(1) / diag_cell(c, A, IntVect(i, j, k));
		});
	}

	// --------------------------------------------------------------- operator check
	// Compare FAC's composite stencil with the assembled operator on random fields (fac_debug >= 4):
	//  A (random x on level l only): level-l rows against the level stencil with a zero coarse
	//    part of the coarse/fine ghosts, and the uncovered level-(l-1) rows next to level l
	//    (the ring) against minus the restriction's ring term;
	//  B (random x on level l-1 only): level-l rows next to a coarse/fine face against the level
	//    stencil fed by the coarse part of the ghosts alone.
	// Rows of level l next to cells covered by level l+1 are left out of A (FAC's level stencil
	// reads the covered values there; the composite operator uses level l+1's fluxes).
	void check_operator(ABecCoefficients const &coefficients)
	{
		int const L = static_cast<int>(amr.size());
		CompositeABecOperator ref_op(topology.geometry(), topology.grids(), topology.dmap());
		ref_op.assemble(coefficients);
		auto make = [&](int ng) {
			Vector<MultiFab> v(L);
			for (int l = 0; l < L; ++l) {
				v[l].define(amr[l].ba, amr[l].dm, 1, ng);
				v[l].setVal(0);
			}
			return v;
		};
		// adj[l]: uncovered level-l cells with a covered face neighbour
		Vector<iMultiFab> adj(L);
		for (int l = 0; l < L; ++l) {
			iMultiFab um(amr[l].ba, amr[l].dm, 1, 1);
			um.setVal(1);
			um.ParallelCopy(amr[l].umask, 0, 0, 1, IntVect(0), IntVect(0), amr[l].geom.periodicity());
			um.FillBoundary(amr[l].geom.periodicity());
			adj[l].define(amr[l].ba, amr[l].dm, 1, 0);
			auto const &u = um.const_arrays();
			auto const &a = adj[l].arrays();
			ParallelFor(adj[l], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
				int const n =
				    u[b](i - 1, j, k) * u[b](i + 1, j, k) * u[b](i, j - 1, k) * u[b](i, j + 1, k) * u[b](i, j, k - 1) * u[b](i, j, k + 1);
				a[b](i, j, k) = (u[b](i, j, k) == 1 && n == 0) ? 1 : 0;
			});
		}
		// category: 0 skip, else compare; returns max |ref|, max |ref - fac|, cells over 1e-8 relative
		auto compare = [&](char const *what, int l, MultiFab const &ref, MultiFab const &fac, iMultiFab const &cat, int want) {
			auto const &r = ref.const_arrays();
			auto const &f = fac.const_arrays();
			auto const &cm = cat.const_arrays();
			auto const red = ParReduce(TypeList<ReduceOpMax, ReduceOpMax>{}, TypeList<Real, Real>{}, ref, IntVect(0),
						   [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> GpuTuple<Real, Real> {
							   if (cm[b](i, j, k) != want) {
								   return {Real(0), Real(0)};
							   }
							   return {std::abs(r[b](i, j, k)), std::abs(r[b](i, j, k) - f[b](i, j, k))};
						   });
			Real rmax = amrex::get<0>(red);
			Real dmax = amrex::get<1>(red);
			ParallelDescriptor::ReduceRealMax(rmax);
			ParallelDescriptor::ReduceRealMax(dmax);
			Real const tol = Real(1e-8) * rmax;
			auto const nbad =
			    ParReduce(TypeList<ReduceOpSum>{}, TypeList<Long>{}, ref, IntVect(0),
				      [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> GpuTuple<Long> {
					      return (cm[b](i, j, k) == want && std::abs(r[b](i, j, k) - f[b](i, j, k)) > tol) ? Long(1) : Long(0);
				      });
			Long bad = nbad;
			ParallelDescriptor::ReduceLongSum(bad);
			amrex::Print() << "FAC check: " << what << " level " << l << ": max |A x| " << rmax << ", max |A x - FAC x| " << dmax << " ("
				       << (rmax > 0 ? dmax / rmax : Real(0)) << "), " << bad << " cells off\n";
		};
		auto apply_level = [&](int l, MultiFab &x, MultiFab &y, int cfmode) {
			FACLevel &lev = amr[l];
			x.FillBoundary(lev.geom.periodicity(), true);
			FACCtx const c = ctx(lev, cfmode);
			FACArrays const m = arrays(lev);
			auto const &xa = x.const_arrays();
			auto const &ya = y.arrays();
			ParallelFor(y, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				ya[bx](i, j, k) = apply_cell(c, cell_arrays(m, xa, bx), IntVect(i, j, k));
			});
		};
		for (int l = 0; l < L; ++l) {
			// ---- A: random x on level l only
			Vector<MultiFab> x = make(1);
			Vector<MultiFab> y = make(0);
			FillRandom(x[l], 0, 1);
			ref_op.apply(GetVecOfPtrs(y), GetVecOfConstPtrs(x));
			MultiFab yf(amr[l].ba, amr[l].dm, 1, 0);
			if (l > 0) {
				amr[l].cpatch.setVal(0);
				amr[l].cfval.setVal(0);
			}
			apply_level(l, x[l], yf, 0);
			// category 1: uncovered, not next to covered
			iMultiFab cat(amr[l].ba, amr[l].dm, 1, 0);
			{
				auto const &um = amr[l].umask.const_arrays();
				auto const &ad = adj[l].const_arrays();
				auto const &ca = cat.arrays();
				ParallelFor(cat, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					ca[b](i, j, k) = (um[b](i, j, k) == 1 && ad[b](i, j, k) == 0) ? 1 : 0;
				});
			}
			compare("A level rows", l, y[l], yf, cat, 1);
			if (l > 0) { // the ring on level l-1
				FACLevel &fl = amr[l];
				FACCtx const c = ctx(fl, 0);
				FACArrays const m = arrays(fl);
				auto const &xa = x[l].const_arrays();
				auto const &cr = fl.crs.arrays();
				ParallelFor(fl.crs, IntVect(1), [=] AMREX_GPU_DEVICE(int bx, int I, int J, int K) noexcept {
					Box const vb = Box(cr[bx]).grow(-1);
					IntVect const C(I, J, K);
					Real v = 0;
					int nout = 0;
					int d = 0;
					int side = 0;
					for (int dd = 0; dd < 3; ++dd) {
						if (C[dd] < vb.smallEnd(dd)) {
							++nout;
							d = dd;
							side = -1;
						} else if (C[dd] > vb.bigEnd(dd)) {
							++nout;
							d = dd;
							side = +1;
						}
					}
					if (nout == 1) {
						FACCell const A = cell_arrays(m, xa, bx);
						v = d == 0 ? cf_ring_divergence<0>(c, A, vb, C, side)
							   : (d == 1 ? cf_ring_divergence<1>(c, A, vb, C, side) : cf_ring_divergence<2>(c, A, vb, C, side));
					}
					cr[bx](C) = -v; // the residual update is minus the operator's action
				});
				MultiFab ring(amr[l - 1].ba, amr[l - 1].dm, 1, 0);
				ring.setVal(0);
				ring.ParallelAdd(fl.crs, 0, 0, 1, IntVect(1), IntVect(0), amr[l - 1].geom.periodicity());
				compare("A ring rows", l - 1, y[l - 1], ring, adj[l - 1], 1);
			}
			// ---- B: random x on level l-1 only; level-l rows next to a coarse/fine face
			if (l > 0) {
				Vector<MultiFab> xb = make(1);
				Vector<MultiFab> yb = make(0);
				FillRandom(xb[l - 1], 0, 1);
				ref_op.apply(GetVecOfPtrs(yb), GetVecOfConstPtrs(xb));
				FACLevel &fl = amr[l];
				fl.cpatch.ParallelCopy(xb[l - 1], 0, 0, 1, IntVect(0), IntVect(0), amr[l - 1].geom.periodicity());
				fill_cf(fl);
				MultiFab yfb(fl.ba, fl.dm, 1, 0);
				apply_level(l, xb[l], yfb, 1);
				iMultiFab cf(fl.ba, fl.dm, 1, 0);
				auto const &cfm = fl.cfmask.const_arrays();
				auto const &um = fl.umask.const_arrays();
				auto const &ca = cf.arrays();
				ParallelFor(cf, [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
					bool const near = cfm[b](i - 1, j, k) == 1 || cfm[b](i + 1, j, k) == 1 || cfm[b](i, j - 1, k) == 1 ||
							  cfm[b](i, j + 1, k) == 1 || cfm[b](i, j, k - 1) == 1 || cfm[b](i, j, k + 1) == 1;
					ca[b](i, j, k) = (near && um[b](i, j, k) == 1) ? 1 : 0;
				});
				compare("B coarse/fine rows", l, yb[l], yfb, cf, 1);
				fl.cpatch.setVal(0);
				fl.cfval.setVal(0);
			}
		}
		Gpu::streamSynchronize();
	}

	// --------------------------------------------------------------- debugging
	static void report(char const *what, int l, MultiFab const &mf, int ng)
	{
		Real const mn = mf.min(0, ng);
		Real const mx = mf.max(0, ng);
		Real const n1 = mf.norm1(0);
		amrex::Print() << "FAC debug: " << what << " " << l << ": min " << mn << " max " << mx << " norm1 " << n1 << " nan " << mf.contains_nan()
			       << "\n";
	}
	void report_level(char const *what, int l, FACLevel const &lev) const
	{
		std::string const w(what);
		report((w + " a").c_str(), l, lev.a, 0);
		for (int d = 0; d < 3; ++d) {
			report((w + " B" + std::to_string(d)).c_str(), l, lev.B[d], 0);
		}
		report((w + " dinv").c_str(), l, lev.dinv, 0);
		if (has_robin) {
			report((w + " ra").c_str(), l, lev.ra, 1);
			report((w + " rb").c_str(), l, lev.rb, 1);
		}
	}

	// The coarse part of the coarse/fine ghost values (constant while the level is smoothed).
	void fill_cf(FACLevel &lev) const
	{
		if (topology.coarseFineStencil() != CoarseFineStencil::Hypre) {
			return;
		}
		Real const wc = ctx(lev, 1).wc;
		auto const &cfm = lev.cfmask.const_arrays();
		auto const &cp = lev.cpatch.const_arrays();
		auto const &cu = lev.cumask.const_arrays();
		auto const &cf = lev.cfval.arrays();
		ParallelFor(lev.cfval, IntVect(1), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
			IntVect const g(i, j, k);
			if (cfm[b](g) != 1) {
				return;
			}
			for (int d = 0; d < 3; ++d) {
				cf[b](g, d) = wc * coarse_face_value(cp[b], cu[b], g, d);
			}
		});
	}

	// --------------------------------------------------------------- kernels
	static void zero(MultiFab &mf)
	{
		auto const &a = mf.arrays();
		ParallelFor(mf, mf.nGrowVect(), [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept { a[b](i, j, k) = Real(0); });
	}

	// Communication of the cycle's own arrays (which live as long as this object): by IPC or by AMReX.
	void fill_faces(MultiFab &x, Geometry const &geom) const
	{
		if (ipc) {
			ipc->fill_boundary(x, geom.periodicity(), true);
		} else {
			x.FillBoundary(geom.periodicity(), true);
		}
	}
	void copy(MultiFab &dst, MultiFab const &src, IntVect const &src_ng, IntVect const &dst_ng, Periodicity const &period) const
	{
		if (ipc) {
			ipc->parallel_copy(dst, src, src_ng, dst_ng, period);
		} else {
			dst.ParallelCopy(src, 0, 0, 1, src_ng, dst_ng, period);
		}
	}
	void add(MultiFab &dst, MultiFab const &src, IntVect const &src_ng, IntVect const &dst_ng, Periodicity const &period) const
	{
		if (ipc) {
			ipc->parallel_add(dst, src, src_ng, dst_ng, period);
		} else {
			dst.ParallelAdd(src, 0, 0, 1, src_ng, dst_ng, period);
		}
	}

	// out = b - A x (face halos of x filled first unless they are current)
	void residual(FACLevel const &lev, MultiFab &x, MultiFab const &b, MultiFab &out, bool halos_current = false) const
	{
		if (!halos_current) {
			fill_faces(x, lev.geom);
		}
		FACCtx const c = ctx(lev, 0);
		FACArrays const m = arrays(lev);
		auto const &xa = x.const_arrays();
		auto const &ba = b.const_arrays();
		auto const &o = out.arrays();
		ParallelFor(out, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
			FACCell const A = cell_arrays(m, xa, bx);
			o[bx](i, j, k) = ba[bx](i, j, k) - apply_cell(c, A, IntVect(i, j, k));
		});
	}

	// Red-black Gauss-Seidel: one face-halo exchange and one kernel per colour, or (fused) one
	// exchange first and then one kernel per colour that also writes each updated boundary cell
	// into the neighbouring boxes' face halos, followed by a one-thread sync kernel.  Returns
	// whether x's face halos are current on return.
	auto smooth(FACLevel const &lev, MultiFab &x, MultiFab const &b, int n, int cfmode) const -> bool
	{
		if (n <= 0) {
			return false;
		}
		FACCtx const c = ctx(lev, cfmode);
		FACArrays const m = arrays(lev);
		auto const &di = lev.dinv.const_arrays();
		auto const &ba = b.const_arrays();
		if (fuse) {
			Periodicity const period = lev.geom.periodicity();
			ipc->fill_boundary(x, period, true);
			FACIpc::PushView const pv = ipc->push_plan(x, period);
			for (int s = 0; s < n; ++s) {
				for (int color = 0; color < 2; ++color) {
					auto const &xa = x.arrays();
					auto const &xc = x.const_arrays();
					ParallelFor(x, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
						if (((i + j + k) & 1) != color) {
							return;
						}
						FACCell const A = cell_arrays(m, xc, bx);
						IntVect const iv(i, j, k);
						Real const v = xc[bx](iv) + (ba[bx](iv) - apply_cell(c, A, iv)) * di[bx](iv);
						xa[bx](iv) = v;
						Box const vb(di[bx]);
						if (iv[0] == vb.smallEnd(0) || iv[0] == vb.bigEnd(0) || iv[1] == vb.smallEnd(1) || iv[1] == vb.bigEnd(1) ||
						    iv[2] == vb.smallEnd(2) || iv[2] == vb.bigEnd(2)) {
							for (int t = pv.tstart[bx]; t < pv.tstart[bx + 1]; ++t) {
								FACIpc::PushTag const &g = pv.tags[t];
								if (g.region.contains(iv)) {
									IntVect const d = iv + g.shift - g.flo;
									g.dst[d[0] + d[1] * g.js + d[2] * g.ks] = v;
								}
							}
						}
					});
					ipc->push_sync(x, period);
				}
			}
			return true;
		}
		for (int s = 0; s < n; ++s) {
			for (int color = 0; color < 2; ++color) {
				fill_faces(x, lev.geom);
				auto const &xa = x.arrays();
				auto const &xc = x.const_arrays();
				ParallelFor(x, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
					if (((i + j + k) & 1) != color) {
						return;
					}
					FACCell const A = cell_arrays(m, xc, bx);
					IntVect const iv(i, j, k);
					xa[bx](iv) += (ba[bx](iv) - apply_cell(c, A, iv)) * di[bx](iv);
				});
			}
		}
		return false;
	}

	// --------------------------------------------------------------- level-0 V-cycle
	void mg_vcycle(int m, MultiFab &e, MultiFab const &r)
	{
		int const M = static_cast<int>(mg.size()) - 1;
		FACLevel &lev = mg[m];
		zero(e);
		if (m == M) {
			smooth(lev, e, r, bottom, 0);
			return;
		}
		bool const current = smooth(lev, e, r, nu1, 0);
		residual(lev, e, r, lev.res, current);
		FACLevel &cl = mg[m + 1];
		MultiFab &rdst = cl.agg ? cl.aggtmp : cl.rhs; // aligned boxes: no communication
		{
			auto const &rf = lev.res.const_arrays();
			auto const &rc = rdst.arrays();
			ParallelFor(rdst, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
				Real s = 0;
				for (int kk = 0; kk < 2; ++kk) {
					for (int jj = 0; jj < 2; ++jj) {
						for (int ii = 0; ii < 2; ++ii) {
							s += rf[bx](2 * i + ii, 2 * j + jj, 2 * k + kk);
						}
					}
				}
				rc[bx](i, j, k) = Real(0.125) * s;
			});
		}
		if (cl.agg) {
			copy(cl.rhs, cl.aggtmp, IntVect(0), IntVect(0), Periodicity::NonPeriodic());
		}
		mg_vcycle(m + 1, cl.corr, cl.rhs);
		if (cl.agg) {
			copy(cl.aggtmp, cl.corr, IntVect(0), IntVect(0), Periodicity::NonPeriodic());
		}
		{
			auto const &ec = (cl.agg ? cl.aggtmp : cl.corr).const_arrays();
			auto const &ef = e.arrays();
			ParallelFor(e, [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept { ef[bx](i, j, k) += ec[bx](i >> 1, j >> 1, k >> 1); });
		}
		smooth(lev, e, r, nu2, 0);
	}

	// --------------------------------------------------------------- FAC cycle
	// rint = the input on the uncovered cells (covered cells carry no row), then one cycle into eint.
	void cycle_on(Vector<MultiFab const *> const &input)
	{
		int const L = static_cast<int>(amr.size());
		for (int l = 0; l < L; ++l) {
			AMREX_ASSERT(input[l]->boxArray() == amr[l].ba && input[l]->DistributionMap() == amr[l].dm);
			auto const &r = rint[l].arrays();
			auto const &in = input[l]->const_arrays();
			auto const &um = amr[l].umask.const_arrays();
			ParallelFor(rint[l], [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept {
				r[b](i, j, k) = um[b](i, j, k) == 0 ? Real(0) : in[b](i, j, k);
			});
		}
		if (debug != 0 && ndebug_apply < 3) {
			for (int l = 0; l < L; ++l) {
				report("apply in rint", l, rint[l], 0);
			}
		}
		cycle();
		if (debug != 0 && ndebug_apply < 3) {
			++ndebug_apply;
			for (int l = 0; l < L; ++l) {
				report("apply out eint", l, eint[l], 0);
			}
		}
	}

	void cycle()
	{
		int const L = static_cast<int>(amr.size());
		Vector<MultiFab> &e = eint;
		Vector<MultiFab> &r = rint;
		for (int l = L - 1; l > 0; --l) {
			FACLevel &fl = amr[l];
			FACLevel &cl = amr[l - 1];
			zero(e[l]);
			bool const current = smooth(fl, e[l], r[l], nu1, 0);
			residual(fl, e[l], r[l], fl.res, current);
			// One kernel over the coarsened boxes and a ring of one coarse cell: covered coarse
			// cells get the average of the fine residual; ring cells across a coarse/fine face get
			// minus the divergence of the fine correction's flux through it (the coarse correction
			// is zero).  Then one ParallelAdd onto the coarse level, whose covered cells are zero.
			{
				FACCtx const c = ctx(fl, 0);
				FACArrays const m = arrays(fl);
				auto const &xa = e[l].const_arrays();
				auto const &rf = fl.res.const_arrays();
				auto const &cr = fl.crs.arrays();
				ParallelFor(fl.crs, IntVect(1), [=] AMREX_GPU_DEVICE(int bx, int I, int J, int K) noexcept {
					Box const vb = Box(cr[bx]).grow(-1);
					IntVect const C(I, J, K);
					if (vb.contains(C)) {
						Real s = 0;
						for (int kk = 0; kk < 2; ++kk) {
							for (int jj = 0; jj < 2; ++jj) {
								for (int ii = 0; ii < 2; ++ii) {
									s += rf[bx](2 * I + ii, 2 * J + jj, 2 * K + kk);
								}
							}
						}
						cr[bx](C) = Real(0.125) * s;
						return;
					}
					int nout = 0;
					int d = 0;
					int side = 0;
					for (int dd = 0; dd < 3; ++dd) {
						if (C[dd] < vb.smallEnd(dd)) {
							++nout;
							d = dd;
							side = -1;
						} else if (C[dd] > vb.bigEnd(dd)) {
							++nout;
							d = dd;
							side = +1;
						}
					}
					Real v = 0;
					if (nout == 1) {
						FACCell const A = cell_arrays(m, xa, bx);
						// the face direction as a template argument: no runtime-indexed IntVects (GPU scratch)
						v = d == 0 ? cf_ring_divergence<0>(c, A, vb, C, side)
							   : (d == 1 ? cf_ring_divergence<1>(c, A, vb, C, side) : cf_ring_divergence<2>(c, A, vb, C, side));
					}
					cr[bx](C) = v;
				});
			}
			add(r[l - 1], fl.crs, IntVect(1), IntVect(0), cl.geom.periodicity());
		}
		mg_vcycle(0, e[0], r[0]);
		for (int l = 1; l < L; ++l) {
			FACLevel &fl = amr[l];
			copy(fl.cpatch, e[l - 1], IntVect(0), IntVect(0), amr[l - 1].geom.periodicity());
			fill_cf(fl);
			{
				FACCtx const c = ctx(fl, 1);
				auto const &cp = fl.cpatch.const_arrays();
				auto const &ef = e[l].arrays();
				ParallelFor(e[l], [=] AMREX_GPU_DEVICE(int bx, int i, int j, int k) noexcept {
					IntVect const iv(i, j, k);
					ef[bx](iv) += interp_coarse(c, cp[bx], iv);
				});
			}
			smooth(fl, e[l], r[l], nu2, 1);
		}
	}
};

} // namespace

auto make_fac_preconditioner(CompositeABecOperator const &op, ABecCoefficients const &coefficients, MLABecAMGOptions const &options, int verbose)
    -> std::unique_ptr<CompositePreconditioner>
{
	return std::make_unique<FACPreconditioner>(op, coefficients, options, verbose);
}

} // namespace quokka::fld
