#include "CompositeABecOperator.H"
#include "HostStaging.H"

#include <AMReX.H>
#include <AMReX_AlgVecUtil.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_SpMV.H>

#include <utility>

namespace quokka::fld
{

using namespace amrex; // NOLINT(google-build-using-namespace): the FLD solver uses unqualified AMReX names throughout

namespace
{

// SpMatrix::updateValues (AMReX fork commit a930c6e9cf, not in upstream
// AMReX yet) replaces the values of a split matrix in place, keeping its
// split and SpMV communication plan.
template <class Matrix> concept HasUpdateValues = requires(Matrix & m, Real const *values) { m.updateValues(values); };

auto make_device_copy(CompositeGridTopology::DeviceCSR const &csr) -> CompositeGridTopology::DeviceCSR
{
	CompositeGridTopology::DeviceCSR device;
	duplicateCSR(Gpu::deviceToDevice, device, csr);
	Gpu::streamSynchronize();
	return device;
}

// New values, with the same sparsity pattern, for a split matrix.  Without
// updateValues, the matrix is split again from a copy of the CSR and
// move-assigned into the same object, so the solvers that hold it see the
// new values; the split is the same, so the values are too.
template <class Matrix> void replace_values(Matrix &matrix, CompositeGridTopology::DeviceCSR const &csr, AlgPartition const &partition)
{
	if constexpr (HasUpdateValues<Matrix>) {
		amrex::ignore_unused(partition);
		matrix.updateValues(csr.mat.data());
	} else {
		matrix = Matrix(partition, make_device_copy(csr));
		matrix.setColumnPartition(partition);
	}
}

} // namespace

CompositeABecOperator::CompositeABecOperator(Vector<Geometry> geom, Vector<BoxArray> grids, Vector<DistributionMapping> dmap)
    : m_topology(std::move(geom), std::move(grids), std::move(dmap))
{
	m_diagnostics.local_rows = m_topology.localRows();
	m_diagnostics.global_rows = m_topology.globalRows();
}

void CompositeABecOperator::validateCoefficients(ABecCoefficients const &coefficients) const
{
	auto const &acoef = coefficients.acoef;
	auto const &bcoef = coefficients.bcoef;
	auto const &lobc = coefficients.lobc;
	auto const &hibc = coefficients.hibc;
	auto const &level_bc = coefficients.level_bc;
	auto const &robin = coefficients.robin;
	int const nlevels = m_topology.numLevels();
	auto const &geom = m_topology.geometry();
	auto const &grids = m_topology.grids();
	auto const &dmap = m_topology.dmap();
	AMREX_ALWAYS_ASSERT(static_cast<int>(acoef.size()) == nlevels);
	AMREX_ALWAYS_ASSERT(static_cast<int>(bcoef.size()) == nlevels);
	for (int level = 0; level < nlevels; ++level) {
		AMREX_ALWAYS_ASSERT(acoef[level] != nullptr);
		AMREX_ALWAYS_ASSERT(acoef[level]->boxArray() == grids[level]);
		AMREX_ALWAYS_ASSERT(acoef[level]->DistributionMap() == dmap[level]);
		AMREX_ALWAYS_ASSERT(acoef[level]->nComp() == 1);
		for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
			AMREX_ALWAYS_ASSERT(bcoef[level][direction] != nullptr);
			AMREX_ALWAYS_ASSERT(bcoef[level][direction]->nComp() == 1);
			AMREX_ALWAYS_ASSERT(bcoef[level][direction]->DistributionMap() == dmap[level]);
			AMREX_ALWAYS_ASSERT(bcoef[level][direction]->ixType().nodeCentered(direction));
			BoxArray expected = grids[level];
			expected.convert(IntVect::TheDimensionVector(direction));
			AMREX_ALWAYS_ASSERT(bcoef[level][direction]->boxArray() == expected);
		}
	}
	bool needs_dirichlet = false;
	bool needs_robin = false;
	for (int direction = 0; direction < AMREX_SPACEDIM; ++direction) {
		if (geom[0].isPeriodic(direction)) {
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lobc[direction] == LinOpBCType::Periodic && hibc[direction] == LinOpBCType::Periodic,
							 "Periodic geometry requires periodic MLABecLapAMG BCs");
			continue;
		}
		for (LinOpBCType const type : {lobc[direction], hibc[direction]}) {
			bool const supported = type == LinOpBCType::Dirichlet || type == LinOpBCType::Neumann || is_robin(type);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(supported, "MLABecLapAMG supports Dirichlet, homogeneous Neumann, "
								    "Robin/Marshak, and periodic boundaries only");
			needs_dirichlet = needs_dirichlet || type == LinOpBCType::Dirichlet;
			needs_robin = needs_robin || is_robin(type);
		}
	}
	if (needs_dirichlet) {
		AMREX_ALWAYS_ASSERT(static_cast<int>(level_bc.size()) == nlevels);
		for (int level = 0; level < nlevels; ++level) {
			AMREX_ALWAYS_ASSERT(level_bc[level] != nullptr && level_bc[level]->boxArray() == grids[level] &&
					    level_bc[level]->DistributionMap() == dmap[level] && level_bc[level]->nComp() == 1 &&
					    level_bc[level]->nGrow() >= 1);
		}
	}
	if (needs_robin) {
		AMREX_ALWAYS_ASSERT(static_cast<int>(robin.a.size()) == nlevels && static_cast<int>(robin.b.size()) == nlevels &&
				    static_cast<int>(robin.f.size()) == nlevels);
		for (int level = 0; level < nlevels; ++level) {
			AMREX_ALWAYS_ASSERT(robin.a[level] != nullptr && robin.b[level] != nullptr && robin.f[level] != nullptr);
			AMREX_ALWAYS_ASSERT(robin.a[level]->boxArray() == grids[level] && robin.b[level]->boxArray() == grids[level] &&
					    robin.f[level]->boxArray() == grids[level]);
			AMREX_ALWAYS_ASSERT(robin.a[level]->DistributionMap() == dmap[level] && robin.b[level]->DistributionMap() == dmap[level] &&
					    robin.f[level]->DistributionMap() == dmap[level]);
			AMREX_ALWAYS_ASSERT(robin.a[level]->nComp() == 1 && robin.b[level]->nComp() == 1 && robin.f[level]->nComp() == 1);
			AMREX_ALWAYS_ASSERT_WITH_MESSAGE(robin.a[level]->nGrow() >= 1 && robin.b[level]->nGrow() >= 1 && robin.f[level]->nGrow() >= 1,
							 "Robin data need one ghost layer: each face reads its "
							 "exterior ghost cell");
		}
	}
}

void CompositeABecOperator::validateFields(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &input) const
{
	int const nlevels = m_topology.numLevels();
	auto const &grids = m_topology.grids();
	AMREX_ALWAYS_ASSERT(static_cast<int>(output.size()) == nlevels && static_cast<int>(input.size()) == nlevels);
	for (int level = 0; level < nlevels; ++level) {
		AMREX_ALWAYS_ASSERT(output[level] != nullptr && input[level] != nullptr);
		AMREX_ALWAYS_ASSERT(output[level]->boxArray() == grids[level] && input[level]->boxArray() == grids[level]);
		AMREX_ALWAYS_ASSERT(output[level]->nComp() == 1 && input[level]->nComp() == 1);
	}
}

void CompositeABecOperator::assemble(ABecCoefficients const &coefficients, Vector<MultiFab const *> const &stencil, bool require_m_matrix)
{
	validateCoefficients(coefficients);
	AMREX_ALWAYS_ASSERT(coefficients.ascalar >= Real(0) && coefficients.bscalar >= Real(0));
	auto numerical = m_topology.assemble(coefficients, stencil, require_m_matrix);
	m_boundary_rhs = std::move(numerical.boundary_rhs);
	// SpMatrix splits a copy of the unsplit matrix.  The pattern is the topology's, so after the first assembly only the
	// values of the split matrix change: its split and its SpMV
	// communication plan are kept.
	m_csr = std::move(numerical.matrix);
	if (m_matrix) {
		replace_values(*m_matrix, m_csr, m_topology.partition());
	} else {
		m_matrix = std::make_unique<SpMatrix<Real>>(m_topology.partition(), make_device_copy(m_csr));
		m_matrix->setColumnPartition(m_topology.partition());
	}

	m_diagnostics.coarse_fine_connections = numerical.local_coarse_fine_connections;
	ParallelDescriptor::ReduceLongSum(m_diagnostics.coarse_fine_connections);
	m_diagnostics.minimum_diagonal = numerical.local_minimum_diagonal;
	m_diagnostics.maximum_off_diagonal = numerical.local_maximum_off_diagonal;
	ParallelDescriptor::ReduceRealMin(m_diagnostics.minimum_diagonal);
	ParallelDescriptor::ReduceRealMax(m_diagnostics.maximum_off_diagonal);
	++m_diagnostics.generation;
}

auto CompositeABecOperator::assembled() const noexcept -> bool { return m_matrix != nullptr; }

template <class MF> auto CompositeABecOperator::fieldTable(Vector<MF *> const &fields) const -> Array4<Real> const *
{
	// Read-only tables are stored writable too; toAlgebra only reads them.
	auto const local_boxes = static_cast<std::size_t>(m_topology.localBoxes());
	std::vector<Array4<Real>> host(local_boxes);
	for (int level = 0; level < m_topology.numLevels(); ++level) {
		for (MFIter mfi(*fields[level]); mfi.isValid(); ++mfi) {
			host[m_topology.boxOffset(level) + mfi.LocalIndex()] =
			    const_cast<MultiFab &>(*fields[level]).array(mfi); // NOLINT(cppcoreguidelines-pro-type-const-cast)
		}
	}
	auto const same = [](Array4<Real> const &x, Array4<Real> const &y) {
		return x.p == y.p && x.begin == y.begin && x.end == y.end; // the strides follow from the bounds
	};
	++m_field_table_uses;
	for (auto &t : m_field_tables) {
		if (t->host.size() == local_boxes && std::equal(host.begin(), host.end(), t->host.begin(), same)) {
			t->last_use = m_field_table_uses;
			return t->device.data();
		}
	}
	constexpr std::size_t max_tables = 128; // more than the Krylov vectors of a restart cycle
	if (m_field_tables.size() >= max_tables) {
		// The least recently used table's host-to-device copy may still be pending.
		Gpu::streamSynchronize();
		auto oldest =
		    std::min_element(m_field_tables.begin(), m_field_tables.end(), [](auto const &x, auto const &y) { return x->last_use < y->last_use; });
		m_field_tables.erase(oldest);
	}
	auto t = std::make_unique<FieldTable>();
	t->host.resize(local_boxes);
	std::copy(host.begin(), host.end(), t->host.begin());
	t->device.resize(local_boxes);
	t->last_use = m_field_table_uses;
	if (local_boxes > 0) {
		Gpu::copyAsync(Gpu::hostToDevice, t->host.begin(), t->host.end(), t->device.begin());
	}
	m_field_tables.push_back(std::move(t));
	return m_field_tables.back()->device.data();
}

void CompositeABecOperator::toAlgebra(AlgVector<Real> &rows, Vector<MultiFab const *> const &fields, RowScale scale, bool add_boundary_rhs) const
{
	AMREX_ALWAYS_ASSERT(scale != RowScale::InverseVolume);
	AMREX_ALWAYS_ASSERT(!add_boundary_rhs || scale == RowScale::Volume);
	auto const *values = fieldTable(fields);
	auto const *cells = m_topology.deviceCells();
	auto const *boundary_rhs = m_boundary_rhs.data();
	auto *out = rows.data();
	bool const volume = scale == RowScale::Volume;
	ParallelFor(m_topology.localRows(), [=] AMREX_GPU_DEVICE(Long row) noexcept {
		auto const &cell = cells[row];
		Real const value = values[cell.box](cell.index);
		out[row] = (volume ? cell.volume * value : value) + (add_boundary_rhs ? boundary_rhs[row] : static_cast<Real>(0));
	});
}

void CompositeABecOperator::toFields(Vector<MultiFab *> const &fields, AlgVector<Real> const &rows, RowScale scale, bool fill_covered) const
{
	AMREX_ALWAYS_ASSERT(scale != RowScale::Volume);
	int const nlevels = m_topology.numLevels();
	auto const &geom = m_topology.geometry();
	// Covered cells keep their values until the average down.
	auto const *values = fieldTable(fields);
	auto const *cells = m_topology.deviceCells();
	auto const *in = rows.data();
	bool const inverse_volume = scale == RowScale::InverseVolume;
	ParallelFor(m_topology.localRows(), [=] AMREX_GPU_DEVICE(Long row) noexcept {
		auto const &cell = cells[row];
		values[cell.box](cell.index) = inverse_volume ? in[row] / cell.volume : in[row];
	});
	if (!fill_covered) {
		return;
	}
	for (int level = nlevels - 2; level >= 0; --level) {
		amrex::average_down(*fields[level + 1], *fields[level], geom[level + 1], geom[level], 0, 1, m_topology.refRatio()[level]);
	}
	for (int level = 0; level < nlevels; ++level) {
		fields[level]->FillBoundary(geom[level].periodicity());
	}
}

void CompositeABecOperator::apply(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &input, bool fill_covered) const
{
	BL_PROFILE("FLD::MLABecLapAMG::apply"); // NOLINT(misc-const-correctness)
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(assembled(), "CompositeABecOperator::assemble must be called before apply");
	validateFields(output, input);
	auto const &partition = m_topology.partition();
	AlgVector<Real> algebra_input(partition);
	AlgVector<Real> algebra_output(partition);
	toAlgebra(algebra_input, input, RowScale::None);
	SpMV(algebra_output, *m_matrix, algebra_input);
	toFields(output, algebra_output, RowScale::InverseVolume, fill_covered);
}

void CompositeABecOperator::residualWithoutAssembly(Vector<MultiFab *> const &output, Vector<MultiFab const *> const &input,
						    Vector<MultiFab const *> const &rhs, ABecCoefficients const &coefficients)
{
	BL_PROFILE("FLD::MLABecLapAMG::residualWithoutAssembly"); // NOLINT(misc-const-correctness)
	validateFields(output, input);
	validateCoefficients(coefficients);
	int const nlevels = m_topology.numLevels();
	AMREX_ALWAYS_ASSERT(static_cast<int>(rhs.size()) == nlevels);
	for (int level = 0; level < nlevels; ++level) {
		AMREX_ALWAYS_ASSERT(rhs[level] != nullptr && rhs[level]->boxArray() == m_topology.grids()[level] &&
				    rhs[level]->DistributionMap() == m_topology.dmap()[level] && input[level]->DistributionMap() == m_topology.dmap()[level] &&
				    output[level]->DistributionMap() == m_topology.dmap()[level] && rhs[level]->nComp() == 1 && rhs[level]->nGrow() == 0);
	}
	for (int level = 0; level < nlevels; ++level) {
		output[level]->setVal(static_cast<Real>(0), 0, 1, 0);
	}
	m_topology.residualWithoutAssembly(output, input, rhs, coefficients);
	for (int level = nlevels - 2; level >= 0; --level) {
		amrex::average_down(*output[level + 1], *output[level], m_topology.geometry()[level + 1], m_topology.geometry()[level], 0, 1,
				    m_topology.refRatio()[level]);
	}
}

auto CompositeABecOperator::assemblyDiagnostics() const noexcept -> ABecAssemblyDiagnostics const & { return m_diagnostics; }

auto CompositeABecOperator::topology() const noexcept -> CompositeGridTopology const & { return m_topology; }

auto CompositeABecOperator::matrix() -> SpMatrix<Real> &
{
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(assembled(), "CompositeABecOperator::assemble has not been called");
	return *m_matrix;
}

auto CompositeABecOperator::matrix() const -> SpMatrix<Real> const &
{
	AMREX_ALWAYS_ASSERT_WITH_MESSAGE(assembled(), "CompositeABecOperator::assemble has not been called");
	return *m_matrix;
}

} // namespace quokka::fld
