#ifndef COMPOSITE_ABEC_OPERATOR_H_
#define COMPOSITE_ABEC_OPERATOR_H_

#include "ABecCoefficients.H"
#include "CompositeGridTopology.H"

#include <AMReX_AlgVector.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_SpMatrix.H>
#include <AMReX_Vector.H>

#include <memory>

namespace quokka::fld
{

struct ABecAssemblyDiagnostics {
	amrex::Long global_rows = 0;
	amrex::Long local_rows = 0;
	amrex::Long coarse_fine_connections = 0;
	amrex::Real minimum_diagonal = amrex::Real(0);
	amrex::Real maximum_off_diagonal = amrex::Real(0);
	/** Number of `assemble` calls so far. */
	int generation = 0;
};

/**
 * The cell-centered, single-component composite operator
 * `ascalar * acoef * phi - bscalar * div(bcoef * grad(phi))` on an AMR
 * hierarchy: the Composite Grid Topology plus Numerical Assembly.
 *
 * It evaluates the operator in two ways, with the same face terms and
 * coefficients: from an assembled matrix (`assemble`, then `apply`), or
 * directly from the fields (`residualWithoutAssembly`).  Both use the
 * connections and coarse/fine fluxes that CompositeGridTopology resolves
 * once, in a per-box seven-point kernel over the regular faces and one
 * kernel over the irregular rows (those with coarse/fine or physical
 * boundary faces).  Linear solvers and preconditioners work on the
 * assembled matrix through `matrix`, `toAlgebra`, and `toFields`.
 *
 * Solution fields may have ghosts; right-hand sides must have none.
 * `assemble` copies all data it needs, so coefficient and boundary fields
 * need only remain valid for that call.
 */
class CompositeABecOperator
{
      public:
	using DeviceCSR = CompositeGridTopology::DeviceCSR;

	/** How `toAlgebra` and `toFields` convert between pointwise field
	 *  values and the rows of the volume-integrated matrix. */
	enum class RowScale { None, Volume, InverseVolume };

	CompositeABecOperator(amrex::Vector<amrex::Geometry> geom, amrex::Vector<amrex::BoxArray> grids, amrex::Vector<amrex::DistributionMapping> dmap);

	CompositeABecOperator(CompositeABecOperator const &) = delete;
	CompositeABecOperator &operator=(CompositeABecOperator const &) = delete;

	/**
	 * Assemble the matrix and the right-hand-side contribution of the
	 * inhomogeneous boundary data, replacing any earlier assembly, on the
	 * device.
	 *
	 * `stencil`, if not empty, adds a nonsymmetric seven-point operator
	 * such as upwind advection to the matrix, one field per level; see
	 * CompositeGridTopology::assemble.
	 */
	void assemble(ABecCoefficients const &coefficients, amrex::Vector<amrex::MultiFab const *> const &stencil = {}, bool require_m_matrix = true);

	[[nodiscard]] bool assembled() const noexcept;

	/**
	 * Apply the assembled linear operator.
	 *
	 * The result is pointwise (the integrated matrix action is divided by
	 * cell volume) and uses the homogeneous part of physical boundary
	 * conditions.  Inhomogeneous boundary values belong to the right-hand
	 * side and are not included here.  Without `fill_covered`, only the
	 * uncovered valid cells of `output` are written (see `toFields`).
	 */
	void apply(amrex::Vector<amrex::MultiFab *> const &output, amrex::Vector<amrex::MultiFab const *> const &input, bool fill_covered = true) const;

	/** Evaluate `A * input - (rhs + inhomogeneous boundary source)`
	 *  directly from the fields, without assembling a matrix. */
	void residualWithoutAssembly(amrex::Vector<amrex::MultiFab *> const &output, amrex::Vector<amrex::MultiFab const *> const &input,
				     amrex::Vector<amrex::MultiFab const *> const &rhs, ABecCoefficients const &coefficients);

	[[nodiscard]] ABecAssemblyDiagnostics const &assemblyDiagnostics() const noexcept;

	[[nodiscard]] CompositeGridTopology const &topology() const noexcept;

	/** The assembled matrix; its rows are volume integrated. */
	[[nodiscard]] amrex::SpMatrix<amrex::Real> &matrix();
	[[nodiscard]] amrex::SpMatrix<amrex::Real> const &matrix() const;

	/** Gather composite cells of `fields` into the row vector, scaled by
	 *  the cell volume for `RowScale::Volume`; `add_boundary_rhs` then adds
	 *  the assembled inhomogeneous boundary source. */
	void toAlgebra(amrex::AlgVector<amrex::Real> &rows, amrex::Vector<amrex::MultiFab const *> const &fields, RowScale scale,
		       bool add_boundary_rhs = false) const;

	/** Scatter the row vector to the composite cells of `fields`, divided
	 *  by the cell volume for `RowScale::InverseVolume`; then, with
	 *  `fill_covered`, average down to covered cells and fill periodic and
	 *  interior ghost cells. */
	void toFields(amrex::Vector<amrex::MultiFab *> const &fields, amrex::AlgVector<amrex::Real> const &rows, RowScale scale,
		      bool fill_covered = true) const;

	/** Abort unless both are one single-component field per level on the
	 *  operator's grids. */
	void validateFields(amrex::Vector<amrex::MultiFab *> const &output, amrex::Vector<amrex::MultiFab const *> const &input) const;

      private:
	void validateCoefficients(ABecCoefficients const &coefficients) const;

	CompositeGridTopology m_topology;
	std::unique_ptr<amrex::SpMatrix<amrex::Real>> m_matrix;
	amrex::Gpu::DeviceVector<amrex::Real> m_boundary_rhs;
	DeviceCSR m_csr;

	// Each local box's array of `fields`, indexed like the topology's
	// device cells, on the device.  The tables are cached (the Krylov
	// vectors come back again and again), so that a call needs no
	// host-to-device copy, nor a host sync, unless its fields are new.
	template <class MF> [[nodiscard]] amrex::Array4<amrex::Real> const *fieldTable(amrex::Vector<MF *> const &fields) const;
	struct FieldTable {
		amrex::Gpu::PinnedVector<amrex::Array4<amrex::Real>> host;
		amrex::Gpu::DeviceVector<amrex::Array4<amrex::Real>> device;
		long last_use = 0;
	};
	mutable std::vector<std::unique_ptr<FieldTable>> m_field_tables;
	mutable long m_field_table_uses = 0;
	ABecAssemblyDiagnostics m_diagnostics;
};

} // namespace quokka::fld

#endif
