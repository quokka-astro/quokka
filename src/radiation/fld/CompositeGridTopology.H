#ifndef COMPOSITE_GRID_TOPOLOGY_H_
#define COMPOSITE_GRID_TOPOLOGY_H_

#include "ABecCoefficients.H"
#include "CompositeExchange.H"

#include <AMReX_AlgPartition.H>
#include <AMReX_Array.H>
#include <AMReX_CSR.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_LO_BCTYPES.H>
#include <AMReX_MultiFab.H>
#include <AMReX_SpMatrix.H>
#include <AMReX_Vector.H>
#include <AMReX_iMultiFab.H>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace quokka::fld
{

/**
 * Discretization of fluxes across coarse/fine interfaces.
 *
 * `TwoPoint` couples each fine cell to its coarse neighbor with a symmetric
 * two-point flux.  `Hypre` follows `amrex::HypreMLABecLap`: each fine-face
 * flux uses a fine ghost value interpolated quadratically in the normal
 * direction from the transversely interpolated coarse value and two fine
 * cells, and the coarse cell receives the sum of those fine-face fluxes.
 */
enum class CoarseFineStencil { TwoPoint, Hypre };

/**
 * Immutable geometric and algebraic structure of a cell-centered AMR
 * composite grid.
 *
 * Construction resolves every same-level and coarse/fine neighbor once and
 * assigns each directed face connection a canonical CSR slot.  Numerical
 * assembly therefore only evaluates coefficients and accumulates values into
 * an already sorted, duplicate-free sparsity pattern.  The coarse/fine
 * stencil is selected by `mlabeclap_amg.cf_stencil = hypre|two_point`
 * (default `hypre`).
 */
class CompositeGridTopology
{
      public:
	using DeviceCSR = amrex::SpMatrix<amrex::Real>::csr_type;

	// A local row in device memory: its cell, its box's index in the
	// flattened per-box field tables (boxOffset(level) + local index), and
	// its diagonal matrix slot.
	struct DeviceCell {
		amrex::IntVect index;
		int box;
		amrex::Real volume;
		amrex::Long diagonal_slot;
	};

	struct NumericalAssembly {
		DeviceCSR matrix;
		amrex::Gpu::DeviceVector<amrex::Real> boundary_rhs;
		amrex::Long local_coarse_fine_connections = 0;
		amrex::Real local_minimum_diagonal = amrex::Real(0);
		amrex::Real local_maximum_off_diagonal = amrex::Real(0);
	};

	CompositeGridTopology(amrex::Vector<amrex::Geometry> geom, amrex::Vector<amrex::BoxArray> grids, amrex::Vector<amrex::DistributionMapping> dmap);

	[[nodiscard]] int numLevels() const noexcept;
	[[nodiscard]] amrex::Vector<amrex::Geometry> const &geometry() const noexcept;
	[[nodiscard]] amrex::Vector<amrex::BoxArray> const &grids() const noexcept;
	[[nodiscard]] amrex::Vector<amrex::DistributionMapping> const &dmap() const noexcept;
	[[nodiscard]] amrex::Vector<amrex::IntVect> const &refRatio() const noexcept;
	[[nodiscard]] amrex::AlgPartition const &partition() const noexcept;
	[[nodiscard]] amrex::Long globalRows() const noexcept;
	[[nodiscard]] amrex::Long localRows() const noexcept;
	[[nodiscard]] CoarseFineStencil coarseFineStencil() const noexcept;

	/** The local rows in device memory, in row order. */
	[[nodiscard]] DeviceCell const *deviceCells() const;
	/** The first flattened box index of `level`'s local boxes. */
	[[nodiscard]] int boxOffset(int level) const;
	/** The number of local boxes over all levels. */
	[[nodiscard]] int localBoxes() const;

	/** The matrix of the operator (in device memory) and the
	 *  right-hand-side contribution of its inhomogeneous boundary data, from
	 *  two device kernels: a seven-point kernel per box over the regular
	 *  faces, and one kernel over the irregular rows (coarse/fine and
	 *  physical boundary faces).  The face terms are those of
	 *  residualWithoutAssembly.
	 *
	 *  `stencil`, if not empty, adds a nonsymmetric seven-point operator
	 *  (e.g. upwind advection): one cell field per level with
	 *  2*AMREX_SPACEDIM + 1 components, the pointwise coefficients of the
	 *  neighbors across faces 2*direction + side (side 0 = low) and then of
	 *  the cell itself.  Across a coarse/fine face the neighbor of a fine
	 *  cell is the coarse cell, and the fine cells covering a coarse face
	 *  share the coarse cell's coefficient equally.  Neighbor coefficients
	 *  must not be positive; physical boundary faces ignore theirs.
	 *  With `require_m_matrix` (the default) it aborts unless the matrix has a
	 *  positive diagonal, nonnegative reaction and face coefficients, and
	 *  nonpositive off-diagonals, as the AMG preconditioners need; a matrix
	 *  used only for products (an exact Jacobian) may have either sign. */
	[[nodiscard]] NumericalAssembly assemble(ABecCoefficients const &coefficients, amrex::Vector<amrex::MultiFab const *> const &stencil = {},
						 bool require_m_matrix = true) const;

	/** The pointwise `A state - rhs` (the row's integrated value over its
	 *  volume), including inhomogeneous boundary data, evaluated from the
	 *  fields without a matrix, into the composite cells of `output`;
	 *  covered cells are left unchanged.  It evaluates the same face terms
	 *  with the same coefficients as `assemble`, in the same two kernels: a
	 *  seven-point kernel per box over the regular faces, then one over the
	 *  irregular rows. */
	void residualWithoutAssembly(amrex::Vector<amrex::MultiFab *> const &output, amrex::Vector<amrex::MultiFab const *> const &state,
				     amrex::Vector<amrex::MultiFab const *> const &rhs, ABecCoefficients const &coefficients);

      private:
	struct Connection {
		amrex::Long local_row = -1;
		amrex::Long matrix_slot = -1;
		amrex::Long column = -1;
		int level = -1;
		int direction = -1;
		amrex::IntVect face = amrex::IntVect::TheZeroVector();
		amrex::IntVect target = amrex::IntVect::TheZeroVector();
		amrex::Real geometric_weight = amrex::Real(0);
		bool fine_coefficient_on_coarse_layout = false;
		bool coarse_fine = false;
	};

	// Where a residual evaluation reads a stencil entry's state value.
	enum class StateSource { SameLevel, FineOnCoarse, CoarseOnFine };

	// A neighbor across one face of a row's cell, for the stencil of
	// `assemble`: component 2*direction + side of the row's stencil,
	// times `fraction`, goes to `matrix_slot`.
	struct StencilNeighbor {
		amrex::Long local_row = -1;
		amrex::Long column = -1;
		amrex::Long matrix_slot = -1;
		int component = -1;
		amrex::Real fraction = amrex::Real(0);
	};

	struct StencilEntry {
		amrex::Long column = -1;
		amrex::Long matrix_slot = -1;
		amrex::Real weight = amrex::Real(0);
		StateSource source = StateSource::SameLevel;
		amrex::IntVect index = amrex::IntVect::TheZeroVector();
	};

	// One fine-face flux of the Hypre coarse/fine stencil.  Its contribution
	// to the row is the face coefficient times the geometric weight times
	// the weighted sum of the entries' state values.
	struct CoarseFineFlux {
		amrex::Long local_row = -1;
		int level = -1;
		int direction = -1;
		amrex::IntVect face = amrex::IntVect::TheZeroVector();
		amrex::Real geometric_weight = amrex::Real(0);
		bool fine_coefficient_on_coarse_layout = false;
		int first_entry = 0;
		int num_entries = 0;
	};

	struct PhysicalFace {
		amrex::Long local_row = -1;
		int level = -1;
		int direction = -1;
		int side = 0;
		amrex::IntVect cell = amrex::IntVect::TheZeroVector();
		amrex::IntVect face = amrex::IntVect::TheZeroVector();
		amrex::IntVect exterior = amrex::IntVect::TheZeroVector();
		amrex::Real area = amrex::Real(0);
		amrex::Real distance = amrex::Real(0);
	};

      public:
	// The face terms of the local rows in device memory, grouped by row
	// (offset arrays of length localRows() + 1), for the residual and
	// assembly kernels.  Public only because CUDA device lambdas cannot
	// capture private types.
	struct DeviceConnection {
		amrex::IntVect face;
		amrex::IntVect target;
		amrex::Real weight;
		amrex::Long matrix_slot;
		int direction;
		int target_source; // a StateSource
		int fine_coefficient;
	};
	struct DeviceCoarseFineFlux {
		amrex::IntVect face;
		amrex::Real weight;
		int direction;
		int fine_coefficient;
		int first_entry;
		int num_entries;
	};
	struct DeviceEntry {
		amrex::IntVect index;
		amrex::Real weight;
		amrex::Long matrix_slot;
		int source; // a StateSource
	};
	struct DeviceStencilNeighbor {
		amrex::Long matrix_slot;
		amrex::Real fraction;
		int component;
	};
	struct DevicePhysicalFace {
		amrex::IntVect face;
		amrex::IntVect exterior;
		amrex::Real area;
		amrex::Real distance;
		int direction;
		int side;
	};
	// The fields one box's rows read, by flattened box index.
	struct BoxFields {
		amrex::Array4<amrex::Real const> state; // with one ghost
		amrex::Array4<amrex::Real const> rhs;
		amrex::Array4<amrex::Real const> acoef;
		amrex::Array4<amrex::Real const> fine_on_coarse; // finer level's state
		amrex::Array4<amrex::Real const> coarse_on_fine; // coarser level's
		amrex::Array4<amrex::Real const> level_bc;
		amrex::Array4<amrex::Real const> robin_a;
		amrex::Array4<amrex::Real const> robin_b;
		amrex::Array4<amrex::Real const> robin_f;
		amrex::GpuArray<amrex::Array4<amrex::Real const>, AMREX_SPACEDIM> bcoef;
		amrex::GpuArray<amrex::Array4<amrex::Real const>, AMREX_SPACEDIM> fine_bcoef; // finer level's face coefficients
		amrex::Array4<amrex::Real> output;
		amrex::Array4<amrex::Real const> stencil; // assembly only
	};

	// Construction steps, called by the constructor. Public only because the enclosing function of a CUDA extended
	// device lambda cannot be private.
	void buildRowsAndConnections();
	void buildPattern();

      private:
	struct ResidualWorkspace {
		amrex::Vector<std::unique_ptr<amrex::MultiFab>> state;
		amrex::Vector<std::unique_ptr<amrex::MultiFab>> fine_state_on_coarse;
		amrex::Vector<std::unique_ptr<amrex::MultiFab>> coarse_state_on_fine;
		amrex::Vector<amrex::Array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM>> fine_b_on_coarse;
		amrex::Vector<int> box_offset; // first flattened box of each level
		amrex::Gpu::DeviceVector<DeviceCell> cells;
		amrex::Gpu::DeviceVector<amrex::Long> irregular_cf_offset;
		amrex::Gpu::DeviceVector<DeviceCoarseFineFlux> cf_fluxes;
		amrex::Gpu::DeviceVector<DeviceEntry> cf_entries;
		amrex::Gpu::DeviceVector<amrex::Long> irregular_physical_offset;
		amrex::Gpu::DeviceVector<DevicePhysicalFace> physical_faces;
		amrex::Gpu::DeviceVector<amrex::Long> row_offset; // the pattern
		amrex::Gpu::DeviceVector<amrex::Long> col_index;
		// 1 for matrix slots that a coarse/fine stencil entry adds to; the
		// Hypre interpolation weights can make those off-diagonals positive.
		amrex::Gpu::DeviceVector<char> cf_slot;
		amrex::Gpu::DeviceVector<BoxFields> fields;
		amrex::Long coarse_fine_connections = 0;
		bool complete = false; // the fields after construction's
		// The regular faces: those to a same-level neighbor with a row, which
		// a 7-point stencil kernel per box evaluates (coalesced, with the
		// fields as kernel arguments).  Per cell, bit 2*direction + side
		// (side 1 high) of `regular_mask` marks them, -1 a cell without a
		// row, and bit kIrregularRow a row with other terms; `regular_slot` holds their matrix slots (component
		// 2*direction + side) and the diagonal's (component 6).
		amrex::Vector<std::unique_ptr<amrex::iMultiFab>> regular_mask;
		amrex::Vector<std::unique_ptr<amrex::FabArray<amrex::BaseFab<amrex::Long>>>> regular_slot;
		// The rows with any other term (coarse/fine connections or fluxes,
		// physical faces, other stencil neighbors), with their irregular
		// connections and stencil neighbors grouped by irregular row.
		amrex::Gpu::DeviceVector<amrex::Long> irregular_rows;
		amrex::Gpu::DeviceVector<amrex::Long> irregular_connection_offset;
		amrex::Gpu::DeviceVector<DeviceConnection> irregular_connections;
		amrex::Gpu::DeviceVector<amrex::Long> irregular_stencil_offset;
		amrex::Gpu::DeviceVector<DeviceStencilNeighbor> irregular_stencil_neighbors;
	};

	// The workspace, built on first use (the topology is immutable).
	ResidualWorkspace &workspace() const;
	// Fill the fine face coefficients on the refined coarse layout, unless
	// they are the ones (fields and generation) of the last call.
	void exchangeFineCoefficients(ABecCoefficients const &coefficients) const;
	// The table of every local box's fields; the stencil may be empty.
	void fillFieldTable(ABecCoefficients const &coefficients, amrex::Vector<amrex::MultiFab const *> const &state,
			    amrex::Vector<amrex::MultiFab const *> const &rhs, amrex::Vector<amrex::MultiFab *> const &output,
			    amrex::Vector<amrex::MultiFab const *> const &stencil) const;

	[[nodiscard]] int fineStateGhost() const noexcept;
	void validateHierarchy();

	amrex::Vector<amrex::Geometry> m_geom;
	amrex::Vector<amrex::BoxArray> m_grids;
	amrex::Vector<amrex::DistributionMapping> m_dmap;
	amrex::Vector<amrex::IntVect> m_ref_ratio;
	amrex::Vector<amrex::BoxArray> m_refined_coarse;
	amrex::AlgPartition m_partition;
	amrex::Vector<Connection> m_connections;
	CoarseFineStencil m_cf_stencil = CoarseFineStencil::Hypre;
	amrex::Vector<CoarseFineFlux> m_cf_fluxes;
	amrex::Vector<StencilEntry> m_cf_entries;
	amrex::Vector<PhysicalFace> m_physical_faces;
	amrex::Vector<StencilNeighbor> m_stencil_neighbors;
	// Construction data (device): the rows, per cell the row of the
	// same-level neighbor across each regular face (component
	// 2*direction + side, -1 for other faces), and the row lengths.
	amrex::Vector<std::unique_ptr<amrex::FabArray<amrex::BaseFab<amrex::Long>>>> m_row_ids;
	amrex::Vector<std::unique_ptr<amrex::FabArray<amrex::BaseFab<amrex::Long>>>> m_regular_column;
	amrex::Gpu::DeviceVector<amrex::Long> m_row_length;
	// The irregular rows (local, sorted), the offsets of their records in
	// the record lists, and (during construction) their columns.
	amrex::Vector<amrex::Long> m_irregular_rows;
	amrex::Vector<amrex::Long> m_irregular_connection_offset;
	amrex::Vector<amrex::Long> m_irregular_cf_offset;
	amrex::Vector<amrex::Long> m_irregular_physical_offset;
	amrex::Vector<amrex::Long> m_irregular_stencil_offset;
	amrex::Vector<amrex::Long> m_irregular_column_offset;
	amrex::Vector<amrex::Long> m_irregular_columns;
	// The mask bit of an irregular row.
	static constexpr int kIrregularRow = 1 << (2 * AMREX_SPACEDIM);
	mutable std::unique_ptr<ResidualWorkspace> m_residual_workspace;
	// The face coefficients last exchanged by exchangeFineCoefficients.
	mutable amrex::Vector<amrex::Array<amrex::MultiFab const *, AMREX_SPACEDIM>> m_fine_b_source;
	mutable long m_fine_b_generation = -1;
	// The residual's exchanges (halos, coarse/fine state, fine face coefficients) as one.
	mutable std::unique_ptr<CompositeExchange> m_exchange;
	// The fine face coefficient copies onto the coarse layout, unless the last ones are current.
	void fineCoefficientOps(ABecCoefficients const &coefficients, std::vector<CompositeExchange::Op> &ops) const;
};

} // namespace quokka::fld

#endif
