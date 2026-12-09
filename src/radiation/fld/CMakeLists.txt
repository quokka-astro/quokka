# Implicit grey flux-limited diffusion solver (see README.md); it is 3-D only.
add_library(
  fld_solver STATIC
  CompositeABecOperator.cpp
  CompositeExchange.cpp
  CompositeGridTopology.cpp
  CompositePreconditioner.cpp
  DiffusionHierarchy.cpp
  FACIpc.cpp
  FACPreconditioner.cpp
  FLDFieldOps.cpp
  HostStaging.cpp
  MLABecLapAMG.cpp)
target_include_directories(fld_solver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fld_solver PUBLIC AMReX::amrex)
target_compile_features(fld_solver PUBLIC cxx_std_20)

if(AMReX_GPU_BACKEND MATCHES "CUDA")
  setup_target_for_cuda_compilation(fld_solver)
endif()
