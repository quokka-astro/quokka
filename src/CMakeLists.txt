if(QUOKKA_PYTHON) 
  message(STATUS "Building Quokka with Python support (to disable, add '-DQUOKKA_PYTHON=OFF' to the CMake command-line options)")
  find_package(Python COMPONENTS Interpreter Development NumPy)
else()
  message(STATUS "Building Quokka *without* Python support")
endif()

if(Python_FOUND)
    add_compile_definitions(HAVE_PYTHON)
    include_directories(${Python_INCLUDE_DIRS} ${Python_NumPy_INCLUDE_DIRS})
    link_libraries(${Python_LIBRARIES})
endif()

# HDF5 (use library list instead of imported target to avoid NOTFOUND device-link deps)
find_package(HDF5 REQUIRED COMPONENTS C)
if(HDF5_LIBRARIES MATCHES "NOTFOUND")
  message(FATAL_ERROR "HDF5 libraries were not fully found: ${HDF5_LIBRARIES}")
endif()

# std::filesystem (required for GCC < 9)
if (NOT ((CMAKE_SYSTEM_NAME MATCHES "Darwin") AND ((CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang") OR (CMAKE_CXX_COMPILER_ID STREQUAL "Clang"))))
    link_libraries(stdc++fs)
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Coverage")
    # only works with gcc!
    include(CodeCoverage)
    # `pip3 install fastcov --user`
    setup_target_for_coverage_fastcov(
        NAME coverage
        EXECUTABLE ${CMAKE_CTEST_COMMAND} -j2
        BASE_DIRECTORY "../"
        EXCLUDE "${PROJECT_SOURCE_DIR}/extern" "${PROJECT_SOURCE_DIR}/src/test_" "include/openmpi/ompi/mpi/cxx/" "/usr/"
        POST_CMD perl -i -pe s!${PROJECT_SOURCE_DIR}/!!g coverage.json && fastcov_to_sonarqube coverage.json
    )
    add_compile_options("-O1")
    append_coverage_compiler_flags()
endif()

if(ENABLE_ASAN)
  # enable AddressSanitizer for debugging
  message(STATUS "Compiling with AddressSanitizer and UndefinedBehaviorSanitizer *enabled*")
  add_compile_options(-fsanitize=address -fsanitize=undefined -fno-sanitize-recover=all -fsanitize=float-divide-by-zero -fsanitize=float-cast-overflow -fno-sanitize=null -fno-sanitize=alignment)
  add_link_options(-fsanitize=address -fsanitize=undefined)
endif(ENABLE_ASAN)

if(ENABLE_HWASAN)
  # enable HWAddressSanitizer for debugging
  message(STATUS "Compiling with HWAddressSanitizer *enabled*")
  add_compile_options(-fsanitize=hwaddress)
  add_link_options(-fsanitize=hwaddress)
endif(ENABLE_HWASAN)

if(DISABLE_FMAD)
  message(STATUS "Fused multiply-add (FMAD) is disabled for device code.")
  set(AMReX_CUDA_FASTMATH OFF CACHE BOOL "" FORCE)

  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  endif()

  if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-ffp-contract=off>)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-ffp-contract=off>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()

  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVHPC")
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-Mnofma>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Mnofma>)
    add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-gpu=nofma>)
  endif()

  if(AMReX_GPU_BACKEND MATCHES "HIP")
    # HIP device code compiles through the CXX/C language (hipcc/amdclang++), not a separate CUDA-like
    # language, so disabling FMA contraction here (as for the CUDA-Clang branch above) covers device code too.
    add_compile_options($<$<COMPILE_LANGUAGE:C>:-ffp-contract=off>)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  endif()
else()
  # fused MAD causes directional asymmetry -- enabled by default by nvcc and clang
  message(STATUS "Fused multiply-add (FMAD) is *enabled* for device code. Exact direction symmetry will NOT be preserved.")
endif(DISABLE_FMAD)

if(ENABLE_TESTS_FPE)
  set(QuokkaTestParams "amrex.fpe_trap_invalid=1 amrex.fpe_trap_overflow=1 amrex.fpe_trap_zero=1")
else()
  set(QuokkaTestParams "")
  message(STATUS "WARNING: Floating-point exceptions are *DISABLED* when running the test suite.")
endif(ENABLE_TESTS_FPE)

# emit error if warnings are produced
if(WARNINGS_AS_ERRORS)
  add_compile_options(-Werror -Wall -Wextra -Wno-unused-parameter -Wno-unknown-pragmas -Wno-strict-aliasing)
endif(WARNINGS_AS_ERRORS)

# emit register usage per thread from CUDA assembler
# if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
#   add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--ptxas-options=-v>)
# endif()
# if(CMAKE_CUDA_COMPILER_ID STREQUAL "Clang")
#   add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcuda-ptxas>)
#   add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-v>)
#   add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Wno-unused-command-line-argument>)
# endif()

include_directories(${amrex_INCLUDE_DIRS_RET})
include_directories(${HDF5_INCLUDE_DIRS})
include_directories(${Boost_INCLUDE_DIRS_RET})
include_directories(${CMAKE_SOURCE_DIR}/src)

# The generated self-force tables are stored compressed (see scripts/selfforce_tables.py). Unpack
# them here, and copy a header only if it changed, so that a reconfigure does not rebuild everything.
set(SELF_FORCE_TABLES ${CMAKE_CURRENT_SOURCE_DIR}/gravity/self_force_tables.tar.gz)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${SELF_FORCE_TABLES})
file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/self_force_tables)
execute_process(
  COMMAND ${CMAKE_COMMAND} -E tar xzf ${SELF_FORCE_TABLES}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/self_force_tables
  RESULT_VARIABLE SELF_FORCE_TABLES_RESULT)
if(NOT SELF_FORCE_TABLES_RESULT EQUAL 0)
  message(FATAL_ERROR "Could not unpack ${SELF_FORCE_TABLES}")
endif()
foreach(header self_force_kernel_data.hpp self_force_edge_corner_data.hpp)
  configure_file(${CMAKE_BINARY_DIR}/self_force_tables/${header} ${CMAKE_BINARY_DIR}/generated/gravity/${header} COPYONLY)
endforeach()
include_directories(${CMAKE_BINARY_DIR}/generated)

# gcem: header-only constexpr math library (https://github.com/kthohr/gcem, Apache-2.0), vendored in extern/gcem
# from upstream tag v1.13.1, commit a20b0fc0206ff7d99a96fe4afdfe8205b01c8220
include_directories(SYSTEM ${CMAKE_SOURCE_DIR}/extern/gcem/include) # SYSTEM: no compiler or clang-tidy diagnostics from vendored headers

# libamrex must appear only once on a link line: with -fgpu-rdc, ROCm's offload
# linker extracts AMReX's device code once per occurrence (duplicate symbols).
# So libraries that link AMReX come first, and AMReX itself is listed only when
# AMReX-Hydro doesn't bring it: amrex_hydro_api links the OBJECT library
# amrex_hydro, whose AMReX dependency CMake adds as a separate entry, so an
# explicit AMReX::amrex as well puts it on the line twice.
link_libraries(turbulence::turbulence)
if(TARGET amrex_hydro_api)
  link_libraries(amrex_hydro_api)
else()
  link_libraries(AMReX::amrex)
endif()
link_libraries(${HDF5_LIBRARIES})
link_libraries(yaml-cpp::yaml-cpp)

include(CTest)

set (QuokkaSourcesNoEOS "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagBase.cpp" 
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DerivedFieldBase.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DerivedParticleDeposition.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagFilter.cpp" 
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagFramePlane.cpp" 
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagPDF.cpp" 
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagPlotfile.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagParticleTxt.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/cooling/ResampledCooling.cpp"
                        "${CMAKE_CURRENT_SOURCE_DIR}/util/fextract.cpp")

if(AMReX_SPACEDIM EQUAL 3)
  list(APPEND QuokkaSourcesNoEOS "${CMAKE_CURRENT_SOURCE_DIR}/io/projection.cpp")
  list(APPEND QuokkaSourcesNoEOS "${CMAKE_CURRENT_SOURCE_DIR}/io/DiagProjectionPlot.cpp")
endif()

set (QuokkaObjSources "${QuokkaSourcesNoEOS}")

add_subdirectory(problems)
