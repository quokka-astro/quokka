# SSP response tables (particles/ssp_response_table.hpp) without the simulation: tables against independent oracles,
# the device view evaluated in a kernel, and the rejection of invalid tables. Every run goes through check_run.cmake
# (real exit code, required/forbidden messages), on one and on two ranks, with FP traps where supported. No grid or
# geometry is used, so the tests are registered in every dimension.
set(JOB_NAME SSPResponse)
add_executable(${JOB_NAME} test${JOB_NAME}.cpp ${QuokkaObjSources})
if(AMReX_GPU_BACKEND MATCHES "CUDA")
  setup_target_for_cuda_compilation(${JOB_NAME})
endif()
set(_traps amrex.signal_handling=1 amrex.handle_sigfpe=1 amrex.fpe_trap_invalid=1 amrex.fpe_trap_zero=1 amrex.fpe_trap_overflow=1)
set(_dir ${CMAKE_CURRENT_BINARY_DIR}/ssp_response_run)
file(MAKE_DIRECTORY ${_dir})
set(_check ${CMAKE_CURRENT_SOURCE_DIR}/check_run.cmake)
set(_have_mpi2 FALSE)
if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
  set(_have_mpi2 TRUE)
endif()
# Crashes never count as an expected abort: signal names, AMReX's own handler output ("Segfault", "Erroneous
# arithmetic operation"), launcher spellings and sanitizer reports. An expected abort must also show the
# amrex::Abort line of the intended rejection.
set(_crash_forbid "SIGILL" "SIGFPE" "SIGSEGV" "Segfault" "Erroneous arithmetic operation" "Segmentation fault"
                  "Floating point exception" "Illegal instruction" "Bus error" "AddressSanitizer")
string(REPLACE ";" "%%" _crash_forbid "${_crash_forbid}")
# ssp_test(<name> [MPI2] [ABORT] [ARGS ...] [REQUIRE ...] [FORBID ...]); messages must not contain "%%", ";" or an
# unbalanced "]". A passing run must report no failure and no abort; an expected abort must not reach the sentinels.
function(ssp_test name)
  cmake_parse_arguments(T "MPI2;ABORT" "" "ARGS;REQUIRE;FORBID" ${ARGN})
  if(T_MPI2 AND NOT _have_mpi2)
    return()
  endif()
  set(_c $<TARGET_FILE:${JOB_NAME}> ${T_ARGS} amrex.call_addr2line=0)
  if(T_MPI2)
    set(_c ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} ${_c})
  endif()
  if(T_ABORT)
    set(_expect abort)
    list(APPEND T_REQUIRE "amrex::Abort::")
    list(APPEND T_FORBID "AFTER REJECTED CONSTRUCTOR" "USED REJECTED VIEW" "AFTER REJECTION ELSEWHERE" "failure(s)")
  else()
    set(_expect pass)
    list(APPEND T_REQUIRE "[SSPResponse test] 0 failure(s)")
    list(APPEND T_FORBID "FAIL:" "SIGABRT" "Abort::")
  endif()
  string(REPLACE ";" "%%" _c "${_c}")
  string(REPLACE ";" "%%" _req "${T_REQUIRE}")
  string(REPLACE ";" "%%" _forb "${T_FORBID}")
  add_test(NAME ${JOB_NAME}_${name} COMMAND ${CMAKE_COMMAND} "-DCMD=${_c}" -DEXPECT=${_expect} "-DREQUIRE=${_req}"
           "-DFORBID=${_crash_forbid}%%${_forb}" -DRUN_TIMEOUT=120 -P ${_check} WORKING_DIRECTORY ${_dir})
  set_tests_properties(${JOB_NAME}_${name} PROPERTIES TIMEOUT 180)
  if(T_MPI2)
    set_tests_properties(${JOB_NAME}_${name} PROPERTIES PROCESSORS 2)
  endif()
endfunction()
set(_syn_req
    "pass: response is exact at the age/metallicity nodes" "pass: interior values match the independent oracle"
    "pass: model hash identifies the exact table values" "pass: bisection selects the same segment as the reference forward scan"
    "pass: irregular table: increments over 1 s" "pass: validation rejects two isotope curves of 1e308"
    "pass: device view, evaluated in an AMReX kernel and copied back")
set(_rej_mono "Invalid SSP response table: F_mass decreases between age nodes 1 and 2 at Z node 0")
set(_rej_nan "Invalid SSP response table: F_mass(Z node 1, age node 1) = nan is outside")
# FP exception trapping is optional on AArch64. Only omit the extra trap cases if the native Linux
# host explicitly rejects the request. A failed probe must not hide a missing AMReX trap setting.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND NOT CMAKE_CROSSCOMPILING)
  include(CheckCXXSourceRuns)
  check_cxx_source_runs([=[
    #include <fenv.h>
    int main() {
      const int traps = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
      return (feenableexcept(traps) == -1 && fegetexcept() == 0) ? 0 : 1;
    }
  ]=] SSP_HOST_REJECTS_FP_TRAPS)
endif()
foreach(_t "" _fp_traps)
  if(_t AND SSP_HOST_REJECTS_FP_TRAPS STREQUAL "1")
    message(STATUS "SSPResponse: host rejected FP traps, registering the ordinary tests only")
    continue()
  endif()
  set(_a "")
  set(_state "FP traps: invalid 0 zero 0 overflow 0")
  if(_t)
    set(_a ${_traps})
    set(_state "FP traps: invalid 1 zero 1 overflow 1")
  endif()
  ssp_test(synthetic${_t} ARGS problem.mode=synthetic ${_a} REQUIRE "${_state}" ${_syn_req})
  ssp_test(synthetic_2rank${_t} MPI2 ARGS problem.mode=synthetic ${_a} REQUIRE "${_state}" ${_syn_req})
  ssp_test(reject_nonmonotone${_t} ABORT ARGS problem.mode=reject problem.reject=nonmonotone ${_a} REQUIRE "${_state}" "${_rej_mono}")
  ssp_test(reject_nonfinite_2rank${_t} MPI2 ABORT ARGS problem.mode=reject problem.reject=nonfinite ${_a} REQUIRE "${_state}" "${_rej_nan}")
  ssp_test(reject_rank1_2rank${_t} MPI2 ABORT ARGS problem.mode=reject problem.reject=nonmonotone problem.reject_rank=1 ${_a}
           REQUIRE "${_state}" "${_rej_mono}" "valid table accepted on rank 0")
endforeach()
