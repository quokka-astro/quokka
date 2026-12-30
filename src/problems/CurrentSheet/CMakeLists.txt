if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME CurrentSheet)

  # low-density bands between the sheets (problem.rho_band), with the adaptive Boris correction
  add_test(
    NAME CurrentSheetBand
    COMMAND CurrentSheet ../inputs/CurrentSheetBand.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(CurrentSheetBand PROPERTIES LABELS "MHD")
endif()
