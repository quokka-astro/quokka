if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME MHDBoris)
  set_tests_properties(MHDBoris PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisFastWave
    COMMAND MHDBoris ../inputs/MHDBorisFastWave.toml
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisFastWave PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisPulse
    COMMAND MHDBoris ../inputs/MHDBorisPulse.toml
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisPulse PROPERTIES LABELS "MHD")
endif()
