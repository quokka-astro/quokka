if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME MHDBorisJeans)
  set_tests_properties(MHDBorisJeans PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisJeansGrowing
    COMMAND MHDBorisJeans ../inputs/MHDBorisJeansGrowing.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisJeansGrowing PROPERTIES LABELS "MHD")
endif()
