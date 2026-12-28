if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME MHDBoris)
  set_tests_properties(MHDBoris PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisFastWave
    COMMAND MHDBoris ../inputs/MHDBorisFastWave.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisFastWave PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisPulse
    COMMAND MHDBoris ../inputs/MHDBorisPulse.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisPulse PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisContact
    COMMAND MHDBoris ../inputs/MHDBorisContact.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisContact PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisRempel
    COMMAND MHDBoris ../inputs/MHDBorisRempel.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisRempel PROPERTIES LABELS "MHD")

  add_test(
    NAME MHDBorisAtmosphere
    COMMAND MHDBoris ../inputs/MHDBorisAtmosphere.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  set_tests_properties(MHDBorisAtmosphere PROPERTIES LABELS "MHD")
endif()
