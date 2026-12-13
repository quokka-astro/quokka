set(JOB_NAME ISMCoolingOneZone)
quokka_add_problem(JOB_NAME ${JOB_NAME} ADD_TEST OFF)

add_test(NAME ISMCoolingJacobian COMMAND ${JOB_NAME} ../inputs/ISMCoolingJacobian.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingStartup COMMAND ${JOB_NAME} ../inputs/ISMCoolingStartup.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)

# 1 Gyr of 25 cells at fixed n_H against the Python thermal equilibrium (extern/cooling/ism_equilibrium_reference.csv); 1D only
if(AMReX_SPACEDIM EQUAL 1)
  add_test(NAME ISMCoolingEquilibrium COMMAND ${JOB_NAME} ../inputs/ISMCoolingEquilibrium.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # one step of the hot-cell cooling against the Python integration (extern/cooling/ism_hot_cell_reference.csv), with dust-only attenuation
  add_test(NAME ISMCoolingHotCell COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCell.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # a cell cools through T_th = 2e4 K in the hot-cell step and recombines in the burn on the next step
  add_test(NAME ISMCoolingCrossThreshold COMMAND ${JOB_NAME} ../inputs/ISMCoolingCrossThreshold.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # a dense hot cell with G0 = 0 and t_cool << dt: the hot-cell step must stop cooling at the floor instead of aborting
  add_test(NAME ISMCoolingHotCellNoG0 COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCellNoG0.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endif()

# the startup of the photochemistry cooling path aborts, naming the parameter, without G0_external, without the table path and with a table of
# another metallicity; PASS_REGULAR_EXPRESSION makes each pass only for its own abort message
add_test(NAME ISMCoolingNoG0 COMMAND ${JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingNoTable COMMAND ${JOB_NAME} ../inputs/ISMCoolingNoTable.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingZMismatch COMMAND ${JOB_NAME} ../inputs/ISMCoolingZMismatch.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingNoG0 PROPERTIES PASS_REGULAR_EXPRESSION "G0_external is not set")
set_tests_properties(ISMCoolingNoTable PROPERTIES PASS_REGULAR_EXPRESSION "ism_cooling.grackle_nT_table is not set")
set_tests_properties(ISMCoolingZMismatch PROPERTIES PASS_REGULAR_EXPRESSION "network.ism_metallicity = 0.5 but the table")
