set(JOB_NAME ISMCoolingOneZone)
quokka_add_problem(JOB_NAME ${JOB_NAME} ADD_TEST OFF)

# The same source for the molecular network (thermophotochemistry_ism_molecular). Building ISMCoolingOneZone builds it too, so that the tests
# below that run it are built wherever ISMCoolingOneZone is (the quick CI builds the targets named after the changed problem folders).
set(MOLECULAR_JOB_NAME ISMCoolingOneZoneMolecular)
add_executable(${MOLECULAR_JOB_NAME} testISMCoolingOneZone.cpp ${QuokkaObjSources})
target_compile_definitions(${MOLECULAR_JOB_NAME} PRIVATE ISM_COOLING_MOLECULAR)
if(AMReX_GPU_BACKEND MATCHES "CUDA")
  setup_target_for_cuda_compilation(${MOLECULAR_JOB_NAME})
endif()
add_dependencies(${JOB_NAME} ${MOLECULAR_JOB_NAME})

# heating_cooling_rate of each network against extern/cooling/ism_network_rates_reference.csv (ism_network_reference.py)
add_test(NAME ISMCoolingNetworkRates COMMAND ${JOB_NAME} ../inputs/ISMCoolingNetworkRates.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingNetworkRatesMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingNetworkRates.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingJacobianMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingJacobian.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)

add_test(NAME ISMCoolingJacobian COMMAND ${JOB_NAME} ../inputs/ISMCoolingJacobian.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingStartup COMMAND ${JOB_NAME} ../inputs/ISMCoolingStartup.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)

# 1 Gyr of 25 cells at fixed n_H against the Python thermal equilibrium (extern/cooling/ism_equilibrium_reference.csv); 1D only
if(AMReX_SPACEDIM EQUAL 1)
  add_test(NAME ISMCoolingEquilibrium COMMAND ${JOB_NAME} ../inputs/ISMCoolingEquilibrium.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # the same for the molecular network, n_H = 1e-2 ... 1e5 (ism_molecular_equilibrium_reference.csv)
  add_test(NAME ISMCoolingEquilibriumMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingEquilibriumMolecular.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # the CMB floor: without heating and with T_CMB = 20 K, no cell may cool below T_CMB (ism_cmb_equilibrium_reference_*.csv)
  add_test(NAME ISMCoolingCMBAtomic COMMAND ${JOB_NAME} ../inputs/ISMCoolingCMBAtomic.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  add_test(NAME ISMCoolingCMB COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingCMB.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # one step of the hot-cell cooling against the Python integration (extern/cooling/ism_hot_cell_reference.csv), with dust-only attenuation
  add_test(NAME ISMCoolingHotCell COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCell.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # the hot-cell step takes its heating from the network, so it is also run with the molecular network
  add_test(NAME ISMCoolingHotCellMolecular COMMAND ISMCoolingOneZoneMolecular ../inputs/ISMCoolingHotCell.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # a cell cools through T_th = 2e4 K in the hot-cell step and recombines in the burn on the next step
  add_test(NAME ISMCoolingCrossThreshold COMMAND ${JOB_NAME} ../inputs/ISMCoolingCrossThreshold.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # a dense hot cell with G0 = 0 and t_cool << dt: the hot-cell step must stop cooling at the floor instead of aborting
  add_test(NAME ISMCoolingHotCellNoG0 COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCellNoG0.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # the same cell with T_CMB = 20 K, above the table's 10 K: its EOS temperature must not end below T_CMB (the fully ionized cell has more
  # particles than the table's gas, so the table clamp alone leaves it near 11 K)
  add_test(NAME ISMCoolingHotCellCMB COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCellNoG0.toml ${QuokkaTestParams} network.cmb_temperature=20 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
  # the same cell at n_H = 1e4 cm^-3 with G0 = 1, whose heating is below the table cooling at the floor: the step must settle at the floor
  # instead of aborting (with only the table term clamped, the rate jumps there and the step runs out of substeps)
  add_test(NAME ISMCoolingHotCellG0 COMMAND ${JOB_NAME} ../inputs/ISMCoolingHotCellNoG0.toml ${QuokkaTestParams} "G0_external=\"1.0\"" ism_test.n_H=1e4
	   WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endif()

# the startup of the photochemistry cooling path aborts, naming the parameter, without G0_external, without the table path and with a table of
# another metallicity; PASS_REGULAR_EXPRESSION makes each pass only for its own abort message
add_test(NAME ISMCoolingNoG0 COMMAND ${JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingNoTable COMMAND ${JOB_NAME} ../inputs/ISMCoolingNoTable.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingNoG0 PROPERTIES PASS_REGULAR_EXPRESSION "G0_external is not set")
set_tests_properties(ISMCoolingNoTable PROPERTIES PASS_REGULAR_EXPRESSION "ism_cooling.hot_gas_table is not set")
# the molecular network needs Z' > 0 (its CO estimate divides by it)
add_test(NAME ISMCoolingNoMetalsMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} "G0_external=\"1.0\"" network.ism_metallicity=0
	 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingNoMetalsMolecular PROPERTIES PASS_REGULAR_EXPRESSION "network.ism_metallicity = 0 must be > 0")
# a positive CMB temperature below 1 K, and a zero taper temperature or shielding length, are rejected at startup
add_test(NAME ISMCoolingLowCMB COMMAND ${JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} "G0_external=\"1.0\"" network.cmb_temperature=0.5
	 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingLowCMB PROPERTIES PASS_REGULAR_EXPRESSION "network.cmb_temperature = 0.5 must be 0")
add_test(NAME ISMCoolingNoTaperMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} "G0_external=\"1.0\""
	 network.molecular_temperature=0 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingNoTaperMolecular PROPERTIES PASS_REGULAR_EXPRESSION "network.molecular_temperature = 0 must be > 0")
add_test(NAME ISMCoolingNoShieldingMolecular COMMAND ${MOLECULAR_JOB_NAME} ../inputs/ISMCoolingNoG0.toml ${QuokkaTestParams} "G0_external=\"1.0\""
	 network.shielding_length_max=0 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
set_tests_properties(ISMCoolingNoShieldingMolecular PROPERTIES PASS_REGULAR_EXPRESSION "network.shielding_length_max = 0 must be > 0")
