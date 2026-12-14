quokka_add_problem(JOB_NAME DustVacuum ADD_TEST OFF)
foreach(scenario RANGE 0 2)
  add_test(NAME DustVacuum${scenario}
    COMMAND DustVacuum ${CMAKE_SOURCE_DIR}/inputs/DustVacuum.toml problem.scenario=${scenario})
endforeach()
add_test(NAME DustVacuumFloor
  COMMAND DustVacuum ${CMAKE_SOURCE_DIR}/inputs/DustVacuum.toml problem.scenario=3 dust.density_floor=1e-8)
foreach(order IN ITEMS 1 2)
  add_test(NAME DustVacuumCloudOrder${order}
    COMMAND DustVacuum ${CMAKE_SOURCE_DIR}/inputs/DustVacuum.toml problem.scenario=2 hydro.reconstruction_order=${order})
endforeach()
add_test(NAME DustVacuumIteration
  COMMAND DustVacuum ${CMAKE_SOURCE_DIR}/inputs/DustVacuum.toml problem.scenario=1 dust.enable_coefficient_iteration=1)
