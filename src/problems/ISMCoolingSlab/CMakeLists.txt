# 1D slab test: the beam runs along x through a uniform slab.
if(AMReX_SPACEDIM EQUAL 1)
set(JOB_NAME ISMCoolingSlab)
quokka_add_problem(JOB_NAME ${JOB_NAME} ADD_TEST OFF)

add_test(NAME ISMCoolingSlabCold COMMAND ${JOB_NAME} ../inputs/ISMCoolingSlabCold.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
add_test(NAME ISMCoolingSlabHot COMMAND ${JOB_NAME} ../inputs/ISMCoolingSlabHot.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endif()
