# Uses the JAFF network photoionization_H_caseB (here generated with jaff-chemistry/jaff#229).
if(AMReX_SPACEDIM EQUAL 3)
  set(JOB_NAME DTypeFront_JAFF)
  quokka_add_problem(JOB_NAME ${JOB_NAME})
  add_test(NAME ${JOB_NAME}RadPres COMMAND ${JOB_NAME} ../inputs/DTypeFrontRadPres.toml ${QuokkaTestParams} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests)
endif()
