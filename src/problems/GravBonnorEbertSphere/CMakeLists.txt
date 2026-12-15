if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME GravBonnorEbertSphere)
  add_test(
    NAME GravBonnorEbertSphereDust
    COMMAND GravBonnorEbertSphere ../inputs/GravBonnorEbertSphereDust.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${QuokkaCode_SOURCE_DIR}/tests)
endif()
