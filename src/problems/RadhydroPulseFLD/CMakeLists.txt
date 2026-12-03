if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME RadhydroPulseFLD)
  # the same problem with a refined level following the pulse
  add_test(
    NAME RadhydroPulseFLD_AMR
    COMMAND RadhydroPulseFLD ../inputs/RadhydroPulseFLD_AMR.toml ${QuokkaTestParams}
    WORKING_DIRECTORY ${QuokkaCode_SOURCE_DIR}/tests)
endif()
