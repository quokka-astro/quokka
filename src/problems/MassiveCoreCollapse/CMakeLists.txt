if(AMReX_SPACEDIM EQUAL 3)
  # production problem: the input file is too expensive to run as a test
  quokka_add_problem(JOB_NAME MassiveCoreCollapse ADD_TEST OFF)
endif()
