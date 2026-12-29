if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME TurbulentDustPhy ADD_TEST OFF)

  # Keep the production grid out of CTest and isolate TurbGen.dat for each run.
  foreach(alpha IN ITEMS 0.001 0.1)
    set(run_dir "${CMAKE_CURRENT_BINARY_DIR}/alpha_${alpha}")
    file(MAKE_DIRECTORY "${run_dir}")
    add_test(NAME TurbulentDustPhy_alpha_${alpha}
      COMMAND TurbulentDustPhy ${CMAKE_SOURCE_DIR}/inputs/TurbulentDustPhy.toml ${QuokkaTestParams}
        problem.alpha_hl=${alpha} "amr.n_cell=32 32 32" max_timesteps=2
        plottime_interval=-1 checkpointtime_interval=-1 statistics_interval=-1
      WORKING_DIRECTORY "${run_dir}")
  endforeach()
endif()
