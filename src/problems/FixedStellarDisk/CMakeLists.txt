if(AMReX_SPACEDIM EQUAL 3)
    quokka_add_problem(JOB_NAME FixedStellarDisk ADD_TEST OFF)
    set(disk_input ${QuokkaCode_SOURCE_DIR}/inputs/FixedStellarDisk.toml)
    add_test(NAME FixedStellarDisk_fresh COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams} test.expected_sources=703)
    add_test(NAME FixedStellarDisk_restart COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams}
        test.expected_sources=703 restartfile=disk_chk0000001 checkpoint_interval=-1)
    set_tests_properties(FixedStellarDisk_fresh PROPERTIES FIXTURES_SETUP fixed_disk_checkpoint)
    set_tests_properties(FixedStellarDisk_restart PROPERTIES FIXTURES_REQUIRED fixed_disk_checkpoint)
    add_test(NAME FixedStellarDisk_changed_fraction COMMAND ${CMAKE_COMMAND}
        -Dexe=$<TARGET_FILE:FixedStellarDisk> -Dinput=${disk_input} -P ${CMAKE_CURRENT_SOURCE_DIR}/check_restart.cmake)
    set_tests_properties(FixedStellarDisk_changed_fraction PROPERTIES FIXTURES_REQUIRED fixed_disk_checkpoint TIMEOUT 120)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/disabled)
    add_test(NAME FixedStellarDisk_disabled COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams}
        test.expected_sources=0 old_stars.enabled=0 checkpoint_interval=-1 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/disabled)

    set(cohort_dir ${CMAKE_CURRENT_BINARY_DIR}/cohorts)
    set(cohort_input ${QuokkaCode_SOURCE_DIR}/inputs/FixedStellarDiskCohorts.toml)
    file(MAKE_DIRECTORY ${cohort_dir})
    add_test(NAME FixedStellarDisk_cohorts COMMAND FixedStellarDisk ${cohort_input} ${QuokkaTestParams} WORKING_DIRECTORY ${cohort_dir})
    set_tests_properties(FixedStellarDisk_cohorts PROPERTIES FIXTURES_SETUP fixed_cohorts_checkpoint)

    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME FixedStellarDisk_cohorts_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:FixedStellarDisk> ${MPIEXEC_POSTFLAGS} ${cohort_input} ${QuokkaTestParams}
                restartfile=disk_chk0000001 checkpoint_interval=-1 WORKING_DIRECTORY ${cohort_dir})
        set_tests_properties(FixedStellarDisk_cohorts_restart_mpi PROPERTIES FIXTURES_REQUIRED fixed_cohorts_checkpoint PROCESSORS 2)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mpi)
        add_test(NAME FixedStellarDisk_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:FixedStellarDisk> ${MPIEXEC_POSTFLAGS} ${disk_input} ${QuokkaTestParams}
                test.expected_sources=703 restartfile=../disk_chk0000000 checkpoint_interval=-1
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mpi)
        set_tests_properties(FixedStellarDisk_restart_mpi PROPERTIES FIXTURES_REQUIRED fixed_disk_checkpoint PROCESSORS 2)
    endif()
endif()
