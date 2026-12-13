if(AMReX_SPACEDIM EQUAL 3)
    quokka_add_problem(JOB_NAME FixedStellarDisk ADD_TEST OFF)
    set(disk_input ${QuokkaCode_SOURCE_DIR}/inputs/FixedStellarDisk.toml)
    add_test(NAME FixedStellarDisk_fresh COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams} test.expected_sources=703)
    add_test(NAME FixedStellarDisk_restart COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams}
        test.expected_sources=703 restartfile=disk_chk0000001 checkpoint_interval=-1)
    set_tests_properties(FixedStellarDisk_fresh PROPERTIES FIXTURES_SETUP fixed_disk_checkpoint)
    set_tests_properties(FixedStellarDisk_restart PROPERTIES FIXTURES_REQUIRED fixed_disk_checkpoint)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/disabled)
    add_test(NAME FixedStellarDisk_disabled COMMAND FixedStellarDisk ${disk_input} ${QuokkaTestParams}
        test.expected_sources=0 old_stars.enabled=0 checkpoint_interval=-1 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/disabled)

    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mpi)
        add_test(NAME FixedStellarDisk_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:FixedStellarDisk> ${MPIEXEC_POSTFLAGS} ${disk_input} ${QuokkaTestParams}
                test.expected_sources=703 restartfile=../disk_chk0000000 checkpoint_interval=-1
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mpi)
        set_tests_properties(FixedStellarDisk_restart_mpi PROPERTIES FIXTURES_REQUIRED fixed_disk_checkpoint PROCESSORS 2)
    endif()
endif()
