if(AMReX_SPACEDIM EQUAL 3)
    quokka_add_problem(JOB_NAME SSPAGBDeposition ADD_TEST OFF)
    set(group_input ${QuokkaCode_SOURCE_DIR}/inputs/SSPAGBDeposition.toml)
    set(single_input ${QuokkaCode_SOURCE_DIR}/inputs/SSPAGBReturn.toml)
    add_test(NAME SSPAGBDeposition COMMAND SSPAGBDeposition ${single_input} ${QuokkaTestParams})
    add_test(NAME SSPAGBDeposition_groups COMMAND SSPAGBDeposition ${group_input} ${QuokkaTestParams})
    set_tests_properties(SSPAGBDeposition PROPERTIES FIXTURES_SETUP agb_deposit_checkpoint)
    add_test(NAME SSPAGBDeposition_restart COMMAND SSPAGBDeposition ${single_input} test.restart=1 ${QuokkaTestParams})
    set_tests_properties(SSPAGBDeposition_restart PROPERTIES FIXTURES_REQUIRED agb_deposit_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.restart=1 ${QuokkaTestParams})
        set_tests_properties(SSPAGBDeposition_restart_mpi PROPERTIES FIXTURES_REQUIRED agb_deposit_checkpoint PROCESSORS 2)
    endif()

    # Keep the nonperiodic checkpoint separate from the periodic fixture.
    set(edge_dir ${CMAKE_CURRENT_BINARY_DIR}/open_z)
    file(MAKE_DIRECTORY ${edge_dir})
    add_test(NAME SSPAGBDeposition_open_z COMMAND SSPAGBDeposition ${single_input} test.open_z=1 ${QuokkaTestParams} WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_open_z PROPERTIES FIXTURES_SETUP agb_open_z_checkpoint)
    add_test(NAME SSPAGBDeposition_open_z_restart COMMAND SSPAGBDeposition ${single_input} test.open_z=1 test.restart=1 ${QuokkaTestParams}
        WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_open_z_restart PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_open_z_restart_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.open_z=1 test.restart=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${edge_dir})
        set_tests_properties(SSPAGBDeposition_open_z_restart_mpi PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint PROCESSORS 2)
    endif()

    add_test(NAME SSPAGBDeposition_schedule COMMAND SSPAGBDeposition ${single_input} test.open_z=1 test.restart=1 test.schedule=1 ${QuokkaTestParams}
        WORKING_DIRECTORY ${edge_dir})
    set_tests_properties(SSPAGBDeposition_schedule PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint)
    if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
        add_test(NAME SSPAGBDeposition_schedule_mpi
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${single_input} test.open_z=1 test.restart=1 test.schedule=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${edge_dir})
        set_tests_properties(SSPAGBDeposition_schedule_mpi PROPERTIES FIXTURES_REQUIRED agb_open_z_checkpoint PROCESSORS 2)
    endif()

    # Optional real-table tests. The table is external data in the format of particles/ssp_agb_k16.hpp: nothing is
    # packaged, and these tests exist only when QUOKKA_FIXED_AGB_K16_TABLE names it. They run in a directory of their
    # own, so their checkpoint never mixes with the one of the tests above. The age puts a tabulated lifetime
    # (453.6 Myr) inside the first interval.
    set(QUOKKA_FIXED_AGB_K16_TABLE "" CACHE FILEPATH "External K16 Z=0.014 table for the optional SSPAGBDeposition real-table tests")
    if(QUOKKA_FIXED_AGB_K16_TABLE)
        if(NOT IS_ABSOLUTE "${QUOKKA_FIXED_AGB_K16_TABLE}" OR NOT EXISTS "${QUOKKA_FIXED_AGB_K16_TABLE}" OR IS_DIRECTORY "${QUOKKA_FIXED_AGB_K16_TABLE}")
            message(FATAL_ERROR "QUOKKA_FIXED_AGB_K16_TABLE must be the absolute path of an existing file: ${QUOKKA_FIXED_AGB_K16_TABLE}")
        endif()
        set(k16_dir ${CMAKE_CURRENT_BINARY_DIR}/k16)
        file(MAKE_DIRECTORY ${k16_dir})
        set(k16 ${single_input} old_agb.table=${QUOKKA_FIXED_AGB_K16_TABLE} old_stars.age=453*Myr "old_agb.isotopes=C12 N14")
        add_test(NAME SSPAGBDepositionK16 COMMAND SSPAGBDeposition ${k16} ${QuokkaTestParams} WORKING_DIRECTORY ${k16_dir})
        set_tests_properties(SSPAGBDepositionK16 PROPERTIES FIXTURES_SETUP agb_deposit_k16_checkpoint)
        file(MAKE_DIRECTORY ${k16_dir}/open_z)
        add_test(NAME SSPAGBDepositionK16_open_z COMMAND SSPAGBDeposition ${k16} test.open_z=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${k16_dir}/open_z)
        set_tests_properties(SSPAGBDepositionK16_open_z PROPERTIES FIXTURES_SETUP agb_k16_open_z_checkpoint)
        add_test(NAME SSPAGBDepositionK16_open_z_restart COMMAND SSPAGBDeposition ${k16} test.open_z=1 test.restart=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${k16_dir}/open_z)
        set_tests_properties(SSPAGBDepositionK16_open_z_restart PROPERTIES FIXTURES_REQUIRED agb_k16_open_z_checkpoint)
        # The box contains 702 full sources and a remainder of about 1.e-7 of a full source.
        file(MAKE_DIRECTORY ${k16_dir}/remainder)
        set(remainder ${single_input} old_agb.table=${QUOKKA_FIXED_AGB_K16_TABLE} old_stars.age=300*Myr
            old_stars.particle_mass_Msun=2001.3088893130516 test.open_z=1)
        add_test(NAME SSPAGBDepositionK16_remainder COMMAND SSPAGBDeposition ${remainder} ${QuokkaTestParams}
            WORKING_DIRECTORY ${k16_dir}/remainder)
        set_tests_properties(SSPAGBDepositionK16_remainder PROPERTIES FIXTURES_SETUP agb_remainder_checkpoint)
        add_test(NAME SSPAGBDepositionK16_remainder_restart COMMAND SSPAGBDeposition ${remainder} test.restart=1 ${QuokkaTestParams}
            WORKING_DIRECTORY ${k16_dir}/remainder)
        set_tests_properties(SSPAGBDepositionK16_remainder_restart PROPERTIES FIXTURES_REQUIRED agb_remainder_checkpoint)
        # Small releases from an old population exercise the inventory roundoff bound.
        file(MAKE_DIRECTORY ${k16_dir}/old)
        add_test(NAME SSPAGBDepositionK16_old COMMAND SSPAGBDeposition ${single_input}
            old_agb.table=${QUOKKA_FIXED_AGB_K16_TABLE} old_stars.age=12180*Myr "old_agb.isotopes=O16 Ba138"
            ${QuokkaTestParams} WORKING_DIRECTORY ${k16_dir}/old)
        add_test(NAME SSPAGBDepositionK16_restart COMMAND SSPAGBDeposition ${k16} test.restart=1 ${QuokkaTestParams} WORKING_DIRECTORY ${k16_dir})
        set_tests_properties(SSPAGBDepositionK16_restart PROPERTIES FIXTURES_REQUIRED agb_deposit_k16_checkpoint)
        if(AMReX_MPI AND MPIEXEC_EXECUTABLE)
            add_test(NAME SSPAGBDepositionK16_restart_mpi
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:SSPAGBDeposition> ${MPIEXEC_POSTFLAGS} ${k16} test.restart=1 ${QuokkaTestParams}
                WORKING_DIRECTORY ${k16_dir})
            set_tests_properties(SSPAGBDepositionK16_restart_mpi PROPERTIES FIXTURES_REQUIRED agb_deposit_k16_checkpoint PROCESSORS 2)
        endif()
    endif()
endif()
