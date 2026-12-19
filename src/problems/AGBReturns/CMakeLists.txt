quokka_add_problem(JOB_NAME AGBReturns)

set(QUOKKA_K16_TABLE "" CACHE FILEPATH "Optional K16 extract for the AGBReturns_K16 test")
if(QUOKKA_K16_TABLE)
    add_test(NAME AGBReturns_K16 COMMAND AGBReturns ${QuokkaCode_SOURCE_DIR}/inputs/AGBReturns.toml
             "agb.table=${QUOKKA_K16_TABLE}" ${QuokkaTestParams})
endif()
