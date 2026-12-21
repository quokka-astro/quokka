quokka_add_problem(JOB_NAME AGBReturns)

# Exercise the checksum guard even when the external K16 data are unavailable.
string(REPEAT "0" 41183 corrupt_extract)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/corrupt_k16.dat" CONTENT "${corrupt_extract}")
add_test(NAME AGBReturns_RejectCorrupt COMMAND AGBReturns ${QuokkaCode_SOURCE_DIR}/inputs/AGBReturns.toml
         "agb.corrupt_table=${CMAKE_CURRENT_BINARY_DIR}/corrupt_k16.dat" ${QuokkaTestParams})

set(QUOKKA_K16_TABLE "" CACHE FILEPATH "Optional K16 extract for the AGBReturns_K16 test")
if(QUOKKA_K16_TABLE)
    add_test(NAME AGBReturns_K16 COMMAND AGBReturns ${QuokkaCode_SOURCE_DIR}/inputs/AGBReturns.toml
             "agb.table=${QUOKKA_K16_TABLE}" ${QuokkaTestParams})
endif()
