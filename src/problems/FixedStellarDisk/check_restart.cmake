# A changed survival fraction is a model mismatch, even if every saved mass is valid.
execute_process(COMMAND "${exe}" "${input}" restartfile=disk_chk0000001 checkpoint_interval=-1
    test.expected_sources=703 old_stars.surviving_fraction=0.61 amrex.call_addr2line=0
    RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
message(STATUS "Restart returned ${status}\n${log}")
if(status STREQUAL "0" OR NOT log MATCHES "incompatible fixed disk checkpoint")
    message(FATAL_ERROR "Expected rejection of a changed disk model on restart")
endif()
