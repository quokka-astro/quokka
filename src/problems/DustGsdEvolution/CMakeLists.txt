quokka_add_problem(JOB_NAME DustGsdEvolution ADD_TEST OFF)
find_package(Python REQUIRED COMPONENTS Interpreter)
add_test(NAME DustGsdEvolution
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/checkEvolution.py
    $<TARGET_FILE:DustGsdEvolution> ${CMAKE_SOURCE_DIR}/inputs/DustGsdEvolution.toml
    ${CMAKE_CURRENT_BINARY_DIR}/verification)
