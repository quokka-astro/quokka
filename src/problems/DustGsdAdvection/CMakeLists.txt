quokka_add_problem(JOB_NAME DustGsdAdvection ADD_TEST OFF)
find_package(Python REQUIRED COMPONENTS Interpreter)
add_test(NAME DustGsdAdvection
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/checkAdvection.py
    $<TARGET_FILE:DustGsdAdvection> ${CMAKE_SOURCE_DIR}/inputs/DustGsdAdvection.toml
    ${CMAKE_CURRENT_BINARY_DIR}/verification)
