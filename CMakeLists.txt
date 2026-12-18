cmake_minimum_required(VERSION 3.15)
project(Soft_Computing CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Header-only libraries --------------------------------------------------
# ga/  : GA toolbox (Assignment 1, Part 1)
# nn/  : neural network from scratch (Project, Part 1)
add_library(ga INTERFACE)
target_include_directories(ga INTERFACE ${CMAKE_SOURCE_DIR}/ga)

add_library(nn INTERFACE)
target_include_directories(nn INTERFACE ${CMAKE_SOURCE_DIR}/nn ${CMAKE_SOURCE_DIR}/data)

add_library(data INTERFACE)
target_include_directories(data INTERFACE ${CMAKE_SOURCE_DIR}/data)
target_link_libraries(data INTERFACE nn)

add_library(hybrid_lib INTERFACE)
target_include_directories(hybrid_lib INTERFACE ${CMAKE_SOURCE_DIR}/hybrid)
target_link_libraries(hybrid_lib INTERFACE nn ga)

# Programs ---------------------------------------------------------------
# Assignment 1, Part 2: CVRP solver built on the GA toolbox
add_executable(cvrp assignment1/main.cpp)
target_link_libraries(cvrp PRIVATE ga)

# Project: hybrid neuro-genetic system
add_executable(hybrid main/hybrid_main.cpp)
target_link_libraries(hybrid PRIVATE nn ga hybrid_lib)
target_compile_definitions(hybrid PRIVATE PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")

# Tests: one target per member -------------------------------------------
add_executable(test_member1 tests/test_member1.cpp)
target_link_libraries(test_member1 PRIVATE nn)

add_executable(test_member2 tests/test_member2.cpp)
target_link_libraries(test_member2 PRIVATE nn)

add_executable(test_member3 tests/test_member3.cpp)
target_link_libraries(test_member3 PRIVATE nn data)

add_executable(test_member4 tests/test_member4.cpp)
target_link_libraries(test_member4 PRIVATE nn ga hybrid_lib)
