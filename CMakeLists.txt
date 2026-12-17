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
target_include_directories(nn INTERFACE ${CMAKE_SOURCE_DIR}/nn)

# Programs ---------------------------------------------------------------
# Assignment 1, Part 2: CVRP solver built on the GA toolbox
add_executable(cvrp assignment1/main.cpp)
target_link_libraries(cvrp PRIVATE ga)

# Project: hybrid neuro-genetic system
add_executable(hybrid apps/hybrid_main.cpp)
target_link_libraries(hybrid PRIVATE nn ga)

# Tests: one target per member -------------------------------------------
add_executable(test_member1 tests/test_member1.cpp)
target_link_libraries(test_member1 PRIVATE nn)
