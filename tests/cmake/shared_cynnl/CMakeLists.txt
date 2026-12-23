# SPDX-License-Identifier: MIT
# An application that builds CyNVC together with other libraries based on CyNNL. Configured only, by the
# ctests cynvc-cmake-*; nothing is compiled.
#   CASE=import   CyNVC adds CyNNL, then another library asks for it
#   CASE=present  the application already has CyNNL
#   CASE=old      the application has a CyNNL older than CyNVC accepts: configuration must fail
cmake_minimum_required(VERSION 3.23)
project(CyNVCSharedCyNNL LANGUAGES C CXX)
set(CYNVC_ENABLE_VULKAN OFF)

if(CASE STREQUAL "present")
    include("${CYNNL_DIR}/cmake/ImportCyNNL.cmake")
    cynnl_import(FOR Application VERSION 0.4.2 VULKAN OFF)
elseif(CASE STREQUAL "old")
    add_library(old_cynnl INTERFACE) # as CyNNL 0.4.1 and earlier: no CYNNL_VERSION property
    add_library(cynnl::core ALIAS old_cynnl)
endif()
# The application's own choices for CyNNL: CyNVC must leave the cache alone.
set(CYNNL_BUILD_BENCHMARKS ON CACHE BOOL "The application's choice")
set(CYNNL_ENABLE_VULKAN ON CACHE BOOL "The application's choice")

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../../.." cynvc EXCLUDE_FROM_ALL)

if(NOT TARGET cynvc::core)
    message(FATAL_ERROR "cynvc::core is missing")
endif()
# The scene of the tests and benchmarks stays out of what an application compiles and includes.
file(GLOB_RECURSE _scene "${CMAKE_CURRENT_SOURCE_DIR}/../../../include/*multi_room*"
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../../src/*multi_room*"
                         "${CMAKE_CURRENT_SOURCE_DIR}/../../../shaders/*multi_room*")
if(_scene)
    message(FATAL_ERROR "the test scene is part of the library: ${_scene}")
endif()
foreach(_option IN ITEMS CYNNL_BUILD_BENCHMARKS CYNNL_ENABLE_VULKAN)
    if(NOT $CACHE{${_option}})
        message(FATAL_ERROR "CyNVC changed ${_option} in the application's cache")
    endif()
endforeach()
if(TARGET cynnl::vk)
    message(FATAL_ERROR "CyNVC without Vulkan added CyNNL with Vulkan")
endif()
# The next library of the family finds the same CyNNL.
if(NOT COMMAND cynnl_import)
    message(FATAL_ERROR "CyNVC does not use CyNNL's shared import")
endif()
cynnl_import(FOR AnotherLibrary VERSION 0.4.2 VULKAN OFF)
message(STATUS "shared CyNNL: ok")
