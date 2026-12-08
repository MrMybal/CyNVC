# Imports CyNNL >= 0.4 (cynnl::core, cynnl::vk, cynnl_add_slang_shader()).
#
#   - Default: add_subdirectory(${CYNNL_DIR}) (sibling checkout ../CyNNL).
#     Provides cynnl::core, cynnl::vk, and cynnl::vk_headless (for Vulkan tests/benchmarks).
#   - CYNVC_USE_INSTALLED_CYNNL=ON: find_package(CyNNL 0.4 CONFIG REQUIRED).

option(CYNVC_USE_INSTALLED_CYNNL "Use an installed CyNNL 0.4 package (find_package) instead of add_subdirectory" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL 0.4 source tree")

if(CYNVC_USE_INSTALLED_CYNNL)
    find_package(CyNNL 0.4 CONFIG REQUIRED)
    message(STATUS "CyNVC: using installed CyNNL ${CyNNL_VERSION}")
else()
    get_filename_component(CYNNL_DIR_ABS "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${CYNNL_DIR_ABS}/CMakeLists.txt")
        message(FATAL_ERROR "CyNVC: CyNNL not found at '${CYNNL_DIR_ABS}'. Pass -DCYNNL_DIR=/path/to/CyNNL "
                            "or -DCYNVC_USE_INSTALLED_CYNNL=ON.")
    endif()

    file(STRINGS "${CYNNL_DIR_ABS}/CMakeLists.txt" _cynnl_version_line REGEX "^[ \t]*VERSION[ \t]+[0-9]+\\.[0-9]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _cynnl_version "${_cynnl_version_line}")
    if(_cynnl_version VERSION_LESS 0.4.0)
        message(FATAL_ERROR "CyNVC: CyNNL >= 0.4.0 is required (found '${_cynnl_version}' in ${CYNNL_DIR_ABS}).")
    endif()
    message(STATUS "CyNVC: using CyNNL ${_cynnl_version} from ${CYNNL_DIR_ABS}")

    set(CYNNL_ENABLE_VULKAN ${CYNVC_ENABLE_VULKAN} CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CYNNL_DIR_ABS}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
endif()

if(CYNVC_ENABLE_VULKAN AND NOT TARGET cynnl::vk)
    message(FATAL_ERROR "CyNVC: CYNVC_ENABLE_VULKAN=ON but the CyNNL package has no cynnl::vk target "
                        "(CyNNL was built with CYNNL_ENABLE_VULKAN=OFF).")
endif()
