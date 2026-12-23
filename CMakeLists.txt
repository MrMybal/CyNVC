cmake_minimum_required(VERSION 3.23)

project(CyNVC
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Visibility Cache - Real-time online neural light visibility cache built on CyNNL 0.4.2 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNVC_ENABLE_VULKAN       "Build Vulkan 1.3/1.4 + Slang runtime (cynvc_vk)"         ON)
option(CYNVC_EMBED_SPIRV         "Embed compiled SPIR-V shaders into cynvc_vk"              ON)
option(CYNVC_BUILD_TESTS         "Build unit, parity, and multi-room validation tests"      ${PROJECT_IS_TOP_LEVEL})
option(CYNVC_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"                ${PROJECT_IS_TOP_LEVEL})
option(CYNVC_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNVC targets"       OFF)
option(CYNVC_ENABLE_SANITIZERS   "Enable AddressSanitizer (+ UBSan on GCC/Clang)"           OFF)

set(CYNVC_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory containing CyNVC public inline Slang modules (import cynvc;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

if(CYNVC_ENABLE_SANITIZERS)
    if(MSVC)
        foreach(_cfg_var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
            string(REGEX REPLACE "/RTC[1csu]*" "" ${_cfg_var} "${${_cfg_var}}")
        endforeach()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
    message(STATUS "CyNVC: sanitizers enabled")
endif()

# ---------------------------------------------------------------------------
# CyNNL >= 0.4.2 (cynnl::core, cynnl::vk, cynnl_add_slang_shader()) and doctest for the tests, through
# the import that CyNNL shares with the libraries built on it: several of them fit in one build, and
# nothing is downloaded.
#   - Default: sources of ${CYNNL_DIR} (sibling checkout ../CyNNL). The only way to have
#     cynnl::vk_headless, which the Vulkan tests and benchmarks need.
#   - CYNVC_USE_INSTALLED_CYNNL=ON: installed package.
# ---------------------------------------------------------------------------
option(CYNVC_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of its sources" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL source tree")
if(CYNVC_USE_INSTALLED_CYNNL)
    find_package(CyNNL 0.4.2 CONFIG REQUIRED)
    # An installed CyNNL comes without doctest: use the one of its sources when they are there. Otherwise
    # cynnl_import() looks for a doctest package.
    if(CYNVC_BUILD_TESTS AND NOT TARGET doctest::doctest AND EXISTS "${CYNNL_DIR}/third_party/doctest/doctest.h")
        add_library(cynvc_doctest INTERFACE)
        target_include_directories(cynvc_doctest SYSTEM INTERFACE "${CYNNL_DIR}/third_party")
        add_library(doctest::doctest ALIAS cynvc_doctest)
    endif()
elseif(NOT COMMAND cynnl_import)
    get_filename_component(_cynvc_cynnl_dir "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${_cynvc_cynnl_dir}/cmake/ImportCyNNL.cmake")
        message(FATAL_ERROR "CyNVC: CyNNL >= 0.4.2 not found at '${_cynvc_cynnl_dir}'. "
                            "Pass -DCYNNL_DIR=/path/to/CyNNL or -DCYNVC_USE_INSTALLED_CYNNL=ON.")
    endif()
    include("${_cynvc_cynnl_dir}/cmake/ImportCyNNL.cmake")
endif()
cynnl_import(FOR CyNVC VERSION 0.4.2 VULKAN ${CYNVC_ENABLE_VULKAN} DOCTEST ${CYNVC_BUILD_TESTS})

file(GLOB CYNVC_PUBLIC_SLANG_DEPS CONFIGURE_DEPENDS "${CYNVC_PUBLIC_SLANG_DIR}/*.slang")
list(SORT CYNVC_PUBLIC_SLANG_DEPS)
set(CYNVC_PUBLIC_SLANG_DEPS "${CYNVC_PUBLIC_SLANG_DEPS}" CACHE INTERNAL "CyNVC public Slang modules")

# ---------------------------------------------------------------------------
# Warning & compiler configuration helper
# ---------------------------------------------------------------------------
function(cynvc_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNVC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNVC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Generated <cynvc/version.hpp>
# ---------------------------------------------------------------------------
set(CYNVC_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynvc/version.hpp.in "${CYNVC_GENERATED_INCLUDE_DIR}/cynvc/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# Target: cynvc_core (ALIAS cynvc::core, pure C++20, zero Vulkan dependency)
# ---------------------------------------------------------------------------
add_library(cynvc_core STATIC
    src/core/config.cpp
    src/core/encoding.cpp
    src/core/bce_loss.cpp
    src/core/wrs.cpp
    src/core/light_tracker.cpp
    src/core/world_frame.cpp
    src/core/cpu_session.cpp
)
add_library(cynvc::core ALIAS cynvc_core)

target_include_directories(cynvc_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNVC_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:include>
)
target_compile_features(cynvc_core PUBLIC cxx_std_20)
target_link_libraries(cynvc_core PUBLIC cynnl::core)
set_target_properties(cynvc_core PROPERTIES
    EXPORT_NAME core
    DEBUG_POSTFIX d
    CYNVC_PUBLIC_SLANG_DIR "${CYNVC_PUBLIC_SLANG_DIR}"
    CYNVC_PUBLIC_SLANG_DEPS "${CYNVC_PUBLIC_SLANG_DEPS}"
)
cynvc_configure_target(cynvc_core)

# ---------------------------------------------------------------------------
# Target: cynvc_vk (ALIAS cynvc::vk, optional Vulkan 1.3/1.4 + Slang runtime)
# ---------------------------------------------------------------------------
if(CYNVC_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNVC_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNVC_HAS_VK_HEADLESS TRUE)
elseif(CYNVC_ENABLE_VULKAN AND (CYNVC_BUILD_TESTS OR CYNVC_BUILD_BENCHMARKS))
    message(STATUS "CyNVC: cynnl::vk_headless unavailable (installed CyNNL package): Vulkan tests/benchmarks skipped")
endif()

set(_cynvc_build_benchmarks FALSE)
if(CYNVC_BUILD_BENCHMARKS AND CYNVC_ENABLE_VULKAN AND CYNVC_HAS_VK_HEADLESS)
    set(_cynvc_build_benchmarks TRUE)
endif()

if(CYNVC_BUILD_TESTS OR _cynvc_build_benchmarks)
    add_subdirectory(tests/support)
endif()

if(CYNVC_BUILD_TESTS)
    enable_testing()

    add_executable(cynvc-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_allocations.cpp
        tests/cpu/test_bce_grad_check.cpp
        tests/cpu/test_wrs_unbiased.cpp
        tests/cpu/test_light_tracker.cpp
        tests/cpu/test_world_box.cpp
        tests/cpu/test_cpu_session.cpp
        tests/cpu/test_multi_room_scene.cpp
    )
    target_link_libraries(cynvc-tests-cpu PRIVATE cynvc::core cynvc_test_scene doctest::doctest)
    cynvc_configure_target(cynvc-tests-cpu)
    add_test(NAME cynvc-tests-cpu COMMAND cynvc-tests-cpu)

    # CyNVC in a build shared with other libraries based on CyNNL (configuration only).
    if(PROJECT_IS_TOP_LEVEL AND NOT CYNVC_USE_INSTALLED_CYNNL)
        get_filename_component(_cynvc_cynnl_dir "${CYNNL_DIR}" ABSOLUTE)
        foreach(_case IN ITEMS import present old)
            add_test(NAME cynvc-cmake-${_case}
                COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/shared_cynnl"
                        -B "${CMAKE_BINARY_DIR}/cmake-tests/${_case}" -G "${CMAKE_GENERATOR}" "-DCASE=${_case}"
                        "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}" -DCMAKE_BUILD_TYPE=Release
                        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                        "-DCYNNL_DIR=${_cynvc_cynnl_dir}")
            # Outside of a developer shell the compiler cannot run: nothing to learn about CyNVC.
            set_tests_properties(cynvc-cmake-${_case} PROPERTIES
                SKIP_REGULAR_EXPRESSION "is not able to compile a simple test program")
        endforeach()
        set_tests_properties(cynvc-cmake-import cynvc-cmake-present PROPERTIES
            PASS_REGULAR_EXPRESSION "shared CyNNL: ok")
        set_tests_properties(cynvc-cmake-old PROPERTIES
            PASS_REGULAR_EXPRESSION "CyNNL >= 0.4.2 is required")
    endif()

    if(CYNVC_ENABLE_VULKAN AND TARGET cynvc::vk AND CYNVC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(_cynvc_build_benchmarks)
    add_subdirectory(bench)
endif()
