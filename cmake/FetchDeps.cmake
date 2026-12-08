# Test dependency: doctest (MIT License).
# Prefers CyNNL's bundled third_party/doctest (zero network download) when available,
# otherwise falls back to FetchContent.
if(CYNVC_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(_cynvc_bundled_doctest "")
    if(DEFINED CYNNL_DIR_ABS AND EXISTS "${CYNNL_DIR_ABS}/third_party/doctest/doctest.h")
        set(_cynvc_bundled_doctest "${CYNNL_DIR_ABS}/third_party/doctest")
    endif()

    if(_cynvc_bundled_doctest)
        add_library(cynvc_doctest INTERFACE)
        cmake_path(GET _cynvc_bundled_doctest PARENT_PATH _cynvc_doctest_inc)
        target_include_directories(cynvc_doctest SYSTEM INTERFACE "${_cynvc_doctest_inc}")
        add_library(doctest::doctest ALIAS cynvc_doctest)
        message(STATUS "CyNVC: using bundled doctest from ${_cynvc_bundled_doctest}")
    else()
        include(FetchContent)
        FetchContent_Declare(
            doctest
            GIT_REPOSITORY https://github.com/doctest/doctest.git
            GIT_TAG        v2.4.11
            GIT_SHALLOW    TRUE
        )
        set(DOCTEST_WITH_TESTS OFF CACHE BOOL "" FORCE)
        set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(doctest)
    endif()
endif()
