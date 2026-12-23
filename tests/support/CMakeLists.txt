# The two-story building that the tests and the benchmarks render. Not part of the library: built only
# with one of them, and its shaders stay out of CYNVC_SPIRV_OUTPUT_DIR.
#   cynvc_test_scene     the scene on the CPU (cynvc/core/multi_room_scene.hpp)
#   cynvc_test_renderer  its Vulkan renderer (cynvc/vk/multi_room_renderer.hpp), with cynvc::vk

add_library(cynvc_test_scene STATIC multi_room_scene.cpp)
target_include_directories(cynvc_test_scene PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cynvc_test_scene PUBLIC cynvc::core)
cynvc_configure_target(cynvc_test_scene)

if(NOT TARGET cynvc::vk)
    return()
endif()

set(_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${_gen_dir}")

# cynvc_test_scene_shader(<name> <entry> [<extra arguments of cynnl_add_slang_shader>...])
function(cynvc_test_scene_shader name entry)
    cynnl_add_slang_shader(
        NAME ${name}
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/multi_room_render.slang"
        ENTRY ${entry}
        STAGE compute
        PROFILE spirv_1_6
        NAMESPACE "cynvc::test_shaders"
        INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        EXTRA_ARGS -fvk-use-scalar-layout
        OUTPUT_DIR "${_gen_dir}"
        OUTPUT_HEADER "${_gen_dir}/${name}_spv.hpp"
        DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/multi_room_scene.slang"
        ${ARGN}
    )
endfunction()
cynvc_test_scene_shader(multi_room_gt           renderGroundTruthMain)
cynvc_test_scene_shader(multi_room_wrs_fp16     renderWrsMain)
cynvc_test_scene_shader(multi_room_wrs_coopvec  renderWrsMain
    CAPABILITIES spvCooperativeVectorNV DEFINES CYNVC_COOPVEC=1)
cynvc_test_scene_shader(multi_room_heatmap_fp16 renderHeatmapMain)

add_library(cynvc_test_renderer STATIC
    multi_room_renderer.cpp
    "${_gen_dir}/multi_room_gt_spv.hpp"
    "${_gen_dir}/multi_room_wrs_fp16_spv.hpp"
    "${_gen_dir}/multi_room_wrs_coopvec_spv.hpp"
    "${_gen_dir}/multi_room_heatmap_fp16_spv.hpp"
)
target_include_directories(cynvc_test_renderer PRIVATE "${_gen_dir}")
target_link_libraries(cynvc_test_renderer PUBLIC cynvc_test_scene cynvc::vk)
cynvc_configure_target(cynvc_test_renderer)
