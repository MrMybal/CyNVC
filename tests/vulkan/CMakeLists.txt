set(CYNVC_TEST_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
file(MAKE_DIRECTORY "${CYNVC_TEST_SHADER_GEN_DIR}")

# Compile inline evaluation test kernels (Bound & BDA, FP16 & CoopVec) using `import cynvc;`
cynnl_add_slang_shader(
    NAME test_inline_bound_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_inline_eval.slang"
    ENTRY evalInlineBoundMain
    STAGE compute
    PROFILE spirv_1_6
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
cynnl_add_slang_shader(
    NAME test_inline_bda_fp16
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_inline_eval.slang"
    ENTRY evalInlineBdaMain
    STAGE compute
    PROFILE spirv_1_6
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
cynnl_add_slang_shader(
    NAME test_inline_bound_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_inline_eval.slang"
    ENTRY evalInlineBoundMain
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNVC_COOPVEC=1
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
cynnl_add_slang_shader(
    NAME test_inline_bda_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_inline_eval.slang"
    ENTRY evalInlineBdaMain
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNVC_COOPVEC=1
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
# Preset-specialized CoopVec path (cynvcEvaluateVisibilityCoopVecFixed)
cynnl_add_slang_shader(
    NAME test_inline_fixed_coopvec
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_inline_fixed_coopvec.slang"
    ENTRY evalInlineFixedMain
    STAGE compute
    PROFILE spirv_1_6
    CAPABILITIES spvCooperativeVectorNV
    DEFINES CYNVC_COOPVEC=1
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
# Host-side read of the light state (cynvcLightVisibilityFloor, cynvcLightBoost)
cynnl_add_slang_shader(
    NAME test_light_state
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_light_state.slang"
    ENTRY readLightStateMain
    STAGE compute
    PROFILE spirv_1_6
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)
# Host-side read of the parameters after the world box moved (cynvcPackQueryInput, cynvcInsideWorldBox)
cynnl_add_slang_shader(
    NAME test_world_box
    SOURCE "${PROJECT_SOURCE_DIR}/shaders/kernels/test_world_box.slang"
    ENTRY packWorldBoxMain
    STAGE compute
    PROFILE spirv_1_6
    NAMESPACE "cynvc::test_shaders"
    INCLUDE_DIRS "${CYNVC_PUBLIC_SLANG_DIR}"
    EXTRA_ARGS -fvk-use-scalar-layout
    OUTPUT_DIR "${CYNVC_TEST_SHADER_GEN_DIR}"
    DEPENDS ${CYNVC_PUBLIC_SLANG_DEPS}
)

set(_cynvc_vk_test_sources
    main.cpp
    test_vk_indirect.cpp
    test_vk_lights.cpp
    test_vk_params.cpp
    test_vk_shader_source.cpp
    test_vk_parity.cpp
    test_vk_sync.cpp
    test_vk_training.cpp
    test_vk_world.cpp
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_vk_multi_room.cpp" AND EXISTS "${PROJECT_SOURCE_DIR}/src/vk/multi_room_renderer.cpp")
    list(APPEND _cynvc_vk_test_sources test_vk_clusters.cpp test_vk_multi_room.cpp)
endif()

add_executable(cynvc-tests-vulkan
    ${_cynvc_vk_test_sources}
    "${test_inline_bound_fp16_SPV_HEADER}"
    "${test_inline_bda_fp16_SPV_HEADER}"
    "${test_inline_bound_coopvec_SPV_HEADER}"
    "${test_inline_bda_coopvec_SPV_HEADER}"
    "${test_inline_fixed_coopvec_SPV_HEADER}"
    "${test_light_state_SPV_HEADER}"
    "${test_world_box_SPV_HEADER}"
)
target_include_directories(cynvc-tests-vulkan PRIVATE "${CYNVC_TEST_SHADER_GEN_DIR}")
target_link_libraries(cynvc-tests-vulkan PRIVATE cynvc::vk cynnl::vk_headless doctest::doctest)
get_target_property(_cynvc_spv_dir cynvc_vk CYNVC_SPIRV_OUTPUT_DIR)
target_compile_definitions(cynvc-tests-vulkan PRIVATE CYNVC_SPIRV_DIR="${_cynvc_spv_dir}")
cynvc_configure_target(cynvc-tests-vulkan)
add_test(NAME cynvc-tests-vulkan COMMAND cynvc-tests-vulkan)
