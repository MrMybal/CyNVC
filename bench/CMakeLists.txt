add_executable(cynvc-bench
    main.cpp
)
target_link_libraries(cynvc-bench PRIVATE cynvc::vk cynnl::vk_headless)
cynvc_configure_target(cynvc-bench)
