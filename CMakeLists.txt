cmake_minimum_required(VERSION 3.24)

project(LBM LANGUAGES CXX CUDA)

find_package(SFML 3 REQUIRED COMPONENTS Graphics)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)

add_executable(LBM
    src/main.cpp
    src/GUI.cpp
    src/Flag.cpp
    src/System.cu
)

set_target_properties(LBM PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    CUDA_RUNTIME_LIBRARY Shared
)

target_compile_definitions(LBM PRIVATE _USE_MATH_DEFINES)

target_link_libraries(LBM PRIVATE
    SFML::Graphics
    OpenMP::OpenMP_CXX
)

add_custom_command(TARGET LBM POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:LBM>
        $<TARGET_FILE_DIR:LBM>
    COMMAND_EXPAND_LISTS
)

if(WIN32)
    # CUDA 13+ moved the runtime DLL from bin/ to bin/x64/
    file(GLOB cuda_runtime_dlls
        "${CUDAToolkit_BIN_DIR}/cudart64_*.dll"
        "${CUDAToolkit_BIN_DIR}/x64/cudart64_*.dll")
    if(NOT cuda_runtime_dlls)
        message(FATAL_ERROR "CUDA runtime DLL not found in ${CUDAToolkit_BIN_DIR}")
    endif()
    add_custom_command(TARGET LBM POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${cuda_runtime_dlls}
            $<TARGET_FILE_DIR:LBM>
        COMMAND_EXPAND_LISTS
    )
endif()