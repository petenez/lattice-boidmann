cmake_minimum_required(VERSION 3.24)

project(LBM LANGUAGES CXX CUDA)

find_package(SFML 3 REQUIRED COMPONENTS Graphics)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(CUDAToolkit REQUIRED)

add_executable(LBM
    src/main.cpp
    src/GUI.cpp
    src/System.cu
)

set_target_properties(LBM PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
)

target_compile_definitions(LBM PRIVATE _USE_MATH_DEFINES)

target_link_libraries(LBM PRIVATE
    SFML::Graphics
    OpenMP::OpenMP_CXX
)

# cudadevrt.lib (linked by CMake's VS generator) requests the static CRT (LIBCMT).
# Keep the whole target on the dynamic CRT the rest of the project uses.
if(MSVC)
    target_link_options(LBM PRIVATE "/NODEFAULTLIB:LIBCMT")
    target_compile_options(LBM PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

add_custom_command(TARGET LBM POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:LBM>
        $<TARGET_FILE_DIR:LBM>
    COMMAND_EXPAND_LISTS
)
