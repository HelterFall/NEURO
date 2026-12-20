cmake_minimum_required(VERSION 3.22.1)
project(neuro_jni LANGUAGES C CXX)

include(FetchContent)

# Keep the llama.cpp build lean. The upstream revision is fetched at build time
# so the project follows the current llama.cpp C API rather than a stale fork.
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(llama_cpp)

add_library(neuro_jni SHARED native-lib.cpp)
target_compile_features(neuro_jni PRIVATE cxx_std_17)
target_compile_options(neuro_jni PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(neuro_jni PRIVATE llama android log)
