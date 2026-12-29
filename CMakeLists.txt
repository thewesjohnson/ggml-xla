cmake_minimum_required(VERSION 3.16)
project(ggml-xla LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source tree")
set(LLAMA_CPP_BUILD_DIR "" CACHE PATH "Path to llama.cpp build/bin directory")
set(PJRT_C_API_DIR "" CACHE PATH "Path to directory containing pjrt_c_api.h")

if(NOT LLAMA_CPP_DIR OR NOT LLAMA_CPP_BUILD_DIR)
    message(FATAL_ERROR "Set -DLLAMA_CPP_DIR=/path/to/llama.cpp and -DLLAMA_CPP_BUILD_DIR=/path/to/llama.cpp/build/bin")
endif()

add_library(ggml-xla SHARED src/ggml-xla.cpp)
target_compile_definitions(ggml-xla PRIVATE GGML_BACKEND_DL)
target_include_directories(ggml-xla PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${LLAMA_CPP_DIR}/ggml/include
    ${LLAMA_CPP_DIR}/ggml/src
)
if(PJRT_C_API_DIR)
    target_include_directories(ggml-xla PRIVATE ${PJRT_C_API_DIR})
endif()

find_library(GGML_BASE_LIB NAMES ggml-base PATHS ${LLAMA_CPP_BUILD_DIR} NO_DEFAULT_PATH REQUIRED)
target_link_libraries(ggml-xla PRIVATE ${GGML_BASE_LIB} ${CMAKE_DL_LIBS})
set_target_properties(ggml-xla PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_BUILD_DIR}"
    INSTALL_RPATH "${LLAMA_CPP_BUILD_DIR}"
)
