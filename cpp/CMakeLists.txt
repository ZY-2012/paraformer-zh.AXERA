cmake_minimum_required(VERSION 3.13)
project(paraformer_ax CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -mcpu=cortex-a55 -mtune=cortex-a55 -ffast-math -fvisibility=hidden -fdata-sections -ffunction-sections")

set(BSP_DIR "" CACHE PATH "AX BSP root (contains include/ and lib/)")
set(KNF_ROOT "${CMAKE_SOURCE_DIR}/third_party/kaldi-native-fbank" CACHE PATH "kaldi-native-fbank")
set(TARGET_NAME "paraformer_ax" CACHE STRING "output binary name")

if(NOT EXISTS "${BSP_DIR}/include/ax_engine_api.h")
  message(FATAL_ERROR "BSP_DIR invalid: ${BSP_DIR} (need include/ax_engine_api.h)")
endif()
include_directories(${BSP_DIR}/include ${CMAKE_SOURCE_DIR}/src ${KNF_ROOT}/include)
link_directories(${BSP_DIR}/lib ${KNF_ROOT}/lib)

set(MSP_LIBS ax_engine ax_sys)
if(EXISTS "${BSP_DIR}/lib/libax_interpreter.so" OR EXISTS "${BSP_DIR}/lib/libax_interpreter.a")
  list(APPEND MSP_LIBS ax_interpreter)
endif()

add_executable(${TARGET_NAME} src/main.cpp)
target_link_libraries(${TARGET_NAME} ${MSP_LIBS} kaldi-native-fbank-core kissfft-float pthread m dl)
target_link_options(${TARGET_NAME} PRIVATE "-Wl,--gc-sections")
set_target_properties(${TARGET_NAME} PROPERTIES INSTALL_RPATH "\$ORIGIN;/opt/lib")
