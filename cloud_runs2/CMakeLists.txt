# Cloud runs of the revised FHEMaLe manuscript: build against an installed OpenFHE (tested with -Wall -Werror).
cmake_minimum_required(VERSION 3.16.3)
project(fhemale_cloud_runs2 CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(OpenFHE CONFIG REQUIRED)
# Stop early with a clear message when CMake found an OpenFHE build folder that was never installed.
if(NOT EXISTS "${OpenFHE_INCLUDE}/pke/openfhe.h")
  message(FATAL_ERROR "\nOpenFHE config found in ${OpenFHE_DIR}, but openfhe.h is not at ${OpenFHE_INCLUDE}/pke/.\n"
    "OpenFHE is built but not installed. In your openfhe-development/build folder run:\n"
    "    sudo make install && sudo ldconfig\n"
    "then here: rm -rf build && mkdir build && cd build && cmake .. -DOpenFHE_DIR=/usr/local/lib/OpenFHE && make -j4\n")
endif()
message(STATUS "Using OpenFHE ${OpenFHE_VERSION} from ${OpenFHE_INCLUDE}")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenFHE_CXX_FLAGS} -Wall -Werror")
include_directories(${OPENMP_INCLUDES} ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
                    ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
link_directories(${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
if(BUILD_STATIC)
  set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS} -static")
  link_libraries(${OpenFHE_STATIC_LIBRARIES})
else()
  set(CMAKE_EXE_LINKER_FLAGS ${OpenFHE_EXE_LINKER_FLAGS})
  link_libraries(${OpenFHE_SHARED_LIBRARIES})
endif()
add_executable(ckks_eval ckks_eval.cpp)
add_executable(ckks_params_print ckks_params_print.cpp)
add_executable(tfhe_params_print tfhe_params_print.cpp)
add_executable(knn_ckks_mem knn_ckks/knn_ckks_mem.cpp)
