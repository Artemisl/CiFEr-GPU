cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

project(cifer LANGUAGES C CXX CUDA)
enable_testing()

# C compiler settings
set(CMAKE_C_STANDARD 11)

set(CMAKE_C_FLAGS "-Wall -Wextra -Wpedantic -Wredundant-decls \
-Wnested-externs -Wmissing-include-dirs -Wstrict-prototypes -Wwrite-strings \
-Wno-unused-parameter -Wshadow -Wold-style-definition")

# GCC warnings that Clang doesn't provide
if ("${CMAKE_C_COMPILER_ID}" STREQUAL "GNU")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wjump-misses-init -Wlogical-op")
endif ()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

set(CMAKE_C_FLAGS_DEBUG "-g")
set(CMAKE_C_FLAGS_RELEASE "-O2")

# Header files
include_directories(
        include
        external/munit
        external/uthash
        external/
        ${CMAKE_CURRENT_SOURCE_DIR}/external/CGBN/include
        ${CMAKE_CURRENT_SOURCE_DIR}/external/cuCollections/include
        ${CMAKE_CURRENT_SOURCE_DIR}/external/cccl/libcudacxx/include
        ${CMAKE_CURRENT_SOURCE_DIR}/external/cccl/thrust
        ${CMAKE_CURRENT_SOURCE_DIR}/external/cccl/cub
        ${CMAKE_CURRENT_SOURCE_DIR}/external/cccl/cudax/include
        )

link_directories(external/amcl/)

# Library sources
set(library_SOURCES
        src/data/mat.c
        src/data/mat_curve.c
        src/data/vec.c
        src/data/vec_float.c
        src/data/vec_curve.c
        src/internal/big.c
        src/internal/dlog_bsgs_cuda.cu
        src/internal/common.c
        src/internal/dlog.c
        src/internal/hash.c
        src/internal/keygen.c
        src/internal/prime.c
        src/internal/str.c
        src/innerprod/simple/ddh.c
        src/innerprod/simple/ddh_multi.c
        src/innerprod/simple/lwe.c
        src/innerprod/simple/ring_lwe.c
        src/innerprod/fullysec/damgard.c
        src/innerprod/fullysec/damgard_multi.c
        src/innerprod/fullysec/lwe_fs.c
        src/innerprod/fullysec/paillier.c
        src/innerprod/fullysec/dmcfe.c
        src/innerprod/fullysec/damgard_dec_multi.c
        src/innerprod/fullysec/fhipe.c
        src/innerprod/fullysec/fh_multi_ipe.c
        src/sample/normal.c
        src/sample/normal_cumulative.c
        src/sample/normal_double.c
        src/sample/normal_double_constant.c
        src/sample/normal_cdt.c
        src/sample/normal_negative.c
        src/sample/uniform.c
        src/abe/policy.c
        src/abe/gpsw.c
        src/abe/fame.c
        src/abe/dippe.c
        src/quadratic/sgp.c
        src/serialization/fame_ser.c
        src/serialization/data_ser.c
        src/serialization/gpsw_ser.c
        include/cifer/serialization/fame.pb-c.c
        include/cifer/serialization/data.pb-c.c
        include/cifer/serialization/gpsw.pb-c.c
        )
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(cifer SHARED ${library_SOURCES})
target_compile_options(cifer PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Link libraries that are used in our library
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS C)
target_link_libraries(cifer gmp sodium m amcl CUDA::cudart OpenMP::OpenMP_C)
# Search for protobuf-c library
find_package(PkgConfig)
if (PKG_CONFIG_FOUND)
    pkg_check_modules(PBUFC "libprotobuf-c >= 1.0.0")
    if (PBUFC_FOUND)
        target_link_libraries(cifer ${PBUFC_LIBRARIES})
        add_definitions(${PBUFC_CFLAGS} ${PBUFC_CFLAGS_OTHER})
        link_directories(${PBUFC_LIBRARY_DIRS})
    endif()
endif()

# Install library and copy header to install dir
install(TARGETS cifer DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)

# Create an executable
set(binary_SOURCES
        test/test.c
        test/data/mat.c
        test/data/vec.c
        test/internal/dlog.c
        test/internal/keygen.c
        test/internal/prime.c
        test/internal/str.c
        test/internal/big.c
        test/innerprod/simple/ddh.c
        test/innerprod/simple/ddh_multi.c
        test/innerprod/simple/lwe.c
        test/innerprod/simple/ring_lwe.c
        test/innerprod/fullysec/damgard.c
        test/innerprod/fullysec/damgard_multi.c
        test/innerprod/fullysec/lwe_fs.c
        test/innerprod/fullysec/paillier.c
        test/innerprod/fullysec/dmcfe.c
        test/innerprod/fullysec/damgard_dec_multi.c
        test/innerprod/fullysec/fhipe.c
        test/innerprod/fullysec/fh_multi_ipe.c
        test/sample/normal.c
        test/sample/normal_cumulative.c
        test/sample/normal_double.c
        test/sample/normal_double_constant.c
        test/sample/normal_cdt.c
        test/sample/normal_negative.c
        test/sample/uniform.c
        test/abe/policy.c
        test/abe/gpsw.c
        test/abe/fame.c
        test/abe/dippe.c
        external/munit/munit.c
        test/quadratic/sgp.c
        test/serialization/data_ser.c
        test/serialization/fame_ser.c
        test/serialization/gpsw_ser.c
        )

add_executable(cifer_test ${binary_SOURCES})

target_link_libraries(cifer_test PRIVATE cifer)
add_test(NAME cifer_test COMMAND cifer_test)
add_executable(cifer_gpu_test test/internal/dlog_bsgs_cuda.c)
target_link_libraries(cifer_gpu_test PRIVATE cifer)
add_test(NAME cifer_gpu_test COMMAND cifer_gpu_test)
set_tests_properties(cifer_gpu_test PROPERTIES LABELS gpu)


option(CIFER_BUILD_MNIST_BENCHMARKS
       "Build MNIST benchmark programs" OFF)

if(CIFER_BUILD_MNIST_BENCHMARKS)
    add_executable(mnist_cpu_openmp_baseline
        benchmarks/mnist/decryption/cpu_openmp_baseline.c)
    target_link_libraries(mnist_cpu_openmp_baseline
        PRIVATE cifer OpenMP::OpenMP_C)

    add_executable(mnist_multi_gpu_600_images
        benchmarks/mnist/decryption/multi_gpu_600_images.c)
    add_executable(mnist_multi_gpu_full_buffer
        benchmarks/mnist/decryption/multi_gpu_full_buffer.c)
    add_executable(mnist_multi_gpu_chunked
        benchmarks/mnist/decryption/multi_gpu_chunked.c)

    foreach(target
            mnist_multi_gpu_600_images
            mnist_multi_gpu_full_buffer
            mnist_multi_gpu_chunked)
        target_link_libraries(${target}
            PRIVATE cifer OpenMP::OpenMP_C CUDA::cudart)
    endforeach()

    add_executable(mnist_openmp_encrypt
        benchmarks/mnist/encryption/openmp_encrypt.c)
    target_link_libraries(mnist_openmp_encrypt
        PRIVATE cifer OpenMP::OpenMP_C)

    add_executable(mnist_ciphertext_size
        benchmarks/mnist/encryption/ciphertext_size_mnist.c)
    target_link_libraries(mnist_ciphertext_size
        PRIVATE cifer)

    add_executable(mnist_ciphertext_size_synthetic
        benchmarks/mnist/encryption/ciphertext_size_synthetic.c)
    target_link_libraries(mnist_ciphertext_size_synthetic
        PRIVATE cifer)
    add_executable(mnist_real_patch_visualization
        benchmarks/mnist/visualization/real_mnist_patch_visualization.c)
    target_link_libraries(mnist_real_patch_visualization
        PRIVATE cifer)

    add_executable(mnist_synthetic_ciphertext_visualization
        benchmarks/mnist/visualization/synthetic_ciphertext_visualization.c)
    target_link_libraries(mnist_synthetic_ciphertext_visualization
        PRIVATE cifer)

    add_executable(mnist_cpu_end_to_end_performance
        benchmarks/mnist/performance/cpu_end_to_end.c)
    target_link_libraries(mnist_cpu_end_to_end_performance
        PRIVATE cifer OpenMP::OpenMP_C)

    add_executable(mnist_hybrid_gpu_end_to_end_performance
        benchmarks/mnist/performance/hybrid_gpu_end_to_end.c)
    target_link_libraries(mnist_hybrid_gpu_end_to_end_performance
        PRIVATE cifer OpenMP::OpenMP_C CUDA::cudart)

endif()

add_custom_target(run_tests COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure DEPENDS cifer_test cifer_gpu_test VERBATIM)

add_custom_target(docs COMMAND doxygen WORKING_DIRECTORY .. VERBATIM)
