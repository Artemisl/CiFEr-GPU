// Hash Table
// CUDA standard include
#include <cuda_runtime.h>
#include <cuda/std/functional>   // cuco
#include <cuco/static_map.cuh>   // hash table
#include <thrust/device_vector.h>
#include <thrust/sequence.h>

// GMP
#include <cuda.h>
#include <gmp.h>

// CGBN
#include "cgbn/cgbn.h"

// standard C include
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <limits>
#include <cmath>
#include <functional>

#include "cifer/internal/dlog_bsgs_cuda.h"

#define TPI 32   // 8    // for 1024 bit set 32
///// #define BITS 512   // < modul length <1024
#define BITS 1024
// for hash table
#define ACTUAL_HASH_BITS 128
#define ACTUAL_LIMB_COUNT (ACTUAL_HASH_BITS / 32)

// cuCollections Header
#include <cuco/pair.cuh>
#include <cuco/utility/cuda_thread_scope.cuh>
#include <cuco/probing_scheme.cuh>
#include <cuco/hash_functions.cuh>
#include <cuco/utility/allocator.hpp>
#include <cuco/storage.cuh>
#include <cuco/utility/error.hpp>

//#define DEBUG_PRINT

//--- check debug hash table
typedef struct {
    uint32_t original_j;
    uint32_t found_j;
    int status;
} hash_check_result_t;
//----check debug hash table

typedef struct {
    cgbn_mem_t<BITS> value;
    uint32_t j;
} baby_entry_t;

typedef struct {
    int i, j;
    int found;
} result_t;

typedef cgbn_context_t<TPI>          context_t;
typedef cgbn_env_t<context_t, BITS> env_t;

//----------------------------------------------------------------------------------------Hash Table define
using Hash_Key = uint64_t;
using Hash_Value = uint32_t;

// <--- [modify] Define Sentinel，avoid to valid slot conflict in hash table
constexpr Hash_Key SENTINEL_EMPTY = std::numeric_limits<uint64_t>::max();
constexpr Hash_Key SENTINEL_ERASED = 0ULL;

struct CGBNHash {
    // 1:  cgbn_mem_t<BITS> ->  uint64_t hash value
    __attribute__((device)) uint64_t operator()(cgbn_mem_t<BITS> const& val) const noexcept {
        uint64_t low_64 = static_cast<uint64_t>(val._limbs[0]);
        if ((BITS / 32) >= 2) {
            low_64 |= (static_cast<uint64_t>(val._limbs[1]) << 32);
        }

        // <--- [modify]  Sentinel Key conflict
        // if 0 or MAX , shift it. Make sure Hash Table work.
        if (low_64 == SENTINEL_ERASED) return 1ULL;
        if (low_64 == SENTINEL_EMPTY) return SENTINEL_EMPTY - 1ULL;

        return low_64;
    }

    // 2: For   cuco::linear_probing<1, CGBNHash>
    __attribute__((device)) uint64_t operator()(Hash_Key const& val) const noexcept {
        return val;
    }
};

struct CGBNKeyEqual {
    __attribute__((device)) bool operator()(cgbn_mem_t<BITS> const& lhs, cgbn_mem_t<BITS> const& rhs) const noexcept {
        for (int i = 0; i < BITS / 32; ++i) {
            if (lhs._limbs[i] != rhs._limbs[i]) {
                return false;
            }
        }
        return true;
    }
};

using CGBNStaticMap = cuco::static_map<
    Hash_Key,
    Hash_Value,
    cuco::extent<std::size_t>,
    cuda::std::thread_scope_device,
    cuda::std::equal_to<Hash_Key>,
    cuco::linear_probing<1, CGBNHash>,
    cuco::cuda_allocator<cuco::pair<Hash_Key, Hash_Value>>,
    cuco::storage<1>
>;

//-- debug hash table
__global__ void check_hash_table_kernel(
    cgbn_error_report_t* report,
    baby_entry_t* baby_table,
    uint32_t baby_size,
    CGBNStaticMap::ref_type<cuco::op::find_tag> find_map_ref,
    hash_check_result_t* check_results_d
) {
    uint32_t instance = (blockIdx.x * blockDim.x + threadIdx.x) / TPI;
    if (instance >= baby_size) return;

    // CGBN initial
    // context_t bn_context(cgbn_report_monitor, report, instance); // check  context

    uint32_t original_j = baby_table[instance].j;

    // <--- [modify] only Leader Thread : responsible for look up and write result.
    if ((threadIdx.x % TPI) == 0) {
        // Read Global Memory to calculate Hash,   in here no need CGBN
        uint64_t hash_to_find = CGBNHash{}(baby_table[instance].value);

        auto find_res = find_map_ref.find(hash_to_find);

        if (find_res != find_map_ref.end()) {
            Hash_Value found_j = find_res->second;

            // simple limb compare,  no need CGBN environment for save resoure
            bool is_equal = true;
            for(int k=0; k<BITS/32; ++k) {
                if(baby_table[instance].value._limbs[k] != baby_table[found_j].value._limbs[k]) {
                    is_equal = false;
                    break;
                }
            }

            if (is_equal) {
                check_results_d[instance].status = 0;
            } else {
                check_results_d[instance].status = 2; // Collision
                check_results_d[instance].original_j = original_j;
                check_results_d[instance].found_j = found_j;
            }
        } else {
            check_results_d[instance].status = 1; // Not found
            check_results_d[instance].original_j = original_j;
            check_results_d[instance].found_j = (uint32_t)-1;
        }
    }
}

//--------------------------------------------------------------------------------------Hash Table define
__global__ void baby_step_kernel_batch(
    cgbn_error_report_t* report,
    cgbn_mem_t<BITS>* g, cgbn_mem_t<BITS>* p,
    baby_entry_t* baby_table,
    uint32_t baby_size,
    CGBNStaticMap::ref_type<cuco::op::insert_tag> insert_map_ref
) {
    uint32_t instance = (blockIdx.x * blockDim.x + threadIdx.x) / TPI;
    if (instance >= baby_size) return;

    context_t bn_context(cgbn_report_monitor, report, instance);
    env_t bn_env(bn_context);

    env_t::cgbn_t g_bn, p_bn, res, exp;
    cgbn_load(bn_env, g_bn, g);
    cgbn_load(bn_env, p_bn, p);

    cgbn_set_ui32(bn_env, exp, instance);
    cgbn_modular_power(bn_env, res, g_bn, exp, p_bn);

    cgbn_store(bn_env, &baby_table[instance].value, res);
    __syncwarp();

    // <--- [Modify] only Leader Thread responsible for insert, avoid TPI compete
    if ((threadIdx.x % TPI) == 0) {
        baby_table[instance].j = instance;
        // CGBNHash read from Global Memory, no need Warp Shuffle's data
        uint64_t hash_of_cgbn_value = CGBNHash{}(baby_table[instance].value);
        insert_map_ref.insert(cuco::pair{ hash_of_cgbn_value, instance });
    }
}

// <--- Giant Step Hash Version
__global__ void giant_step_kernel_batch(
    cgbn_error_report_t* report,
    baby_entry_t* baby_table,
    cgbn_mem_t<BITS>* gm_inv_H2D,
    cgbn_mem_t<BITS>* p_H2D,
    cgbn_mem_t<BITS>* h_array,
    cgbn_mem_t<BITS>* exp_table,
    cgbn_mem_t<BITS>* cur_array,
    uint32_t baby_size,
    uint32_t giant_size,
    result_t* result_array,
    size_t batch_size,
    CGBNStaticMap::ref_type<cuco::op::find_tag> find_map_ref
) {
    uint32_t instance = (blockIdx.x * blockDim.x + threadIdx.x) / TPI;
    if (instance >= batch_size) return;

    context_t bn_context(cgbn_report_monitor, report, instance);
    env_t bn_env(bn_context);

    env_t::cgbn_t gm_inv, p, h, exp, gamma, cur;
    cgbn_load(bn_env, gm_inv, gm_inv_H2D);
    cgbn_load(bn_env, p, p_H2D);
    cgbn_load(bn_env, h, &h_array[instance]);

    // for marking instance find result or not
    int my_found_i = -1;
    int my_found_j = -1;

    for (uint32_t i = 0; i < giant_size; ++i) {
        cgbn_load(bn_env, exp, &exp_table[i]);
        cgbn_modular_power(bn_env, gamma, gm_inv, exp, p);
        cgbn_mul(bn_env, cur, h, gamma);
        cgbn_rem(bn_env, cur, cur, p);

        // <--- [modify] calculate hash value the same with Baby Step
        //  Register's cur  store to  Local Memory
        //  using CGBNHash ( cgbn_mem_t format)
        cgbn_store(bn_env, &cur_array[instance], cur);
        __syncwarp();

        uint32_t potential_j = (uint32_t)-1;
        int found_in_map = 0;

        // <--- [modify] Leader Thread responsible for look up table
        if ((threadIdx.x % TPI) == 0) {
            uint64_t current_hash = CGBNHash{}(cur_array[instance]);
            auto find_res = find_map_ref.find(current_hash);

            if (find_res != find_map_ref.end()) {
                potential_j = find_res->second;
                found_in_map = 1;
            }
        }

        // <--- Broadcast the lookup table result to all threads within the same instance.
        // Note: TPI=8; ensure the shfl mask is correct. Here, 0xffffffff is used, assuming the warp is functioning normally.
        //
	// calculate leader lane
        // Here, we only broadcast within the same warp because TPI <= 32.
        // The `srcLane` in `__shfl_sync` is the absolute index (0–31) within the warp.
        // threadIdx.x % 32 is laneId
        int lane_id = threadIdx.x % 32;
        int src_lane = (lane_id / TPI) * TPI; // find the leader in warp of lane

        potential_j = __shfl_sync(0xffffffff, potential_j, src_lane);
        found_in_map = __shfl_sync(0xffffffff, found_in_map, src_lane);

        // <--- Varify：if Hash table hit, it must be check original all digits  ( solve Hash table collosion)
        if (found_in_map) {
            env_t::cgbn_t baby_val;
            // all threads cooporate read big number
            cgbn_load(bn_env, baby_val, &baby_table[potential_j].value);

            // all threads cooporate compare
            if (cgbn_equals(bn_env, cur, baby_val)) {
                my_found_i = i;
                my_found_j = potential_j;
                break; // Find ! jump out Giant Step loop
            }
            // If `equals` returns `false`, it indicates a hash collision but distinct values, so the process continues to search for the next "Giant Step."
        }
    }

    // write back
    if (my_found_i != -1) {
        if ((threadIdx.x % TPI) == 0) {
            result_array[instance].i = my_found_i;
            result_array[instance].j = my_found_j;
            result_array[instance].found = 1;
        }
    }
}

// GMP <-> CGBN
static void mpz_to_cgbn(const mpz_t z, cgbn_mem_t<BITS>* dst) {
    size_t words;
    mpz_export(dst->_limbs, &words, -1, sizeof(uint32_t), 0, 0, z);
    while (words < (BITS / 32))
        dst->_limbs[words++] = 0;
}

// host ：patch dlog, Each image
int dlog_bsgs_cuda_batch(mpz_t *x_array, const mpz_t g, const mpz_t *h_array,
                          const mpz_t p, size_t max_steps, size_t batch_size) {

    #ifdef DEBUG_PRINT
        printf("start GPU dlog_bsgs_cuda_batch decryption...\n");
    #endif
    mpz_t gm, gm_inv, cur;
    mpz_inits(gm, gm_inv, cur, NULL);
    size_t m = max_steps;
    #ifdef DEBUG_PRINT
        printf(" m=max_steps = %zu\n",max_steps);
    #endif

    mpz_set_ui(cur, m);
    mpz_powm(gm, g, cur, p);
    mpz_invert(gm_inv, gm, p);

//-----------------------------------------------------------------------------------
    // <--- Ensure the Sentinel is passed in correctly.
 #ifdef DEBUG_PRINT
    printf(" Sentinel Empty: %lu, Sentinel Erased: %lu\n", SENTINEL_EMPTY, SENTINEL_ERASED);
 #endif
    float const load_factor = 0.60f;
    std::size_t const map_capacity = static_cast<std::size_t>(std::ceil(m / load_factor));
 #ifdef DEBUG_PRINT
    printf("  Static map capacity: %zu slots (for %zu baby entries, load factor %.2f)\n", map_capacity, m, load_factor);
 #endif

    cuco::storage<1> map_storage;
    cuco::cuda_allocator<cuco::pair<Hash_Key, Hash_Value>> map_allocator;
    cudaStream_t default_stream = 0;

    CGBNStaticMap baby_hash_map(
        cuco::extent<std::size_t>(map_capacity),
        cuco::empty_key{ SENTINEL_EMPTY },
        cuco::empty_value{ std::numeric_limits<uint32_t>::max() },
        cuco::erased_key{ SENTINEL_ERASED },
        cuda::std::equal_to<Hash_Key>{},
        cuco::linear_probing<1, CGBNHash>{},
        cuco::cuda_thread_scope<cuda::std::thread_scope_device>{},
        map_storage,
        map_allocator,
        cuda::stream_ref(default_stream)
    );

    auto insert_map_ref = baby_hash_map.ref(cuco::insert);
    auto find_map_ref = baby_hash_map.ref(cuco::find);

//-------------------------------------------------------------------------------------

    cgbn_mem_t<BITS>* exp_table = (cgbn_mem_t<BITS>*)calloc(m, sizeof(cgbn_mem_t<BITS>));
    for (uint32_t i = 0; i < m; ++i) {
        mpz_t exp_mpz;
        mpz_init_set_ui(exp_mpz, i);
        mpz_to_cgbn(exp_mpz, &exp_table[i]);
        mpz_clear(exp_mpz);
    }

    cgbn_mem_t<BITS> host_g, host_p, host_gm_inv;
    mpz_to_cgbn(g, &host_g);
    mpz_to_cgbn(p, &host_p);
    mpz_to_cgbn(gm_inv, &host_gm_inv);

    cgbn_mem_t<BITS> *gpu_g, *gpu_p, *gpu_gm_inv;
    cgbn_mem_t<BITS> *gpu_h_array, *gpu_exp_table, *gpu_cur_array;
    baby_entry_t *gpu_baby_table;
    cgbn_error_report_t* report;

    cudaMalloc((void**)&gpu_g, sizeof(cgbn_mem_t<BITS>));
    cudaMalloc((void**)&gpu_p, sizeof(cgbn_mem_t<BITS>));
    cudaMalloc((void**)&gpu_gm_inv, sizeof(cgbn_mem_t<BITS>));
    cudaMalloc((void**)&gpu_baby_table, sizeof(baby_entry_t) * (m + 1));
    cudaMalloc((void**)&gpu_exp_table, sizeof(cgbn_mem_t<BITS>) * (m + 1));
    cudaMalloc((void**)&gpu_h_array, sizeof(cgbn_mem_t<BITS>) * batch_size);
    cudaMalloc((void**)&gpu_cur_array, sizeof(cgbn_mem_t<BITS>) * batch_size);
    cgbn_error_report_alloc(&report);

    cudaMemcpy(gpu_g, &host_g, sizeof(cgbn_mem_t<BITS>), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_p, &host_p, sizeof(cgbn_mem_t<BITS>), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_gm_inv, &host_gm_inv, sizeof(cgbn_mem_t<BITS>), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_exp_table, exp_table, sizeof(cgbn_mem_t<BITS>) * m, cudaMemcpyHostToDevice);

    cgbn_mem_t<BITS>* host_h_array = (cgbn_mem_t<BITS>*)calloc(batch_size, sizeof(cgbn_mem_t<BITS>));
    for (size_t i = 0; i < batch_size; ++i)
        mpz_to_cgbn(h_array[i], &host_h_array[i]);
    cudaMemcpy(gpu_h_array, host_h_array, sizeof(cgbn_mem_t<BITS>) * batch_size, cudaMemcpyHostToDevice);

    result_t* host_result_array = (result_t*)calloc(batch_size, sizeof(result_t));
    result_t* gpu_result_array;
    cudaMalloc((void**)&gpu_result_array, sizeof(result_t) * batch_size);
    cudaMemset(gpu_result_array, 0, sizeof(result_t) * batch_size);

    #ifdef DEBUG_PRINT
        printf("start GPU kernel Baby step ...\n");
    #endif

    int block_size_baby = TPI * 4;
    int grid_size_baby = ((m * TPI) + block_size_baby - 1) / block_size_baby;

    baby_step_kernel_batch <<<grid_size_baby, block_size_baby>>> (
        report,
        gpu_g,
        gpu_p,
        gpu_baby_table,
        m,
        insert_map_ref
    );

    cudaDeviceSynchronize();
    #ifdef DEBUG_PRINT
        printf("Finish GPU kernel Baby step ...\n");
    #endif

//------------------------ Debug Output --------------------------
//
//-------------------------------- Hash Table Check ------------------------------------
#ifdef DEBUG_PRINT
    printf("\n--- Checking Hash Table Contents ---\n");

    hash_check_result_t* host_check_results = (hash_check_result_t*)malloc(sizeof(hash_check_result_t) * m);
    hash_check_result_t* gpu_check_results;
    cudaMalloc((void**)&gpu_check_results, sizeof(hash_check_result_t) * m);
    cudaMemset(gpu_check_results, 0, sizeof(hash_check_result_t) * m);

    check_hash_table_kernel <<<grid_size_baby, block_size_baby >>> (
        report, gpu_baby_table, m, find_map_ref, gpu_check_results
    );
    cudaDeviceSynchronize();

    cudaMemcpy(host_check_results, gpu_check_results, sizeof(hash_check_result_t) * m, cudaMemcpyDeviceToHost);
    cudaError_t err_check = cudaGetLastError();
    if (err_check != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy (check_results) failed: %s\n", cudaGetErrorString(err_check));
    } else {
        uint32_t not_found_count = 0;
        uint32_t conflict_count = 0;
        for (uint32_t i = 0; i < m; ++i) {
            if (host_check_results[i].status == 1) {
                not_found_count++;
                if (not_found_count < 5) {
                    printf("Warning: Baby table entry %u (j=%u) not found in hash table.\n",
                           i, host_check_results[i].original_j);
                }
            } else if (host_check_results[i].status == 2) {
                conflict_count++;
                if (conflict_count < 5) {
                    printf("Warning: Baby table entry %u (j=%u) caused hash collision, found j=%u, mismatch.\n",
                           i, host_check_results[i].original_j, host_check_results[i].found_j);
                }
            }
        }
        if (not_found_count == 0 && conflict_count == 0) {
            printf("Hash table integrity check PASSED! All %u entries found.\n", m);
        } else {
            printf("Hash table integrity check FAILED: %u not found, %u collisions.\n",
                   not_found_count, conflict_count);
        }
    }
    free(host_check_results);
    cudaFree(gpu_check_results);
    printf("--- End of Hash Table Check ---\n\n");
#endif

// ======================== Giant step ========================
    #ifdef DEBUG_PRINT
        printf("start GPU kernel Giant step ...\n");
    #endif

    int block_size_giant = TPI * 4;
    int grid_size_giant = ((batch_size * TPI) + block_size_giant - 1) / block_size_giant;

    giant_step_kernel_batch <<<grid_size_giant, block_size_giant>>> (
        report, gpu_baby_table,
        gpu_gm_inv,
        gpu_p,
        gpu_h_array,
        gpu_exp_table,
        gpu_cur_array,
        m,
        m,
        gpu_result_array,
        batch_size,
        find_map_ref    // <---  find_map_ref
    );

    cudaDeviceSynchronize();
    #ifdef DEBUG_PRINT
        printf("Finish GPU kernel Giant step ...\n");
    #endif

    cudaMemcpy(host_result_array, gpu_result_array, sizeof(result_t) * batch_size, cudaMemcpyDeviceToHost);

    size_t found_count=0;
    for (size_t idx = 0; idx < batch_size; ++idx) {
        int found = host_result_array[idx].found;
        if (found) {
            mpz_t i_mpz, j_mpz, x_mpz, m_mpz;
            mpz_inits(i_mpz, j_mpz, x_mpz, m_mpz, NULL);
            mpz_set_ui(i_mpz, host_result_array[idx].i);
            mpz_set_ui(j_mpz, host_result_array[idx].j);
            mpz_set_ui(m_mpz, m);
            mpz_mul(x_mpz, i_mpz, m_mpz);
            mpz_add(x_mpz, x_mpz, j_mpz);
            mpz_set(x_array[idx], x_mpz);
            mpz_clears(i_mpz, j_mpz, x_mpz, m_mpz, NULL);
            found_count++;
        } else {
            mpz_set_si(x_array[idx], -1);
        }
    }
#ifdef DEBUG_PRINT
    printf("====\n");
    printf("found BSGS solution %zu / %zu\n",found_count, batch_size);
    printf("====\n");
#endif
    free(host_h_array);
    free(host_result_array);
    free(exp_table);
    cudaFree(gpu_g); cudaFree(gpu_p); cudaFree(gpu_gm_inv); cudaFree(gpu_baby_table);
    cudaFree(gpu_exp_table); cudaFree(gpu_h_array); cudaFree(gpu_cur_array);
    cudaFree(gpu_result_array);
    cgbn_error_report_free(report);
    mpz_clears(gm, gm_inv, cur, NULL);

    return 0;
}
