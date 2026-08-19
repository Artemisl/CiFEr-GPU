// each chunk img write result to csv for release memory
#include <stdio.h>
#include "../common/benchmark_io.h"
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <string.h>
#include <omp.h>
#include <cuda_runtime.h>
#include "../common/benchmark_cuda.h"
#include "cifer/innerprod/simple/ddh.h"
#include "cifer/internal/dlog_bsgs_cuda.h"


#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS 26
#define OUT_COLS 26
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS)

// --- 針對 60000 張優化的參數 ---
#define TOTAL_IMAGES 6000
#define CHUNK_SIZE 600          // Process 600 images per chunk (10 chunks for 6000 images)
#define BATCH_SIZE 16            // 前面測試 16 為最優效能點
#define MAX_TABLE_SIZE 2048
#define NUM_GPUS 4
#define NUM_CPU_CORES 32

int8_t filter[FILTER_SIZE][FILTER_SIZE] = {{1, 0, 1}, {1, 0, 1}, {1, 0, 1}};

void filter_vec(cfe_vec* y) {
    int idx = 0;
    for (int i = 0; i < FILTER_SIZE; i++)
        for (int j = 0; j < FILTER_SIZE; j++)
            mpz_set_si(y->vec[idx++], filter[i][j]);
}

void compute_patch_h_optimized(cfe_ddh* s, mpz_t key, cfe_vec* ct, cfe_vec* y, mpz_t h_out,
                               mpz_t num, mpz_t t1, mpz_t denom, mpz_t denom_inv) {
    mpz_set_ui(num, 1);
    for (size_t i = 1; i < ct->size; i++) {
        mpz_powm(t1, ct->vec[i], y->vec[i - 1], s->p);
        mpz_mul(num, num, t1);
        mpz_mod(num, num, s->p);
    }
    mpz_powm(denom, ct->vec[0], key, s->p);
    if (mpz_invert(denom_inv, denom, s->p)) {
        mpz_mul(h_out, denom_inv, num);
        mpz_mod(h_out, h_out, s->p);
    }
}

// 沿用 load 函數
cfe_error load_ddh_params(cfe_ddh* s, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("Missing ddh_params.bin"); exit(1); }
    long l_val; benchmark_read_exact(&l_val, sizeof(long), 1, f, "DDH vector length");
    s->l = (size_t)l_val;
    mpz_inits(s->bound, s->g, s->p, s->q, NULL);
    mpz_inp_raw(s->bound, f); mpz_inp_raw(s->g, f);
    mpz_inp_raw(s->p, f); mpz_inp_raw(s->q, f);
    fclose(f); return CFE_ERR_NONE;
}

cfe_error load_msk(cfe_vec* msk, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("Missing msk.bin"); exit(1); }
    long msk_size; benchmark_read_exact(&msk_size, sizeof(long), 1, f, "MSK vector length");
    msk->size = (size_t)msk_size;
    msk->vec = malloc(msk->size * sizeof(mpz_t));
    for (size_t i = 0; i < msk->size; i++) { mpz_init(msk->vec[i]); mpz_inp_raw(msk->vec[i], f); }
    fclose(f); return CFE_ERR_NONE;
}

int main(void) {
    int active_gpus = benchmark_cuda_device_count(NUM_GPUS);

    cfe_ddh s; cfe_vec msk, y_vec; mpz_t fe_key; mpz_init(fe_key);
    load_ddh_params(&s, "ddh_params.bin"); load_msk(&msk, "msk.bin");
    cfe_vec_init(&y_vec, 9); filter_vec(&y_vec);
    cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y_vec);

    FILE* in = fopen("omp_encrypted_mnist_serialized.bin", "rb");
    if (!in) { perror("Data missing"); return 1; }
    FILE* csv = fopen("lenet_input_conv_output.csv", "w");

    printf("Starting chunked decryption (Images: %d, Chunk: %d, Batch: %d)...\n", TOTAL_IMAGES, CHUNK_SIZE, BATCH_SIZE);
    double start_time = omp_get_wtime();

    // 分段處理：避免一次讀入 60,000 張導致 OOM
    for (int chunk_start = 0; chunk_start < TOTAL_IMAGES; chunk_start += CHUNK_SIZE) {
        int current_chunk_imgs = (chunk_start + CHUNK_SIZE > TOTAL_IMAGES) ? (TOTAL_IMAGES - chunk_start) : CHUNK_SIZE;

        // 1. 僅讀取當前 Chunk 的資料
        long chunk_data_size = 0;
        long start_pos = ftell(in);
        for (int i = 0; i < current_chunk_imgs * PATCHES_PER_IMAGE; i++) {
            long plen; benchmark_read_exact(&plen, sizeof(long), 1, in, "encrypted patch length");
            chunk_data_size += (sizeof(long) + plen);
            fseek(in, plen, SEEK_CUR);
        }
        fseek(in, start_pos, SEEK_SET);

        unsigned char* chunk_buf = malloc(chunk_data_size);
        benchmark_read_exact(chunk_buf, 1, chunk_data_size, in, "encrypted MNIST chunk");

        long* chunk_offsets = malloc(current_chunk_imgs * sizeof(long));
        long cur_ptr = 0;
        for (int i = 0; i < current_chunk_imgs; i++) {
            chunk_offsets[i] = cur_ptr;
            for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
                long plen; memcpy(&plen, chunk_buf + cur_ptr, sizeof(long));
                cur_ptr += (sizeof(long) + plen);
            }
        }

        // 2. 多 GPU 並行運算當前 Chunk
        int total_batches = (current_chunk_imgs + BATCH_SIZE - 1) / BATCH_SIZE;

        #pragma omp parallel num_threads(NUM_CPU_CORES)
        {
            int tid = omp_get_thread_num();
            benchmark_cuda_set_device(tid % active_gpus);

            mpz_t *h_vals = malloc(sizeof(mpz_t) * BATCH_SIZE * PATCHES_PER_IMAGE);
            mpz_t *x_vals = malloc(sizeof(mpz_t) * BATCH_SIZE * PATCHES_PER_IMAGE);
            for(size_t i=0; i < BATCH_SIZE * PATCHES_PER_IMAGE; i++) { mpz_init(h_vals[i]); mpz_init(x_vals[i]); }
            mpz_t t_num, t_t1, t_denom, t_inv; mpz_inits(t_num, t_t1, t_denom, t_inv, NULL);

            #pragma omp for schedule(dynamic, 1)
            for (int batch_idx = 0; batch_idx < total_batches; batch_idx++) {
                int b_start_img = batch_idx * BATCH_SIZE;
                int b_count = (b_start_img + BATCH_SIZE > current_chunk_imgs) ? (current_chunk_imgs - b_start_img) : BATCH_SIZE;

                for (int b = 0; b < b_count; b++) {
                    long base_off = chunk_offsets[b_start_img + b];
                    for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
                        long plen; memcpy(&plen, chunk_buf + base_off, sizeof(long));
                        FILE* ms = fmemopen(chunk_buf + base_off + sizeof(long), plen, "rb");

                        cfe_vec ct; ct.size = s.l + 1;
                        ct.vec = malloc(ct.size * sizeof(mpz_t));
                        for (size_t k = 0; k < ct.size; k++) { mpz_init(ct.vec[k]); mpz_inp_raw(ct.vec[k], ms); }
                        fclose(ms);

                        compute_patch_h_optimized(&s, fe_key, &ct, &y_vec, h_vals[b * PATCHES_PER_IMAGE + p], t_num, t_t1, t_denom, t_inv);

                        for(size_t k=0; k<ct.size; k++) mpz_clear(ct.vec[k]);
                        free(ct.vec); base_off += (sizeof(long) + plen);
                    }
                }

                dlog_bsgs_cuda_batch(x_vals, s.g, h_vals, s.p, MAX_TABLE_SIZE, b_count * PATCHES_PER_IMAGE);

                #pragma omp critical(CSV_WRITE)
                {
                    for (int b = 0; b < b_count; b++) {
                        fprintf(csv, "# image %d\n", chunk_start + b_start_img + b);
                        for (int r = 0; r < OUT_ROWS; r++) {
                            for (int c = 0; c < OUT_COLS; c++) {
                                double val = mpz_get_d(x_vals[b * PATCHES_PER_IMAGE + (r * OUT_COLS + c)]);
                                fprintf(csv, "%.0f%s", val, (c == OUT_COLS - 1) ? "\n" : ",");
                            }
                        }
                    }
                }
            }
            for(size_t i=0; i < BATCH_SIZE * PATCHES_PER_IMAGE; i++) { mpz_clear(h_vals[i]); mpz_clear(x_vals[i]); }
            free(h_vals); free(x_vals); mpz_clears(t_num, t_t1, t_denom, t_inv, NULL);
        }
        printf("Chunk %d-%d done.\n", chunk_start, chunk_start + current_chunk_imgs);
        free(chunk_buf); free(chunk_offsets);
    }

    printf("\nSuccess! 60k Total Time: %f seconds\n", omp_get_wtime() - start_time);
    fclose(csv); fclose(in);
    mpz_clear(fe_key); cfe_vec_frees(&y_vec, &msk, NULL); cfe_ddh_free(&s);
    return 0;
}
