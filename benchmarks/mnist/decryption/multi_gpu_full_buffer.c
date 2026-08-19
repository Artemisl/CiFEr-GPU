// OPT_Streaming_Multi_GPU_decrypt_v5_with_logging.c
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

// 宣告 CUDA 連結函式

#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS 26
#define OUT_COLS 26
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS)

// --- 參數設定 ---
#define TOTAL_IMAGES 60000
#define BATCH_SIZE 16
#define MAX_TABLE_SIZE 2048
#define NUM_GPUS 4
#define NUM_CPU_THREAD 32
#define LOG_INTERVAL 6000       // 每 6,000 張紀錄一次

int8_t filter[FILTER_SIZE][FILTER_SIZE] = {
    {1, 0, 1}, {1, 0, 1}, {1, 0, 1}
};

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

cfe_error load_ddh_params(cfe_ddh* s, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("Missing ddh_params.bin"); exit(1); }
    long l_val;
    benchmark_read_exact(&l_val, sizeof(long), 1, f, "DDH vector length");
    s->l = (size_t)l_val;
    mpz_inits(s->bound, s->g, s->p, s->q, NULL);
    mpz_inp_raw(s->bound, f); mpz_inp_raw(s->g, f);
    mpz_inp_raw(s->p, f); mpz_inp_raw(s->q, f);
    fclose(f);
    return CFE_ERR_NONE;
}

cfe_error load_msk(cfe_vec* msk, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("Missing msk.bin"); exit(1); }
    long msk_size;
    benchmark_read_exact(&msk_size, sizeof(long), 1, f, "MSK vector length");
    msk->size = (size_t)msk_size;
    msk->vec = malloc(msk->size * sizeof(mpz_t));
    for (size_t i = 0; i < msk->size; i++) {
        mpz_init(msk->vec[i]);
        mpz_inp_raw(msk->vec[i], f);
    }
    fclose(f);
    return CFE_ERR_NONE;
}

int main(void) {
    int active_gpus = benchmark_cuda_device_count(NUM_GPUS);

    cfe_ddh s; cfe_vec msk, y_vec; mpz_t fe_key; mpz_init(fe_key);
    load_ddh_params(&s, "ddh_params.bin");
    load_msk(&msk, "msk.bin");
    cfe_vec_init(&y_vec, 9);
    filter_vec(&y_vec);
    cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y_vec);

    FILE* in = fopen("omp_encrypted_mnist_serialized.bin", "rb");
    if (!in) { perror("Binary data missing"); return 1; }

    fseek(in, 0, SEEK_END);
    long file_size = ftell(in);
    rewind(in);
    unsigned char* file_buf = malloc(file_size);
    benchmark_read_exact(file_buf, 1, file_size, in, "encrypted MNIST data");
    fclose(in);

    long* image_offsets = malloc(TOTAL_IMAGES * sizeof(long));
    long current_ptr = 0;
    for (int i = 0; i < TOTAL_IMAGES; i++) {
        image_offsets[i] = current_ptr;
        for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
            long plen;
            memcpy(&plen, file_buf + current_ptr, sizeof(long));
            current_ptr += (sizeof(long) + plen);
        }
    }

    FILE* csv = fopen("lenet_input_conv_output.csv", "w");
    printf("Starting TURBO V5 Decryption (Images: %d, GPUs: %d, BATCH_SIZE: %d)\n", TOTAL_IMAGES, NUM_GPUS, BATCH_SIZE);

    double start_time = omp_get_wtime();
    double last_checkpoint_time = start_time;
    int global_finished_images = 0; // 用於追蹤總進度
    int total_batches = (TOTAL_IMAGES + BATCH_SIZE - 1) / BATCH_SIZE;

    #pragma omp parallel num_threads(NUM_CPU_THREAD)
    {
        int tid = omp_get_thread_num();
        int dev_id = tid % active_gpus;
        benchmark_cuda_set_device(dev_id);

        mpz_t *h_vals = malloc(sizeof(mpz_t) * BATCH_SIZE * PATCHES_PER_IMAGE);
        mpz_t *x_vals = malloc(sizeof(mpz_t) * BATCH_SIZE * PATCHES_PER_IMAGE);
        for(size_t i=0; i < BATCH_SIZE * PATCHES_PER_IMAGE; i++) {
            mpz_init(h_vals[i]); mpz_init(x_vals[i]);
        }
        mpz_t tmp_num, tmp_t1, tmp_denom, tmp_denom_inv;
        mpz_inits(tmp_num, tmp_t1, tmp_denom, tmp_denom_inv, NULL);

        #pragma omp for schedule(dynamic, 1)
        for (int batch_idx = 0; batch_idx < total_batches; batch_idx++) {
            int start_img = batch_idx * BATCH_SIZE;
            int current_count = (start_img + BATCH_SIZE > TOTAL_IMAGES) ? (TOTAL_IMAGES - start_img) : BATCH_SIZE;

            for (int b = 0; b < current_count; b++) {
                long base_off = image_offsets[start_img + b];
                for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
                    long plen;
                    memcpy(&plen, file_buf + base_off, sizeof(long));
                    FILE* ms = fmemopen(file_buf + base_off + sizeof(long), plen, "rb");
                    cfe_vec ct;
                    ct.size = s.l + 1;
                    ct.vec = malloc(ct.size * sizeof(mpz_t));
                    for (size_t k = 0; k < ct.size; k++) {
                        mpz_init(ct.vec[k]);
                        mpz_inp_raw(ct.vec[k], ms);
                    }
                    fclose(ms);
                    compute_patch_h_optimized(&s, fe_key, &ct, &y_vec, h_vals[b * PATCHES_PER_IMAGE + p],
                                             tmp_num, tmp_t1, tmp_denom, tmp_denom_inv);
                    for(size_t k=0; k<ct.size; k++) mpz_clear(ct.vec[k]);
                    free(ct.vec);
                    base_off += (sizeof(long) + plen);
                }
            }

            dlog_bsgs_cuda_batch(x_vals, s.g, h_vals, s.p, MAX_TABLE_SIZE, current_count * PATCHES_PER_IMAGE);

            #pragma omp critical(CSV_WRITE)
            {
                for (int b = 0; b < current_count; b++) {
                    fprintf(csv, "# image %d\n", start_img + b);
                    for (int r = 0; r < OUT_ROWS; r++) {
                        for (int c = 0; c < OUT_COLS; c++) {
                            double val = mpz_get_d(x_vals[b * PATCHES_PER_IMAGE + (r * OUT_COLS + c)]);
                            fprintf(csv, "%.0f%s", val, (c == OUT_COLS - 1) ? "\n" : ",");
                        }
                    }
                }
            }

            // --- 定時效能紀錄邏輯 ---
            int current_total;
            #pragma omp atomic capture
            {
                global_finished_images += current_count;
                current_total = global_finished_images;
            }

            if (current_total >= LOG_INTERVAL && (current_total % LOG_INTERVAL < BATCH_SIZE)) {
                #pragma omp critical(TIME_LOGGING)
                {
                    static int next_milestone = LOG_INTERVAL;
                    if (current_total >= next_milestone) {
                        double now = omp_get_wtime();
                        double segment_duration = now - last_checkpoint_time;
                        double total_elapsed = now - start_time;

                        printf("[Checkpoint] Processed: %d imgs | Seg Time: %.3f s | Seg Throughput: %.2f imgs/s | Total: %.2f s\n",
                                next_milestone, segment_duration, (double)LOG_INTERVAL / segment_duration, total_elapsed);

                        last_checkpoint_time = now;
                        next_milestone += LOG_INTERVAL;
                    }
                }
            }
        }

        for(size_t i=0; i < BATCH_SIZE * PATCHES_PER_IMAGE; i++) {
            mpz_clear(h_vals[i]); mpz_clear(x_vals[i]);
        }
        free(h_vals); free(x_vals);
        mpz_clears(tmp_num, tmp_t1, tmp_denom, tmp_denom_inv, NULL);
    }

    double total_time = omp_get_wtime() - start_time;
    printf("\nSuccess! TURBO Total Execution Time: %.3f seconds\n", total_time);
    printf("Final Average Throughput: %.2f images/second\n", (double)TOTAL_IMAGES / total_time);

    fclose(csv); free(file_buf); free(image_offsets);
    mpz_clear(fe_key); cfe_vec_frees(&y_vec, &msk, NULL);
    cfe_ddh_free(&s);
    return 0;
}
