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
#define PATCHES_PER_IMAGE 676

#define NUM_IMAGES 600
#define BATCH_SIZE 32
#define MAX_TABLE_SIZE 2048
#define NUM_GPUS 4

int8_t filter[FILTER_SIZE][FILTER_SIZE] = {{1, 0, 1}, {1, 0, 1}, {1, 0, 1}};

// --- 基礎函數實作 ---
void filter_vec(cfe_vec* y) {
    int idx = 0;
    for (int i = 0; i < FILTER_SIZE; i++)
        for (int j = 0; j < FILTER_SIZE; j++)
            mpz_set_si(y->vec[idx++], filter[i][j]);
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

int main(void) {
    int active_gpus = benchmark_cuda_device_count(NUM_GPUS);

    cfe_ddh s; cfe_vec msk, y_vec; mpz_t fe_key; mpz_init(fe_key);
    load_ddh_params(&s, "ddh_params.bin");
    load_msk(&msk, "msk.bin");
    cfe_vec_init(&y_vec, 9);
    filter_vec(&y_vec);
    cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y_vec);

    double*** results = (double***)malloc(NUM_IMAGES * sizeof(double**));
    for (int i = 0; i < NUM_IMAGES; i++) {
        results[i] = (double**)malloc(OUT_ROWS * sizeof(double*));
        for (int r = 0; r < OUT_ROWS; r++) results[i][r] = (double*)calloc(OUT_COLS, sizeof(double));
    }

    FILE* in = fopen("omp_encrypted_mnist_serialized.bin", "rb");
    if (!in) { perror("Binary data missing"); return 1; }

    long* image_offsets = (long*)malloc(NUM_IMAGES * sizeof(long));
    fseek(in, 0, SEEK_END);
    long file_size = ftell(in);
    fseek(in, 0, SEEK_SET);
    unsigned char* file_buf = (unsigned char*)malloc(file_size);
    benchmark_read_exact(file_buf, 1, file_size, in, "encrypted MNIST data");
    fclose(in);

    long cur_pos = 0;
    for (int i = 0; i < NUM_IMAGES; i++) {
        image_offsets[i] = cur_pos;
        for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
            long plen;
            memcpy(&plen, file_buf + cur_pos, sizeof(long));
            cur_pos += (sizeof(long) + plen);
        }
    }

    printf("Starting STREAMING GPU Decryption (v4)...\n");
    double start_time = omp_get_wtime();

    int total_batches = (NUM_IMAGES + BATCH_SIZE - 1) / BATCH_SIZE;

    #pragma omp parallel for schedule(dynamic, 1) num_threads(active_gpus)
    for (int batch_idx = 0; batch_idx < total_batches; batch_idx++) {
        int tid = omp_get_thread_num();
        benchmark_cuda_set_device(tid % active_gpus);

        int start_img = batch_idx * BATCH_SIZE;
        int end_img = (start_img + BATCH_SIZE > NUM_IMAGES) ? NUM_IMAGES : start_img + BATCH_SIZE;
        int count = end_img - start_img;
        size_t total_patches = (size_t)count * PATCHES_PER_IMAGE;

        mpz_t *h_vals = (mpz_t*)malloc(sizeof(mpz_t) * total_patches);
        mpz_t *x_vals = (mpz_t*)malloc(sizeof(mpz_t) * total_patches);
        for(size_t i=0; i<total_patches; i++) { mpz_init(h_vals[i]); mpz_init(x_vals[i]); }

        mpz_t t_num, t_t1, t_denom, t_inv;
        mpz_inits(t_num, t_t1, t_denom, t_inv, NULL);

        for (int b = 0; b < count; b++) {
            long off = image_offsets[start_img + b];
            for (int p = 0; p < PATCHES_PER_IMAGE; p++) {
                long plen;
                memcpy(&plen, file_buf + off, sizeof(long));
                off += sizeof(long);

                FILE* ms = fmemopen(file_buf + off, plen, "rb");
                cfe_vec ct;
                ct.size = s.l + 1;
                ct.vec = (mpz_t*)malloc(ct.size * sizeof(mpz_t));
                for (size_t k = 0; k < ct.size; k++) { mpz_init(ct.vec[k]); mpz_inp_raw(ct.vec[k], ms); }
                fclose(ms);

                compute_patch_h_optimized(&s, fe_key, &ct, &y_vec, h_vals[b * PATCHES_PER_IMAGE + p], t_num, t_t1, t_denom, t_inv);

                for(size_t k=0; k<ct.size; k++) mpz_clear(ct.vec[k]);
                free(ct.vec);
                off += plen;
            }
        }
        mpz_clears(t_num, t_t1, t_denom, t_inv, NULL);

        dlog_bsgs_cuda_batch(x_vals, s.g, h_vals, s.p, MAX_TABLE_SIZE, total_patches);

        for (int b = 0; b < count; b++) {
            for (int r = 0; r < OUT_ROWS; r++) {
                for (int c = 0; c < OUT_COLS; c++) {
                    results[start_img + b][r][c] = mpz_get_d(x_vals[b * PATCHES_PER_IMAGE + (r * OUT_COLS + c)]);
                }
            }
        }

        for(size_t i=0; i<total_patches; i++) { mpz_clear(h_vals[i]); mpz_clear(x_vals[i]); }
        free(h_vals); free(x_vals);
    }

    double end_time = omp_get_wtime();
    printf("Success! Execution Time: %f seconds\n", end_time - start_time);

    FILE* csv = fopen("lenet_input_conv_output.csv", "w");
    for (int i = 0; i < NUM_IMAGES; i++) {
        fprintf(csv, "# image %d\n", i);
        for (int r = 0; r < OUT_ROWS; r++) {
            for (int c = 0; c < OUT_COLS; c++)
                fprintf(csv, "%.0f%s", results[i][r][c], (c == OUT_COLS-1) ? "\n" : ",");
            free(results[i][r]);
        }
        free(results[i]);
    }
    fclose(csv);

    free(results); free(image_offsets); free(file_buf);
    mpz_clear(fe_key); cfe_vec_frees(&y_vec, &msk, NULL);
    cfe_ddh_free(&s);

    return 0;
}
