#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <omp.h>
#include <string.h>
#include "cifer/innerprod/simple/ddh.h"

#include "cifer/internal/dlog_bsgs_cuda.h"

#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS 26
#define OUT_COLS 26
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS) // 676
#define TOTAL_IMAGES 60
#define MAX_TABLE_SIZE 2048
#define NUM_CPU_THREAD 32 // 配合你的 32 執行緒設定

int8_t filter[FILTER_SIZE][FILTER_SIZE] = {
    {1, 0, 1}, {1, 0, 1}, {1, 0, 1}
};

void filter_vec(cfe_vec* y) {
    int idx = 0;
    for (int i = 0; i < FILTER_SIZE; i++)
        for (int j = 0; j < FILTER_SIZE; j++)
            mpz_set_si(y->vec[idx++], filter[i][j]);
}

void extract_patch_to_vec(cfe_vec* x, uint8_t img[IMG_ROWS][IMG_COLS], int row, int col) {
    int idx = 0;
    for (int i = 0; i < FILTER_SIZE; i++) {
        for (int j = 0; j < FILTER_SIZE; j++) {
            mpz_set_ui(x->vec[idx++], img[row + i][col + j]);
        }
    }
}

// 你的高度優化大數運算預處理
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

static long expected_patch_value(
    uint8_t image[IMG_ROWS][IMG_COLS],
    int row,
    int column
) {
    long result = 0;

    for (int i = 0; i < FILTER_SIZE; i++) {
        for (int j = 0; j < FILTER_SIZE; j++) {
            result +=
                (long)filter[i][j]
                * image[row + i][column + j];
        }
    }

    return result;
}

static uint32_t read_be_u32(const uint8_t *buffer) {
    return ((uint32_t)buffer[0] << 24)
        | ((uint32_t)buffer[1] << 16)
        | ((uint32_t)buffer[2] << 8)
        | (uint32_t)buffer[3];
}

static int load_first_mnist_image(
    const char *filename,
    uint8_t image[IMG_ROWS][IMG_COLS]
) {
    FILE *file = fopen(filename, "rb");

    if (!file) {
        perror("Cannot open MNIST image file");
        return -1;
    }

    uint8_t header[16];

    if (fread(header, 1, sizeof header, file) != sizeof header) {
        fprintf(stderr, "Failed to read the MNIST image header.\n");
        fclose(file);
        return -1;
    }

    uint32_t magic = read_be_u32(header);
    uint32_t image_count = read_be_u32(header + 4);
    uint32_t rows = read_be_u32(header + 8);
    uint32_t columns = read_be_u32(header + 12);

    if (magic != 2051
        || image_count == 0
        || rows != IMG_ROWS
        || columns != IMG_COLS) {
        fprintf(stderr, "Invalid or incompatible MNIST image file.\n");
        fclose(file);
        return -1;
    }

    if (fread(
            image,
            1,
            IMG_ROWS * IMG_COLS,
            file
        ) != IMG_ROWS * IMG_COLS) {
        fprintf(stderr, "Failed to read the first MNIST image.\n");
        fclose(file);
        return -1;
    }

    fclose(file);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(
            stderr,
            "Usage: %s <train-images-idx3-ubyte>\n",
            argv[0]
        );
        return EXIT_FAILURE;
    }

    printf("=== FE IPFE Hybrid CPU-GPU Benchmark (60 Images) ===\n\n");

    uint8_t img[IMG_ROWS][IMG_COLS];

    if (load_first_mnist_image(argv[1], img) != 0) {
        return EXIT_FAILURE;
    }

    //size_t bit_lengths[] = {128, 256, 512, 1024};
    size_t bit_lengths[] = {1024, 512, 256, 128};
    int num_tests = sizeof(bit_lengths) / sizeof(bit_lengths[0]);
    int TOTAL_PATCHES = TOTAL_IMAGES * PATCHES_PER_IMAGE;

    for (int test_idx = 0; test_idx < num_tests; test_idx++) {
        size_t modulus_len = bit_lengths[test_idx];
        printf("--------------------------------------------------\n");
        printf("[ 測試設定: %zu-bit | 圖片數: %d | 總區塊數: %d ]\n", modulus_len, TOTAL_IMAGES, TOTAL_PATCHES);

        size_t l = 9;
        cfe_ddh s;
        cfe_vec mpk, msk, y_vec;
        mpz_t fe_key; mpz_init(fe_key);

        mpz_t bound;
        mpz_init(bound);
        mpz_set_ui(bound, 2);
        mpz_pow_ui(bound, bound, 10);

        // ==========================================
        // 階段一：KeyGen (金鑰生成)
        // ==========================================
        double t_keygen_start = omp_get_wtime();

        // 注意：因為我們用自己的 GPU 解離散對數，CiFEr 內建的預算表 (precomp) 已經不需要了！
        // 統一使用 cfe_ddh_init 可以大幅節省 1024-bit 時的記憶體。
        cfe_ddh_init(&s, l, modulus_len, bound);

        cfe_ddh_master_keys_init(&msk, &mpk, &s);
        cfe_ddh_generate_master_keys(&msk, &mpk, &s);

        cfe_vec_init(&y_vec, l);
        filter_vec(&y_vec);
        cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y_vec);

        double time_keygen = omp_get_wtime() - t_keygen_start;

        // ==========================================
        // 階段二：Encryption (純 CPU 加密 60 張圖)
        // ==========================================
        cfe_vec *ct_array = malloc(
            TOTAL_PATCHES * sizeof *ct_array
        );

        if (!ct_array) {
            fprintf(
                stderr,
                "Failed to allocate the ciphertext array.\n"
            );
            cfe_vec_frees(&mpk, &msk, &y_vec, NULL);
            cfe_ddh_free(&s);
            mpz_clear(bound);
            mpz_clear(fe_key);
            return EXIT_FAILURE;
        }

        cfe_vec x;

        double t_enc_start = omp_get_wtime();

        #pragma omp parallel for num_threads(NUM_CPU_THREAD) private(x) schedule(dynamic)
        for (int img_idx = 0; img_idx < TOTAL_IMAGES; img_idx++) {
            cfe_vec_init(&x, l);
            for (int i = 0; i < OUT_ROWS; i++) {
                for (int j = 0; j < OUT_COLS; j++) {
                    int patch_idx = img_idx * PATCHES_PER_IMAGE + (i * OUT_COLS + j);
                    extract_patch_to_vec(&x, img, i, j);

                    cfe_ddh_ciphertext_init(&ct_array[patch_idx], &s);
                    cfe_ddh_encrypt(&ct_array[patch_idx], &s, &x, &mpk);
                }
            }
            cfe_vec_free(&x);
        }

        double time_enc_total = omp_get_wtime() - t_enc_start;

        // ==========================================
        // 階段三：Hybrid Decryption (CPU預處理 + GPU解密)
        // ==========================================
        mpz_t *h_vals = malloc(
            sizeof *h_vals * TOTAL_PATCHES
        );
        mpz_t *x_vals = malloc(
            sizeof *x_vals * TOTAL_PATCHES
        );

        if (!h_vals || !x_vals) {
            fprintf(
                stderr,
                "Failed to allocate GPU DLOG arrays.\n"
            );
            free(h_vals);
            free(x_vals);

            for (int i = 0; i < TOTAL_PATCHES; i++) {
                cfe_vec_free(&ct_array[i]);
            }

            free(ct_array);
            cfe_vec_frees(&mpk, &msk, &y_vec, NULL);
            cfe_ddh_free(&s);
            mpz_clear(bound);
            mpz_clear(fe_key);
            return EXIT_FAILURE;
        }

        for(int i = 0; i < TOTAL_PATCHES; i++) {
            mpz_init(h_vals[i]); mpz_init(x_vals[i]);
        }

        double t_dec_start = omp_get_wtime();

        // 3.1 CPU 預處理階段 (算次方與除法)
        #pragma omp parallel num_threads(NUM_CPU_THREAD)
        {
            mpz_t tmp_num, tmp_t1, tmp_denom, tmp_denom_inv;
            mpz_inits(tmp_num, tmp_t1, tmp_denom, tmp_denom_inv, NULL);

            #pragma omp for schedule(static)
            for (int p = 0; p < TOTAL_PATCHES; p++) {
                compute_patch_h_optimized(&s, fe_key, &ct_array[p], &y_vec, h_vals[p],
                                          tmp_num, tmp_t1, tmp_denom, tmp_denom_inv);
            }
            mpz_clears(tmp_num, tmp_t1, tmp_denom, tmp_denom_inv, NULL);
        }

        // 3.2 GPU 離散對數求解階段
        int dlog_status = dlog_bsgs_cuda_batch(
            x_vals,
            s.g,
            h_vals,
            s.p,
            MAX_TABLE_SIZE,
            TOTAL_PATCHES
        );

        double time_dec_total = omp_get_wtime() - t_dec_start;

        /*
         * Validate every recovered value outside the timed region.
         * All simulated images reuse the same plaintext image.
         */
        size_t mismatch_count = 0;

        if (dlog_status == 0) {
            for (int patch = 0; patch < TOTAL_PATCHES; patch++) {
                int local_patch = patch % PATCHES_PER_IMAGE;
                int row = local_patch / OUT_COLS;
                int column = local_patch % OUT_COLS;
                long expected_value = expected_patch_value(
                    img,
                    row,
                    column
                );

                if (mpz_cmp_si(
                        x_vals[patch],
                        expected_value
                    ) != 0) {
                    mismatch_count++;
                }
            }
        }

        int validation_failed =
            dlog_status != 0
            || mismatch_count != 0;

        // ==========================================
        // 印出結果 (換算為毫秒與平均值)
        // ==========================================
        printf("> Setup + KeyGen + FE key: %.3f ms\n", time_keygen * 1000.0);
        printf("> 總加密時間 (60張圖)    : %.3f ms (平均 1 張圖: %.3f ms)\n", time_enc_total * 1000.0, (time_enc_total * 1000.0) / TOTAL_IMAGES);
        printf("> 總解密時間 (60張圖)    : %.3f ms (平均 1 張圖: %.3f ms)\n", time_dec_total * 1000.0, (time_dec_total * 1000.0) / TOTAL_IMAGES);
        printf("> 單次解密等效時間 (1區塊): %.6f ms\n", (time_dec_total * 1000.0) / TOTAL_PATCHES);

        if (validation_failed) {
            fprintf(
                stderr,
                "> Correctness validation: FAILED "
                "(CUDA status: %d, mismatches: %zu)\n",
                dlog_status,
                mismatch_count
            );
        } else {
            printf(
                "> Correctness validation: PASS "
                "(%d/%d patches)\n",
                TOTAL_PATCHES,
                TOTAL_PATCHES
            );
        }

        // 清理記憶體
        for(int i = 0; i < TOTAL_PATCHES; i++) {
            mpz_clear(h_vals[i]); mpz_clear(x_vals[i]);
            cfe_vec_free(&ct_array[i]);
        }
        free(h_vals); free(x_vals); free(ct_array);
        cfe_vec_frees(&mpk, &msk, &y_vec, NULL);
        cfe_ddh_free(&s);
        mpz_clear(bound);
        mpz_clear(fe_key);

        if (validation_failed) {
            return EXIT_FAILURE;
        }
    }

    printf("--------------------------------------------------\n");
    printf("Benchmark Complete!\n");
    return 0;
}
