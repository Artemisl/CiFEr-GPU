#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <omp.h>
#include "cifer/innerprod/simple/ddh.h"

#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS ((IMG_ROWS - FILTER_SIZE) + 1)
#define OUT_COLS ((IMG_COLS - FILTER_SIZE) + 1)
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS) // 26 * 26 = 676

int8_t filter[FILTER_SIZE][FILTER_SIZE] = {
    {1, 0, 1},
    {1, 0, 1},
    {1, 0, 1}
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

    printf("=== FE IPFE DDH CPU Benchmark (1 Image) ===\n\n");

    uint8_t img[IMG_ROWS][IMG_COLS];

    if (load_first_mnist_image(argv[1], img) != 0) {
        return EXIT_FAILURE;
    }

    // 2. 測試不同的 Bit Lengths
    //size_t bit_lengths[] = {128, 256, 512, 1024};
    size_t bit_lengths[] = {1024, 512, 256, 128};
    int num_tests = sizeof(bit_lengths) / sizeof(bit_lengths[0]);

    for (int test_idx = 0; test_idx < num_tests; test_idx++) {
        size_t modulus_len = bit_lengths[test_idx];
        printf("--------------------------------------------------\n");
        printf("[ 測試設定: %zu-bit ]\n", modulus_len);

        size_t l = 9;
        cfe_ddh s;
        cfe_vec mpk, msk, y;
        mpz_t fe_key; mpz_init(fe_key);

        // 邊界設定：2^10
        mpz_t bound;
        mpz_init(bound);
        mpz_set_ui(bound, 2);
        mpz_pow_ui(bound, bound, 10);

        // ==========================================
        // 階段一：Key Generation (金鑰生成)
        // ==========================================
        double t_keygen_start = omp_get_wtime();

        // 根據不同位元數，動態切換初始化函式
        //if (modulus_len >= 1024) {
        //    cfe_ddh_precomp_init(&s, l, modulus_len, bound);
        //} else {
            cfe_ddh_init(&s, l, modulus_len, bound);
        //}

        cfe_ddh_master_keys_init(&msk, &mpk, &s);
        cfe_ddh_generate_master_keys(&msk, &mpk, &s);

        cfe_vec_init(&y, l);
        filter_vec(&y);
        cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y);

        double t_keygen_end = omp_get_wtime();
        double time_keygen = t_keygen_end - t_keygen_start;

        // ==========================================
        // 階段二：Encryption (加密)
        // ==========================================
        cfe_vec ct_array[PATCHES_PER_IMAGE];
        cfe_vec x;
        cfe_vec_init(&x, l);

        double t_enc_start = omp_get_wtime();

        for (int i = 0; i < OUT_ROWS; i++) {
            for (int j = 0; j < OUT_COLS; j++) {
                int patch_idx = i * OUT_COLS + j;
                extract_patch_to_vec(&x, img, i, j);

                cfe_ddh_ciphertext_init(&ct_array[patch_idx], &s);
                cfe_ddh_encrypt(&ct_array[patch_idx], &s, &x, &mpk);
            }
        }

        double t_enc_end = omp_get_wtime();
        double time_enc_total = t_enc_end - t_enc_start;
        double time_enc_single = time_enc_total / PATCHES_PER_IMAGE;

        // ==========================================
        // 階段三：Decryption (解密)
        // ==========================================
        mpz_t res;
        mpz_init(res);

        double t_dec_start = omp_get_wtime();

        for (int k = 0; k < PATCHES_PER_IMAGE; k++) {
            cfe_ddh_decrypt(res, &s, &ct_array[k], fe_key, &y);
        }

        double t_dec_end = omp_get_wtime();
        double time_dec_total = t_dec_end - t_dec_start;
        double time_dec_single = time_dec_total / PATCHES_PER_IMAGE;

        /*
         * Validate one representative patch outside the timed region.
         * The timed decryption loop above remains unchanged.
         */
        int validation_patch = 0;
        long expected_value = -1;

        for (int row = 0; row < OUT_ROWS; row++) {
            for (int column = 0; column < OUT_COLS; column++) {
                long candidate = expected_patch_value(
                    img,
                    row,
                    column
                );

                if (candidate > expected_value) {
                    expected_value = candidate;
                    validation_patch =
                        row * OUT_COLS + column;
                }
            }
        }

        cfe_error validation_error = cfe_ddh_decrypt(
            res,
            &s,
            &ct_array[validation_patch],
            fe_key,
            &y
        );
        int validation_failed =
            validation_error != CFE_ERR_NONE
            || mpz_cmp_si(res, expected_value) != 0;

        // ==========================================
        // 印出統計結果
        // ==========================================
        printf("> Setup + KeyGen + FE key: %.6f 秒\n", time_keygen);
        printf("> 總加密時間 (1張圖) : %.6f 秒 (單次加密約: %.6f 秒)\n", time_enc_total, time_enc_single);
        printf("> 總解密時間 (1張圖) : %.6f 秒 (單次解密約: %.6f 秒)\n", time_dec_total, time_dec_single);

        if (validation_failed) {
            fprintf(
                stderr,
                "> Correctness validation: FAILED "
                "(expected %ld, recovered ",
                expected_value
            );
            mpz_out_str(stderr, 10, res);
            fprintf(stderr, ")\n");
        } else {
            printf(
                "> Correctness validation: PASS "
                "(patch %d = %ld)\n",
                validation_patch,
                expected_value
            );
        }

        // 清理記憶體
        for (int k = 0; k < PATCHES_PER_IMAGE; k++) {
            cfe_vec_free(&ct_array[k]);
        }
        cfe_vec_free(&x);
        cfe_vec_frees(&mpk, &msk, &y, NULL);
        cfe_ddh_free(&s);
        mpz_clear(bound);
        mpz_clear(fe_key);
        mpz_clear(res);

        if (validation_failed) {
            return EXIT_FAILURE;
        }
    }

    printf("--------------------------------------------------\n");
    printf("Benchmark Complete!\n");
    return 0;
}
