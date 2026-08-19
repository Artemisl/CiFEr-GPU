#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <string.h>
#include "cifer/innerprod/simple/ddh.h"

#define IMG_ROWS 28
#define IMG_COLS 28
#define NUM_FILTERS 4

/*
 * PGM 圖片寫出函式
 */
static void save_pgm_image(const char *filename, const uint8_t *pixels, int width, int height) {
    FILE *f = fopen(filename, "wb");
    if (!f) {
        fprintf(stderr, "Cannot open file %s for writing\n", filename);
        return;
    }
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    fwrite(pixels, 1, width * height, f);
    fclose(f);
    printf("Saved: %s (%dx%d)\n", filename, width, height);
}

/*
 * 從 28x28 的一維陣列中提取特定大小的 Patch，並寫入 cfe_vec
 */
void extract_patch_to_vec(cfe_vec* x, const uint8_t *img, int start_row, int start_col, int filter_size) {
    int idx = 0;
    for (int i = 0; i < filter_size; i++) {
        for (int j = 0; j < filter_size; j++) {
            int img_idx = (start_row + i) * IMG_COLS + (start_col + j);
            mpz_set_ui(x->vec[idx++], img[img_idx]);
        }
    }
}

static uint32_t read_be_u32(const uint8_t *buffer) {
    return ((uint32_t)buffer[0] << 24)
        | ((uint32_t)buffer[1] << 16)
        | ((uint32_t)buffer[2] << 8)
        | (uint32_t)buffer[3];
}

static int load_first_image_per_digit(
    const char *images_path,
    const char *labels_path,
    uint8_t digits_pixels[10][IMG_ROWS * IMG_COLS]
) {
    FILE *images_file = fopen(images_path, "rb");
    if (!images_file) {
        perror("Cannot open MNIST image file");
        return -1;
    }

    FILE *labels_file = fopen(labels_path, "rb");
    if (!labels_file) {
        perror("Cannot open MNIST label file");
        fclose(images_file);
        return -1;
    }

    uint8_t image_header[16];
    uint8_t label_header[8];

    if (fread(image_header, 1, sizeof image_header, images_file)
            != sizeof image_header
        || fread(label_header, 1, sizeof label_header, labels_file)
            != sizeof label_header) {
        fprintf(stderr, "Failed to read MNIST headers.\n");
        fclose(images_file);
        fclose(labels_file);
        return -1;
    }

    uint32_t image_magic = read_be_u32(image_header);
    uint32_t image_count = read_be_u32(image_header + 4);
    uint32_t image_rows = read_be_u32(image_header + 8);
    uint32_t image_cols = read_be_u32(image_header + 12);

    uint32_t label_magic = read_be_u32(label_header);
    uint32_t label_count = read_be_u32(label_header + 4);

    if (image_magic != 2051
        || label_magic != 2049
        || image_count != label_count
        || image_rows != IMG_ROWS
        || image_cols != IMG_COLS) {
        fprintf(stderr, "Invalid or incompatible MNIST files.\n");
        fclose(images_file);
        fclose(labels_file);
        return -1;
    }

    int digit_found[10] = {0};
    int found_count = 0;

    for (uint32_t image_index = 0;
         image_index < image_count && found_count < 10;
         image_index++) {
        uint8_t pixels[IMG_ROWS * IMG_COLS];
        uint8_t label;

        if (fread(pixels, 1, sizeof pixels, images_file)
                != sizeof pixels
            || fread(&label, 1, 1, labels_file) != 1) {
            fprintf(stderr, "Unexpected end of MNIST data.\n");
            fclose(images_file);
            fclose(labels_file);
            return -1;
        }

        if (label < 10 && !digit_found[label]) {
            memcpy(
                digits_pixels[label],
                pixels,
                sizeof pixels
            );
            digit_found[label] = 1;
            found_count++;

            printf(
                "Selected digit %u from MNIST image index %u.\n",
                (unsigned int)label,
                (unsigned int)image_index
            );
        }
    }

    fclose(images_file);
    fclose(labels_file);

    if (found_count != 10) {
        fprintf(
            stderr,
            "The MNIST files do not contain all digits 0 through 9.\n"
        );
        return -1;
    }

    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(
            stderr,
            "Usage: %s <train-images-idx3-ubyte> "
            "<train-labels-idx1-ubyte>\n",
            argv[0]
        );
        return EXIT_FAILURE;
    }

    printf("Patch-based MNIST ciphertext visualizer\n");
    printf("=======================================\n");

    int filter_sizes[NUM_FILTERS] = {3, 5, 7, 10};
    uint8_t digits_pixels[10][IMG_ROWS * IMG_COLS];

    if (load_first_image_per_digit(
            argv[1],
            argv[2],
            digits_pixels
        ) != 0) {
        return EXIT_FAILURE;
    }

    for (int digit = 0; digit < 10; digit++) {
        char plaintext_filename[64];

        snprintf(
            plaintext_filename,
            sizeof plaintext_filename,
            "plain_digit_%d.pgm",
            digit
        );

        save_pgm_image(
            plaintext_filename,
            digits_pixels[digit],
            IMG_COLS,
            IMG_ROWS
        );
    }

    // 開始針對不同的 Filter Size 進行實驗
    for (int f_idx = 0; f_idx < NUM_FILTERS; f_idx++) {
        int f_size = filter_sizes[f_idx];
        int vec_len = f_size * f_size;
        int out_rows = (IMG_ROWS - f_size) + 1;
        int out_cols = (IMG_COLS - f_size) + 1;

        printf("\n--- Initializing FE for Filter %dx%d (Vector Len: %d) ---\n", f_size, f_size, vec_len);

        cfe_ddh s, encryptor;
        cfe_vec mpk, msk;

        mpz_t bound;
        mpz_init(bound);
        // 【修正 1】：明確設定底數為 2，確保 bound = 2^10 = 1024
        mpz_set_ui(bound, 2);
        mpz_pow_ui(bound, bound, 10);

        // 針對該 filter size 初始化 FE
        cfe_ddh_init(&s, vec_len, 128, bound);  // p 128bit     //P bit <1024

        cfe_ddh_master_keys_init(&msk, &mpk, &s);
        cfe_ddh_generate_master_keys(&msk, &mpk, &s);
        cfe_ddh_copy(&encryptor, &s);

        // 針對 0~9 進行 Sliding Window 加密
        for (int d = 0; d < 10; d++) {
            uint8_t ct_pixels[out_rows * out_cols];

            for (int i = 0; i < out_rows; i++) {
                for (int j = 0; j < out_cols; j++) {
                    // 1. 提取 Patch
                    cfe_vec x;
                    cfe_vec_init(&x, vec_len);
                    extract_patch_to_vec(&x, digits_pixels[d], i, j, f_size);

                    // 2. 加密 Patch
                    cfe_vec ct;
                    cfe_ddh_ciphertext_init(&ct, &encryptor);
                    cfe_ddh_encrypt(&ct, &encryptor, &x, &mpk);

                    // 3. Map the full ciphertext vector to one display byte with DJB2.
                    // This mapping is only for visualization; it is not a security proof.
                    unsigned long hash_val = 5381;
                    for (size_t k = 0; k < ct.size; k++) {
                        unsigned long comp_val = mpz_fdiv_ui(ct.vec[k], 1000000007); // 取大質數餘數防溢出
                        hash_val = ((hash_val << 5) + hash_val) + comp_val; /* hash * 33 + c */
                    }

                    // 將 Hash 結果映射至 0~255 的像素值
                    ct_pixels[i * out_cols + j] = (uint8_t)(hash_val % 256);

                    cfe_vec_free(&ct);
                    cfe_vec_free(&x);
                }
            }

            // 輸出該 filter size 的加密特徵圖
            char ct_filename[64];
            sprintf(ct_filename, "cipher_digit_%d_filter_%dx%d.pgm", d, f_size, f_size);
            save_pgm_image(ct_filename, ct_pixels, out_cols, out_rows);
        }

        mpz_clear(bound);
        cfe_vec_frees(&mpk, &msk, NULL);
        cfe_ddh_free(&s);
        cfe_ddh_free(&encryptor);
    }

    printf("\nAll experiments completed successfully!\n");
    return 0;
}
