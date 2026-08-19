#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <inttypes.h>
#include <sys/types.h>
#include <gmp.h>

#include "cifer/innerprod/simple/ddh.h"
#include "cifer/sample/uniform.h"

#define IMG_ROWS 28
#define IMG_COLS 28
#define NUM_IMAGES 100

/*
 * true：保留每組加密後的 .bin 檔案
 * false：取得檔案大小後立即刪除，只保留 CSV 結果
 */
#define KEEP_ENCRYPTED_FILES false

#define NUM_FILTER_CONFIGS 4
#define NUM_MODULUS_CONFIGS 4

static const size_t filter_sizes[NUM_FILTER_CONFIGS] = {
    3, 5, 7, 10
};

static const size_t modulus_bits[NUM_MODULUS_CONFIGS] = {
    128, 256, 512, 1024
};

/*
 * 將一個 filter_size × filter_size 的 image patch
 * 展開成長度為 filter_size^2 的向量。
 */
static void extract_patch_to_vec(
    cfe_vec *x,
    const uint8_t img[IMG_ROWS][IMG_COLS],
    size_t row,
    size_t col,
    size_t filter_size
) {
    size_t idx = 0;

    for (size_t i = 0; i < filter_size; i++) {
        for (size_t j = 0; j < filter_size; j++) {
            mpz_set_ui(x->vec[idx++], img[row + i][col + j]);
        }
    }
}

/*
 * 將 MNIST 圖片一次讀入記憶體。
 * 100 張 28×28 圖片只需要約 78 KB。
 */
static int load_mnist_images(
    const char *filename,
    uint8_t images[NUM_IMAGES][IMG_ROWS][IMG_COLS]
) {
    FILE *f = fopen(filename, "rb");

    if (f == NULL) {
        perror("Cannot open MNIST file");
        return -1;
    }

    uint8_t header[16];

    if (fread(header, 1, sizeof(header), f) != sizeof(header)) {
        fprintf(stderr, "Failed to read MNIST header.\n");
        fclose(f);
        return -1;
    }

    for (size_t img_idx = 0; img_idx < NUM_IMAGES; img_idx++) {
        size_t read_count = fread(
            images[img_idx],
            1,
            IMG_ROWS * IMG_COLS,
            f
        );

        if (read_count != IMG_ROWS * IMG_COLS) {
            fprintf(
                stderr,
                "Failed to read MNIST image %zu. Expected %d bytes, got %zu.\n",
                img_idx,
                IMG_ROWS * IMG_COLS,
                read_count
            );

            fclose(f);
            return -1;
        }
    }

    fclose(f);
    return 0;
}

/*
 * 執行一組指定 filter size 與 modulus bit 的加密測試。
 *
 * 回傳值：
 *   成功：加密檔案大小（bytes）
 *   失敗：UINT64_MAX
 */
static uint64_t run_encryption_experiment(
    const uint8_t images[NUM_IMAGES][IMG_ROWS][IMG_COLS],
    size_t filter_size,
    size_t modulus_len,
    const char *output_filename
) {
    const size_t vector_len = filter_size * filter_size;
    const size_t out_rows = IMG_ROWS - filter_size + 1;
    const size_t out_cols = IMG_COLS - filter_size + 1;
    const size_t patches_per_image = out_rows * out_cols;
    const size_t total_patches = NUM_IMAGES * patches_per_image;

    printf("\n============================================================\n");
    printf(
        "Filter: %zux%zu, vector length: %zu, modulus: %zu bits\n",
        filter_size,
        filter_size,
        vector_len,
        modulus_len
    );
    printf(
        "Output feature map: %zux%zu, patches/image: %zu\n",
        out_rows,
        out_cols,
        patches_per_image
    );
    printf(
        "Number of images: %d, total ciphertexts: %zu\n",
        NUM_IMAGES,
        total_patches
    );
    printf("Output file: %s\n", output_filename);
    printf("============================================================\n");

    mpz_t bound;
    mpz_init(bound);
    mpz_ui_pow_ui(bound, 2, 10);  // bound = 2^10

    cfe_ddh scheme;
    cfe_ddh encryptor;
    cfe_vec mpk;
    cfe_vec msk;
    cfe_vec x;

    /*
     * l = vector_len
     * modulus_len = 128、256、512 或 1024 bits
     */
    cfe_ddh_init(&scheme, vector_len, modulus_len, bound);

    cfe_ddh_master_keys_init(&msk, &mpk, &scheme);
    cfe_ddh_generate_master_keys(&msk, &mpk, &scheme);

    cfe_vec_init(&x, vector_len);
    cfe_ddh_copy(&encryptor, &scheme);

    FILE *out = fopen(output_filename, "wb");

    if (out == NULL) {
        perror("Cannot open encrypted output file");

        cfe_vec_frees(&x, &mpk, &msk, NULL);
        cfe_ddh_free(&encryptor);
        cfe_ddh_free(&scheme);
        mpz_clear(bound);

        return UINT64_MAX;
    }

    for (size_t img_idx = 0; img_idx < NUM_IMAGES; img_idx++) {
        for (size_t row = 0; row < out_rows; row++) {
            for (size_t col = 0; col < out_cols; col++) {
                extract_patch_to_vec(
                    &x,
                    images[img_idx],
                    row,
                    col,
                    filter_size
                );

                cfe_vec ct;
                cfe_ddh_ciphertext_init(&ct, &encryptor);
                cfe_ddh_encrypt(&ct, &encryptor, &x, &mpk);

                /*
                 * 保持和原本程式完全相同的序列化方式。
                 */
                for (size_t k = 0; k < ct.size; k++) {
                    if (mpz_out_raw(out, ct.vec[k]) == 0) {
                        fprintf(
                            stderr,
                            "Failed to serialize ciphertext "
                            "at image=%zu, row=%zu, col=%zu, element=%zu\n",
                            img_idx,
                            row,
                            col,
                            k
                        );

                        cfe_vec_free(&ct);
                        fclose(out);

                        cfe_vec_frees(&x, &mpk, &msk, NULL);
                        cfe_ddh_free(&encryptor);
                        cfe_ddh_free(&scheme);
                        mpz_clear(bound);

                        return UINT64_MAX;
                    }
                }

                cfe_vec_free(&ct);
            }
        }

        /*
         * 每完成 10% 顯示一次進度。
         */
        if ((img_idx + 1) % 10 == 0 || img_idx + 1 == NUM_IMAGES) {
            double percentage =
                ((double)(img_idx + 1) / (double)NUM_IMAGES) * 100.0;

            printf(
                "\rProgress: %6.2f%% (%zu/%d images)",
                percentage,
                img_idx + 1,
                NUM_IMAGES
            );

            fflush(stdout);
        }
    }

    printf("\n");

    /*
     * 確定資料已經寫入，再取得目前檔案位置。
     */
    if (fflush(out) != 0) {
        perror("Failed to flush encrypted output file");
        fclose(out);

        cfe_vec_frees(&x, &mpk, &msk, NULL);
        cfe_ddh_free(&encryptor);
        cfe_ddh_free(&scheme);
        mpz_clear(bound);

        return UINT64_MAX;
    }

    off_t file_size = ftello(out);

    if (file_size < 0) {
        perror("Failed to obtain encrypted file size");
        fclose(out);

        cfe_vec_frees(&x, &mpk, &msk, NULL);
        cfe_ddh_free(&encryptor);
        cfe_ddh_free(&scheme);
        mpz_clear(bound);

        return UINT64_MAX;
    }

    fclose(out);

    cfe_vec_frees(&x, &mpk, &msk, NULL);
    cfe_ddh_free(&encryptor);
    cfe_ddh_free(&scheme);
    mpz_clear(bound);

    uint64_t file_size_bytes = (uint64_t)file_size;
    double file_size_mib =
        (double)file_size_bytes / (1024.0 * 1024.0);

    double bytes_per_ciphertext =
        (double)file_size_bytes / (double)total_patches;

    printf("Encrypted file size: %" PRIu64 " bytes\n", file_size_bytes);
    printf("Encrypted file size: %.3f MiB\n", file_size_mib);
    printf(
        "Average serialized ciphertext size: %.2f bytes\n",
        bytes_per_ciphertext
    );

    return file_size_bytes;
}

static void print_markdown_table(
    const uint64_t file_sizes[NUM_FILTER_CONFIGS][NUM_MODULUS_CONFIGS]
) {
    printf("\n\n");
    printf("Encrypted MNIST File Size Table\n");
    printf("===============================\n\n");

    printf(
        "| Vector configuration | Vector length | "
        "128-bit | 256-bit | 512-bit | 1024-bit |\n"
    );

    printf(
        "|---:|---:|---:|---:|---:|---:|\n"
    );

    for (size_t i = 0; i < NUM_FILTER_CONFIGS; i++) {
        size_t filter_size = filter_sizes[i];
        size_t vector_len = filter_size * filter_size;

        printf(
            "| %zux%zu | %zu ",
            filter_size,
            filter_size,
            vector_len
        );

        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            if (file_sizes[i][j] == UINT64_MAX) {
                printf("| ERROR ");
            } else {
                double mib =
                    (double)file_sizes[i][j] / (1024.0 * 1024.0);

                printf("| %.3f MiB ", mib);
            }
        }

        printf("|\n");
    }

    printf("\n");
}

/*
 * CSV 同時記錄：
 * 1. filter size
 * 2. vector length
 * 3. modulus bits
 * 4. output rows/columns
 * 5. patches per image
 * 6. total ciphertext count
 * 7. file size in bytes
 * 8. file size in KiB
 * 9. file size in MiB
 * 10. average bytes per ciphertext
 */
static int write_csv_table(
    const char *filename,
    const uint64_t file_sizes[NUM_FILTER_CONFIGS][NUM_MODULUS_CONFIGS]
) {
    FILE *csv = fopen(filename, "w");

    if (csv == NULL) {
        perror("Cannot open CSV output file");
        return -1;
    }

    fprintf(
        csv,
        "filter_size,"
        "vector_length,"
        "modulus_bits,"
        "output_rows,"
        "output_cols,"
        "patches_per_image,"
        "number_of_images,"
        "total_ciphertexts,"
        "file_size_bytes,"
        "file_size_KiB,"
        "file_size_MiB,"
        "average_bytes_per_ciphertext\n"
    );

    for (size_t i = 0; i < NUM_FILTER_CONFIGS; i++) {
        size_t filter_size = filter_sizes[i];
        size_t vector_len = filter_size * filter_size;
        size_t out_rows = IMG_ROWS - filter_size + 1;
        size_t out_cols = IMG_COLS - filter_size + 1;
        size_t patches_per_image = out_rows * out_cols;
        size_t total_ciphertexts =
            NUM_IMAGES * patches_per_image;

        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            uint64_t bytes = file_sizes[i][j];

            if (bytes == UINT64_MAX) {
                fprintf(
                    csv,
                    "%zux%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,"
                    "ERROR,ERROR,ERROR,ERROR\n",
                    filter_size,
                    filter_size,
                    vector_len,
                    modulus_bits[j],
                    out_rows,
                    out_cols,
                    patches_per_image,
                    NUM_IMAGES,
                    total_ciphertexts
                );

                continue;
            }

            double kib = (double)bytes / 1024.0;
            double mib = (double)bytes / (1024.0 * 1024.0);
            double average_bytes =
                (double)bytes / (double)total_ciphertexts;

            fprintf(
                csv,
                "%zux%zu,%zu,%zu,%zu,%zu,%zu,%d,%zu,"
                "%" PRIu64 ",%.6f,%.6f,%.6f\n",
                filter_size,
                filter_size,
                vector_len,
                modulus_bits[j],
                out_rows,
                out_cols,
                patches_per_image,
                NUM_IMAGES,
                total_ciphertexts,
                bytes,
                kib,
                mib,
                average_bytes
            );
        }
    }

    fclose(csv);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <train-images-idx3-ubyte>\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *mnist_filename = argv[1];

    /*
     * 將 MNIST 圖片全部預先載入，後續 16 組實驗使用同一批圖片。
     */
    static uint8_t images[NUM_IMAGES][IMG_ROWS][IMG_COLS];

    printf("Loading %d MNIST images...\n", NUM_IMAGES);

    if (load_mnist_images(mnist_filename, images) != 0) {
        return EXIT_FAILURE;
    }

    printf("MNIST images loaded successfully.\n");

    uint64_t file_sizes
        [NUM_FILTER_CONFIGS]
        [NUM_MODULUS_CONFIGS];

    for (size_t i = 0; i < NUM_FILTER_CONFIGS; i++) {
        size_t filter_size = filter_sizes[i];

        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            size_t modulus_len = modulus_bits[j];

            char output_filename[256];

            int filename_len = snprintf(
                output_filename,
                sizeof(output_filename),
                "encrypted_mnist_filter_%zux%zu_modulus_%zubits.bin",
                filter_size,
                filter_size,
                modulus_len
            );

            if (
                filename_len < 0 ||
                (size_t)filename_len >= sizeof(output_filename)
            ) {
                fprintf(stderr, "Output filename is too long.\n");
                file_sizes[i][j] = UINT64_MAX;
                continue;
            }

            file_sizes[i][j] = run_encryption_experiment(
                images,
                filter_size,
                modulus_len,
                output_filename
            );

            /*
             * 若只需要統計大小，完成後刪除大型 binary file。
             */
            if (
                !KEEP_ENCRYPTED_FILES &&
                file_sizes[i][j] != UINT64_MAX
            ) {
                if (remove(output_filename) != 0) {
                    perror("Warning: failed to remove encrypted file");
                } else {
                    printf(
                        "Temporary encrypted file removed: %s\n",
                        output_filename
                    );
                }
            }
        }
    }

    print_markdown_table(file_sizes);

    const char *csv_filename = "ciphertext_size_table.csv";

    if (write_csv_table(csv_filename, file_sizes) != 0) {
        return EXIT_FAILURE;
    }

    printf("CSV result saved to: %s\n", csv_filename);

    return EXIT_SUCCESS;
}
