#include <stdio.h>
#include "../common/benchmark_io.h"
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <string.h>
#include "cifer/innerprod/simple/ddh.h"
#include "cifer/sample/uniform.h"
#include <omp.h>

#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS ((IMG_ROWS - FILTER_SIZE) + 1)
#define OUT_COLS ((IMG_COLS - FILTER_SIZE) + 1)
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS)
#define NUM_IMAGES 600 // ★ 修改為 600 張圖片以快速測試

//---debug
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

//---debug
// 定義一個結構體來儲存每個加密 patch 的數據和其長度
typedef struct {
    long data_len;     // 這個 patch 序列化後的總字節長度
    unsigned char *data; // 序列化後的數據緩衝區
} EncryptedPatch;

//------------
// store_msk 函式
cfe_error store_msk(const cfe_vec* msk, const char* filename) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        perror("無法打開 msk 輸出檔案");
        exit(EXIT_FAILURE);
    }

    // 先寫入 msk 的大小 (即向量中元素的數量)
    long msk_size = (long)msk->size;
    benchmark_write_exact(&msk_size, sizeof(long), 1, f, "MSK vector length");

    // 遍歷每個 mpz_t 元素並寫入
    for (size_t i = 0; i < msk->size; i++) {
        mpz_out_raw(f, msk->vec[i]);
    }

    fclose(f);
    return CFE_ERR_NONE;
}

// 新增一個函式來儲存 cfe_ddh 參數
cfe_error store_ddh_params(const cfe_ddh* s, const char* filename) {
    FILE* f = fopen(filename, "wb");
    if (!f) {
        perror("無法打開參數輸出檔案");
        exit(EXIT_FAILURE);
    }

    // 寫入 l (向量長度)
    long l_val = (long)s->l;
    benchmark_write_exact(&l_val, sizeof(long), 1, f, "DDH vector length");

    // 寫入 bound (mpz_t)
    mpz_out_raw(f, s->bound);
    // 寫入 g (mpz_t)
    mpz_out_raw(f, s->g);
    // 寫入 p (mpz_t)
    mpz_out_raw(f, s->p);
    // 寫入 q (mpz_t)
    mpz_out_raw(f, s->q);

    fclose(f);
    return CFE_ERR_NONE;
}

void extract_patch_to_vec(cfe_vec* x, uint8_t img[IMG_ROWS][IMG_COLS], int row, int col) {
    int idx = 0;
    for (int i = 0; i < FILTER_SIZE; i++) {
        for (int j = 0; j < FILTER_SIZE; j++) {
            mpz_set_ui(x->vec[idx++], img[row + i][col + j]);
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s <train-images-idx3-ubyte>\n", argv[0]);
        return EXIT_FAILURE;
    }

    const char *mnist_filename = argv[1];
    FILE *f = fopen(mnist_filename, "rb");
    if (!f) {
        perror("Cannot open MNIST file");
        return 1;
    }

    uint8_t header[16];
    if (fread(header, 1, sizeof header, f) != sizeof header) {
        fprintf(stderr, "Failed to read the MNIST image header.\n");
        fclose(f);
        return EXIT_FAILURE;
    }

    cfe_ddh s, encryptor;
    cfe_vec mpk, msk;
    mpz_t fe_key; mpz_init(fe_key);
    size_t l = 9;

    mpz_t bound;
    mpz_init(bound);
    mpz_set_ui(bound, 2);
    mpz_pow_ui(bound, bound, 10);

    // Use the precomputed 1024-bit DDH parameters.
    printf("Initializing DDH with 1024-bit precomputed parameters...\n");
    cfe_ddh_precomp_init(&s, l, 1024, bound); // precomputed parameters for the 1024-bit modulus

    cfe_ddh_master_keys_init(&msk, &mpk, &s);
    cfe_ddh_generate_master_keys(&msk, &mpk, &s);
    cfe_ddh_copy(&encryptor, &s);

    //--- debug
    cfe_vec y;
    cfe_vec_init(&y, l);
    filter_vec(&y);
    cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y);
    //--- debug

    // 儲存 Master Secret Key (msk) 與 DDH 參數
    store_msk(&msk, "msk.bin");
    store_ddh_params(&s, "ddh_params.bin");

    EncryptedPatch **all_encrypted_patches = calloc(NUM_IMAGES * PATCHES_PER_IMAGE, sizeof *all_encrypted_patches);
    if (!all_encrypted_patches) {
        perror("Failed to allocate memory");
        exit(EXIT_FAILURE);
    }

    uint8_t img[IMG_ROWS][IMG_COLS]; // for omp private

    // ★ 加入取得實際執行的 Thread 數量，方便記錄
    int actual_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();
    }
    printf("\n========================================\n");
    printf("Starting encryption with %d OpenMP threads...\n", actual_threads);
    printf("========================================\n");

    // ★ 開始計時
    double start_time = omp_get_wtime();

    #pragma omp parallel for shared(f, encryptor, mpk, all_encrypted_patches) private(img)
    for (int img_idx = 0; img_idx < NUM_IMAGES; img_idx++) {
        cfe_vec x;
        cfe_vec_init(&x, l);

        #pragma omp critical (read_image)
        {
            benchmark_seek(f,
                           16L + (long)img_idx * IMG_ROWS * IMG_COLS,
                           SEEK_SET, "Failed to seek MNIST image");
            benchmark_read_exact(img, 1, IMG_ROWS * IMG_COLS, f,
                                 "MNIST image data");
        }

        for (int i = 0; i < OUT_ROWS; i++) {
            for (int j = 0; j < OUT_COLS; j++) {
                extract_patch_to_vec(&x, img, i, j);
                cfe_vec ct;
                cfe_ddh_ciphertext_init(&ct, &encryptor);
                cfe_ddh_encrypt(&ct, &encryptor, &x, &mpk);

                FILE *temp_buffer_file = fmemopen(NULL, 1024 * 1024, "w+b");
                if (!temp_buffer_file) {
                    perror("Failed to create temp buffer file");
                    exit(EXIT_FAILURE);
                }

                for (size_t k = 0; k < ct.size; k++) {
                    mpz_out_raw(temp_buffer_file, ct.vec[k]);
                }

                long current_pos = benchmark_tell(
                    temp_buffer_file,
                    "Failed to determine serialized patch size");
                benchmark_seek(temp_buffer_file, 0, SEEK_SET,
                               "Failed to rewind serialized patch");

                int patch_global_idx = img_idx * PATCHES_PER_IMAGE + (i * OUT_COLS + j);
                all_encrypted_patches[patch_global_idx] =
                    benchmark_malloc(sizeof(EncryptedPatch),
                                     "encrypted patch metadata");
                all_encrypted_patches[patch_global_idx]->data_len = current_pos;
                all_encrypted_patches[patch_global_idx]->data =
                    benchmark_malloc((size_t)current_pos,
                                     "serialized encrypted patch");
                benchmark_read_exact(
                    all_encrypted_patches[patch_global_idx]->data,
                    1,
                    (size_t)current_pos,
                    temp_buffer_file,
                    "serialized encrypted patch");

                fclose(temp_buffer_file);
                cfe_vec_free(&ct);
            }
        }
        cfe_vec_free(&x);
    }

    // ★ 結束計時與效能推估報告
    double end_time = omp_get_wtime();
    double elapsed = end_time - start_time;
    double estimated_60k = elapsed * 100.0; // 600 張到 60000 張是 100 倍

    printf("\n[Performance Report - %d Threads]\n", actual_threads);
    printf(" - Time for %d images: %f seconds\n", NUM_IMAGES, elapsed);
    printf(" - Estimated time for 60,000 images: %f seconds (%.2f minutes)\n", estimated_60k, estimated_60k / 60.0);
    printf("========================================\n\n");

    printf("Encryption complete. Writing to file...\n");

    FILE *out = fopen("omp_encrypted_mnist_serialized.bin", "wb");
    if (!out) {
        perror("Cannot open output file");
        return 1;
    }

    for (long i = 0; i < NUM_IMAGES * PATCHES_PER_IMAGE; ++i) {
        if (all_encrypted_patches[i]) {
            benchmark_write_exact(
                &all_encrypted_patches[i]->data_len,
                sizeof(long),
                1,
                out,
                "encrypted patch length");
            benchmark_write_exact(
                all_encrypted_patches[i]->data,
                1,
                (size_t)all_encrypted_patches[i]->data_len,
                out,
                "encrypted patch data");
            free(all_encrypted_patches[i]->data);
            free(all_encrypted_patches[i]);
        }
    }
    free(all_encrypted_patches);

    fclose(out);
    fclose(f);
    mpz_clear(bound);
    mpz_clear(fe_key);
    cfe_vec_frees(&mpk, &msk, NULL);
    cfe_ddh_free(&s);
    cfe_ddh_free(&encryptor);
    printf("All done!\n");
    return 0;
}
