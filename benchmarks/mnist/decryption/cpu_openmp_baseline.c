#include <stdio.h>
#include "../common/benchmark_io.h"
#include <stdlib.h>
#include <stdint.h>
#include <gmp.h>
#include <string.h>
#include "cifer/innerprod/simple/ddh.h"
#include <omp.h>

#define IMG_ROWS 28
#define IMG_COLS 28
#define FILTER_SIZE 3
#define OUT_ROWS ((IMG_ROWS - FILTER_SIZE) + 1)
#define OUT_COLS ((IMG_COLS - FILTER_SIZE) + 1)
#define PATCHES_PER_IMAGE (OUT_ROWS * OUT_COLS)
#define NUM_IMAGES 60000  // 測試時請與加密數量對齊

// 結構體與加密端一致
typedef struct {
    long data_len;
    unsigned char *data;
} EncryptedPatch;

// 濾波器向量 (需與加密端完全一致)
void filter_vec(cfe_vec* y) {
    int8_t filter[3][3] = {{1, 0, 1}, {1, 0, 1}, {1, 0, 1}};
    int idx = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            mpz_set_si(y->vec[idx++], filter[i][j]);
}

// 輔助函式：讀取參數
void load_ddh_params(cfe_ddh* s, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("無法讀取參數檔"); exit(1); }
    long l_val;
    benchmark_read_exact(&l_val, sizeof(long), 1, f, "DDH vector length");
    s->l = (size_t)l_val;
    mpz_inits(s->bound, s->g, s->p, s->q, NULL);
    mpz_inp_raw(s->bound, f);
    mpz_inp_raw(s->g, f);
    mpz_inp_raw(s->p, f);
    mpz_inp_raw(s->q, f);
    fclose(f);
}

// 輔助函式：讀取 MSK
void load_msk(cfe_vec* msk, const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) { perror("無法讀取 MSK 檔"); exit(1); }
    long msk_size;
    benchmark_read_exact(&msk_size, sizeof(long), 1, f, "MSK vector length");
    cfe_vec_init(msk, (size_t)msk_size);
    for (size_t i = 0; i < msk->size; i++) {
        mpz_inp_raw(msk->vec[i], f);
    }
    fclose(f);
}

int main(void) {
    // 1. 初始化與載入密鑰/參數
    cfe_ddh s;
    cfe_vec msk, y_vec;
    mpz_t fe_key;
    mpz_init(fe_key);

    load_ddh_params(&s, "ddh_params.bin");
    load_msk(&msk, "msk.bin");

    cfe_vec_init(&y_vec, s.l);
    filter_vec(&y_vec);
    cfe_ddh_derive_fe_key(fe_key, &s, &msk, &y_vec);

    // 2. 預載入加密數據到記憶體
    printf("正在載入加密數據...\n");
    EncryptedPatch *all_patches = calloc(NUM_IMAGES * PATCHES_PER_IMAGE, sizeof(EncryptedPatch));
    FILE *in = fopen("omp_encrypted_mnist_serialized.bin", "rb");
    if (!in) { perror("無法開啟加密檔案"); return 1; }

    for (long i = 0; i < NUM_IMAGES * PATCHES_PER_IMAGE; i++) {
        benchmark_read_exact(&all_patches[i].data_len, sizeof(long), 1, in, "encrypted patch length");
        all_patches[i].data = malloc(all_patches[i].data_len);
        benchmark_read_exact(all_patches[i].data, 1, all_patches[i].data_len, in, "encrypted patch data");
    }
    fclose(in);

    // 3. 多執行緒解密
    printf("開始解密，使用執行緒數：%d...\n", omp_get_max_threads());
    double start_time = omp_get_wtime();

    #pragma omp parallel
    {
        mpz_t res;
        mpz_init(res);
        cfe_vec ct;
        // Simple DDH 密文長度為 l + 1
        cfe_vec_init(&ct, s.l + 1);

        #pragma omp for schedule(dynamic, 10)
        for (int i = 0; i < NUM_IMAGES * PATCHES_PER_IMAGE; i++) {
            // 從序列化數據還原 cfe_vec
            FILE *mem_f = fmemopen(all_patches[i].data, all_patches[i].data_len, "rb");
            for (size_t k = 0; k < ct.size; k++) {
                mpz_inp_raw(ct.vec[k], mem_f);
            }
            fclose(mem_f);

            // 呼叫 CiFEr 解密函式
            cfe_ddh_decrypt(res, &s, &ct, fe_key, &y_vec);

            // 此處 res 即為解密後的卷積結果
        }
        mpz_clear(res);
        cfe_vec_free(&ct);
    }

    double end_time = omp_get_wtime();
    double total_time = end_time - start_time;

    // 4. 印出統計結果
    printf("\n解密效能統計：\n");
    printf("--------------------------------------\n");
    printf("總解密時間： %.4f 秒\n", total_time);
    printf("平均每張圖片解密時間： %.6f 秒\n", total_time / NUM_IMAGES);
    printf("每秒處理解密 Patch 數： %.2f\n", (NUM_IMAGES * PATCHES_PER_IMAGE) / total_time);
    printf("--------------------------------------\n");

    // 清理資源
    for (long i = 0; i < NUM_IMAGES * PATCHES_PER_IMAGE; i++) {
        if (all_patches[i].data) free(all_patches[i].data);
    }
    free(all_patches);
    mpz_clear(fe_key);
    cfe_vec_frees(&msk, &y_vec, NULL);
    cfe_ddh_free(&s);

    return 0;
}
