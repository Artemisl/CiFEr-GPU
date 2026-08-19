#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <gmp.h>

#include "cifer/innerprod/simple/ddh.h"

#define MNIST_WIDTH 28
#define MNIST_HEIGHT 28
#define VECTOR_LEN (MNIST_WIDTH * MNIST_HEIGHT) // 784
#define MODULUS_BITS 1024

/*
 * 簡單的 PGM (Portable Gray Map) 圖片寫出函式。
 * PGM 是一種非常簡單的灰階影像格式，無壓縮，方便直接將陣列輸出成圖片。
 */
static void save_pgm_image(const char *filename, const uint8_t *pixels, int width, int height) {
    FILE *f = fopen(filename, "wb");
    if (!f) {
        perror("Cannot open file for writing PGM");
        return;
    }
    // 寫入 PGM 標頭 (P5: 二進位灰階, width height, 255: 最大亮度)
    fprintf(f, "P5\n%d %d\n255\n", width, height);
    // 寫入像素資料
    fwrite(pixels, 1, width * height, f);
    fclose(f);
    printf("Saved image: %s\n", filename);
}

/*
 * 模擬載入 MNIST 圖片。
 * 為了讓您能直接編譯執行並看到效果，這裡自動生成簡單的 0~9 幾何圖案來模擬數字。
 * 實務上，您可以將這裡替換成讀取真實 MNIST 資料集的程式碼。
 */
static void load_mock_mnist_digit(int digit, uint8_t *pixels) {
    memset(pixels, 0, VECTOR_LEN); // 黑色背景

    int start_x = 8, start_y = 6;
    int end_x = 20, end_y = 22;

    for (int y = 0; y < MNIST_HEIGHT; y++) {
        for (int x = 0; x < MNIST_WIDTH; x++) {
            int idx = y * MNIST_WIDTH + x;

            // 畫出非常粗略的數字形狀來代表 0~9
            if (x >= start_x && x <= end_x && y >= start_y && y <= end_y) {
                // 產生一個基礎的白色方塊，然後根據數字挖空
                int is_white = 1;

                if (digit == 0) {
                    if (x > start_x + 2 && x < end_x - 2 && y > start_y + 2 && y < end_y - 2) is_white = 0;
                } else if (digit == 1) {
                    if (x < end_x - 4) is_white = 0;
                } else if (digit == 2) {
                    if (y > start_y + 3 && y < start_y + 8 && x < end_x - 2) is_white = 0;
                    if (y > start_y + 11 && y < end_y - 3 && x > start_x + 2) is_white = 0;
                } else if (digit == 3) {
                    if (y > start_y + 3 && y < start_y + 8 && x < end_x - 2) is_white = 0;
                    if (y > start_y + 11 && y < end_y - 3 && x < end_x - 2) is_white = 0;
                } else if (digit == 4) {
                    if (y < start_y + 8 && x > start_x + 3 && x < end_x - 3) is_white = 0;
                    if (y > start_y + 11 && x < end_x - 3) is_white = 0;
                } else if (digit == 5 || digit == 6 || digit == 7 || digit == 8 || digit == 9) {
                    // 為了簡化，5~9 也給予不同的挖空模式產生紋理
                    if (digit != 8 && y > start_y + 3 && y < start_y + 8 && (digit == 5 || digit == 6 ? x > start_x + 2 : x < end_x - 2)) is_white = 0;
                    if (digit != 7 && y > start_y + 11 && y < end_y - 3 && (digit == 9 ? x > start_x + 2 : x < end_x - 2)) is_white = 0;
                    if (digit == 7 && x < end_x - 3 && y > start_y + 3) is_white = 0;
                }

                if (is_white) {
                    // 加上一點隨機灰階變化模擬手寫筆跡
                    pixels[idx] = 200 + (rand() % 55);
                }
            }
        }
    }
}

int main(void) {
    printf("Synthetic Digit Ciphertext Visualizer (Functional Encryption)\n");
    printf("================================================\n");
    printf("Vector length: %d (%dx%d)\n", VECTOR_LEN, MNIST_WIDTH, MNIST_HEIGHT);
    printf("Modulus length: %d bits\n\n", MODULUS_BITS);

    // 1. 初始化 DDH 參數
    mpz_t bound;
    mpz_init(bound);
    mpz_ui_pow_ui(bound, 2, 10); // bound = 2^10

    cfe_ddh scheme;
    cfe_vec mpk, msk;

    // 因為 modulus 1024-bit >= 1024，使用 precomp_init 提升效能
    cfe_ddh_precomp_init(&scheme, VECTOR_LEN, MODULUS_BITS, bound);
    cfe_ddh_master_keys_init(&msk, &mpk, &scheme);
    cfe_ddh_generate_master_keys(&msk, &mpk, &scheme);

    // 2. 針對數字 0 ~ 9 進行加密與視覺化
    for (int digit = 0; digit <= 9; digit++) {
        printf("Processing Digit %d...\n", digit);

        // 準備 Plaintext 陣列
        uint8_t pt_pixels[VECTOR_LEN];
        load_mock_mnist_digit(digit, pt_pixels);

        // 將 Plaintext 輸出成圖片
        char pt_filename[32];
        snprintf(pt_filename, sizeof pt_filename, "plaintext_digit_%d.pgm", digit);
        save_pgm_image(pt_filename, pt_pixels, MNIST_WIDTH, MNIST_HEIGHT);

        // 將像素資料轉換為 CiFEr 的明文向量
        cfe_vec x;
        cfe_vec_init(&x, VECTOR_LEN);
        for (int i = 0; i < VECTOR_LEN; i++) {
            mpz_set_ui(x.vec[i], (unsigned long)pt_pixels[i]);
        }

        // 加密
        cfe_vec ct;
        cfe_ddh_ciphertext_init(&ct, &scheme);
        cfe_ddh_encrypt(&ct, &scheme, &x, &mpk);

        // 提取密文並轉為 0~255 的像素 (Visual Validation)
        uint8_t ct_pixels[VECTOR_LEN];
        for (int i = 0; i < VECTOR_LEN; i++) {
            /*
             * 【關鍵】：降維與正規化
             * 密文 ct.vec[i + 1] 對應明文向量的第 i 個元素，將其對 256 取餘數，
             * 映射回 0~255 灰階空間。此映射僅供視覺化，不是安全性證明。
             */
            unsigned long pixel_val = mpz_fdiv_ui(ct.vec[i + 1], 256);
            ct_pixels[i] = (uint8_t)pixel_val;
        }

        // 將 Ciphertext 輸出成圖片
        char ct_filename[32];
        snprintf(ct_filename, sizeof ct_filename, "ciphertext_digit_%d.pgm", digit);
        save_pgm_image(ct_filename, ct_pixels, MNIST_WIDTH, MNIST_HEIGHT);

        // 釋放記憶體
        cfe_vec_free(&ct);
        cfe_vec_free(&x);
        printf("------------------------------------------------\n");
    }

    // 釋放系統資源
    cfe_vec_frees(&mpk, &msk, NULL);
    cfe_ddh_free(&scheme);
    mpz_clear(bound);

    printf("Done. You can now view the .pgm files to compare plaintext and ciphertext.\n");
    return EXIT_SUCCESS;
}
