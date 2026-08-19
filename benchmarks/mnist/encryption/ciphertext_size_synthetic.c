#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <inttypes.h>
#include <gmp.h>

#include "cifer/innerprod/simple/ddh.h"
#include "cifer/sample/uniform.h"

#define NUM_VECTOR_CONFIGS 4
#define NUM_MODULUS_CONFIGS 4

/*
 * 每組參數執行相同次數的加密。
 *
 * 由於 mpz_out_raw() 使用變動長度的序列化格式，
 * 每一次密文的實際 bytes 可能略有差異。
 * 因此以多次加密後的平均值作為最終結果。
 */
#define NUM_TRIALS 1000

/*
 * modulus length 小於此數值時使用 cfe_ddh_init()；
 * modulus length 大於或等於此數值時使用
 * cfe_ddh_precomp_init()。
 */
#define PRECOMP_THRESHOLD_BITS 1024

/*
 * 十進位 KB：
 *
 * 1 KB = 1000 bytes
 */
#define BYTES_PER_KB 1000.0

/*
 * 3×3、5×5、7×7、10×10 對應的 vector length：
 *
 * 3×3   -> l = 9
 * 5×5   -> l = 25
 * 7×7   -> l = 49
 * 10×10 -> l = 100
 */
static const size_t filter_sizes[NUM_VECTOR_CONFIGS] = {
    3, 5, 7, 10
};

static const size_t vector_lengths[NUM_VECTOR_CONFIGS] = {
    9, 25, 49, 100
};

/*
 * 要測試的 modulus length。
 */
static const size_t modulus_bits[NUM_MODULUS_CONFIGS] = {
    128, 256, 512, 1024
};

/*
 * 儲存每一組實驗結果。
 */
typedef struct {
    uint64_t total_bytes;
    double average_bytes;
    uint64_t minimum_bytes;
    uint64_t maximum_bytes;
} ciphertext_size_result;

/*
 * 建立固定的 plaintext vector。
 *
 * 所有實驗都使用相同的資料生成規則，確保實驗差異主要來自：
 *
 * 1. vector length
 * 2. modulus length
 *
 * 元素範圍設定為 0～255，與 MNIST pixel value 一致。
 */
static void initialize_test_vector(
    cfe_vec *x,
    size_t vector_len
) {
    for (size_t i = 0; i < vector_len; i++) {
        /*
         * 產生固定且可重現的測試值。
         *
         * 不使用隨機 plaintext，避免不同實驗組別的輸入資料
         * 分布不一致。
         */
        unsigned long value =
            (unsigned long)((i * 37UL + 17UL) % 256UL);

        mpz_set_ui(x->vec[i], value);
    }
}

/*
 * 根據 modulus length 選擇 DDH 初始化函式。
 *
 * modulus_len < 1024：
 *     使用一般 cfe_ddh_init()
 *
 * modulus_len >= 1024：
 *     使用 cfe_ddh_precomp_init()
 */
static void initialize_ddh_scheme(
    cfe_ddh *scheme,
    size_t vector_len,
    size_t modulus_len,
    mpz_t bound
) {
    if (modulus_len < PRECOMP_THRESHOLD_BITS) {
        printf(
            "Initialization method: "
            "cfe_ddh_init() for %zu-bit modulus\n",
            modulus_len
        );

        cfe_ddh_init(
            scheme,
            vector_len,
            modulus_len,
            bound
        );
    } else {
        printf(
            "Initialization method: "
            "cfe_ddh_precomp_init() for %zu-bit modulus\n",
            modulus_len
        );

        cfe_ddh_precomp_init(
            scheme,
            vector_len,
            modulus_len,
            bound
        );
    }
}

/*
 * 計算單一 ciphertext 經過 mpz_out_raw() 序列化後的大小。
 *
 * 使用 tmpfile()：
 *
 * 1. 不需要保留大量 binary files
 * 2. 保持和原始程式相同的 mpz_out_raw() 序列化方法
 * 3. 直接測量實際寫出的 bytes
 */
static uint64_t get_serialized_ciphertext_size(
    const cfe_vec *ct
) {
    FILE *tmp = tmpfile();

    if (tmp == NULL) {
        perror("Cannot create temporary file");
        return UINT64_MAX;
    }

    for (size_t k = 0; k < ct->size; k++) {
        size_t written_bytes =
            mpz_out_raw(tmp, ct->vec[k]);

        if (written_bytes == 0) {
            fprintf(
                stderr,
                "Failed to serialize ciphertext element %zu\n",
                k
            );

            fclose(tmp);
            return UINT64_MAX;
        }
    }

    /*
     * 將 buffered data 寫入 temporary file。
     */
    if (fflush(tmp) != 0) {
        perror("Failed to flush temporary file");
        fclose(tmp);
        return UINT64_MAX;
    }

    /*
     * ftell() 回傳目前 file position。
     * 因為資料從檔案開頭寫入，因此這就是檔案大小。
     */
    long file_size = ftell(tmp);

    if (file_size < 0) {
        perror("Failed to obtain ciphertext size");
        fclose(tmp);
        return UINT64_MAX;
    }

    fclose(tmp);

    return (uint64_t)file_size;
}

/*
 * 執行一組 vector length × modulus length 的實驗。
 */
static int run_size_experiment(
    size_t vector_len,
    size_t modulus_len,
    ciphertext_size_result *result
) {
    /*
     * bound = 2^10
     */
    mpz_t bound;
    mpz_init(bound);
    mpz_ui_pow_ui(bound, 2, 10);

    cfe_ddh scheme;
    cfe_ddh encryptor;

    cfe_vec mpk;
    cfe_vec msk;
    cfe_vec x;

    /*
     * 根據 modulus length 選擇：
     *
     * cfe_ddh_init()
     * 或
     * cfe_ddh_precomp_init()
     */
    initialize_ddh_scheme(
        &scheme,
        vector_len,
        modulus_len,
        bound
    );

    /*
     * 初始化並生成 master secret key 與 master public key。
     */
    cfe_ddh_master_keys_init(
        &msk,
        &mpk,
        &scheme
    );

    cfe_ddh_generate_master_keys(
        &msk,
        &mpk,
        &scheme
    );

    /*
     * 初始化 plaintext vector。
     */
    cfe_vec_init(&x, vector_len);
    initialize_test_vector(&x, vector_len);

    /*
     * 建立 encryptor。
     */
    cfe_ddh_copy(&encryptor, &scheme);

    uint64_t total_bytes = 0;
    uint64_t minimum_bytes = UINT64_MAX;
    uint64_t maximum_bytes = 0;

    /*
     * 避免在每次迴圈中重複計算。
     */
    size_t progress_interval = NUM_TRIALS / 10;

    for (size_t trial = 0; trial < NUM_TRIALS; trial++) {
        cfe_vec ct;

        /*
         * 初始化並產生一個 ciphertext。
         */
        cfe_ddh_ciphertext_init(
            &ct,
            &encryptor
        );

        cfe_ddh_encrypt(
            &ct,
            &encryptor,
            &x,
            &mpk
        );

        /*
         * 測量這一個 ciphertext 的實際序列化大小。
         */
        uint64_t ciphertext_bytes =
            get_serialized_ciphertext_size(&ct);

        cfe_vec_free(&ct);

        if (ciphertext_bytes == UINT64_MAX) {
            fprintf(
                stderr,
                "Failed to measure ciphertext size at trial %zu\n",
                trial
            );

            cfe_vec_frees(
                &x,
                &mpk,
                &msk,
                NULL
            );

            cfe_ddh_free(&encryptor);
            cfe_ddh_free(&scheme);
            mpz_clear(bound);

            return -1;
        }

        total_bytes += ciphertext_bytes;

        if (ciphertext_bytes < minimum_bytes) {
            minimum_bytes = ciphertext_bytes;
        }

        if (ciphertext_bytes > maximum_bytes) {
            maximum_bytes = ciphertext_bytes;
        }

        /*
         * 每完成 10% 顯示一次進度。
         */
        if (
            progress_interval > 0 &&
            (
                (trial + 1) % progress_interval == 0 ||
                trial + 1 == NUM_TRIALS
            )
        ) {
            double percentage =
                ((double)(trial + 1) /
                 (double)NUM_TRIALS) * 100.0;

            printf(
                "\rProgress: %6.2f%% (%zu/%d encryptions)",
                percentage,
                trial + 1,
                NUM_TRIALS
            );

            fflush(stdout);
        }
    }

    printf("\n");

    result->total_bytes = total_bytes;

    result->average_bytes =
        (double)total_bytes /
        (double)NUM_TRIALS;

    result->minimum_bytes = minimum_bytes;
    result->maximum_bytes = maximum_bytes;

    /*
     * 釋放 CiFEr 與 GMP 資源。
     */
    cfe_vec_frees(
        &x,
        &mpk,
        &msk,
        NULL
    );

    cfe_ddh_free(&encryptor);
    cfe_ddh_free(&scheme);
    mpz_clear(bound);

    return 0;
}

/*
 * 在終端機輸出平均密文大小表格。
 *
 * 所有數值使用十進位 KB：
 *
 * 1 KB = 1000 bytes
 */
static void print_average_size_table(
    const ciphertext_size_result
        results[NUM_VECTOR_CONFIGS][NUM_MODULUS_CONFIGS]
) {
    printf("\n");
    printf("Average Serialized Ciphertext Size (KB)\n");
    printf("=======================================\n\n");

    printf(
        "| Vector configuration | Vector length | "
        "128-bit | 256-bit | 512-bit | 1024-bit |\n"
    );

    printf(
        "|---------------------:|--------------:|"
        "--------:|--------:|--------:|---------:|\n"
    );

    for (size_t i = 0; i < NUM_VECTOR_CONFIGS; i++) {
        printf(
            "| %zux%zu | %zu ",
            filter_sizes[i],
            filter_sizes[i],
            vector_lengths[i]
        );

        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            double average_kb =
                results[i][j].average_bytes /
                BYTES_PER_KB;

            printf(
                "| %.3f KB ",
                average_kb
            );
        }

        printf("|\n");
    }

    printf("\n");
    printf("Note: 1 KB = 1000 bytes.\n\n");
}

/*
 * 輸出詳細 CSV。
 *
 * 每一列代表一組 vector length × modulus length。
 */
static int write_detailed_csv(
    const char *filename,
    const ciphertext_size_result
        results[NUM_VECTOR_CONFIGS][NUM_MODULUS_CONFIGS]
) {
    FILE *csv = fopen(filename, "w");

    if (csv == NULL) {
        perror("Cannot open detailed CSV file");
        return -1;
    }

    fprintf(
        csv,
        "vector_configuration,"
        "vector_length,"
        "modulus_bits,"
        "initialization_method,"
        "number_of_trials,"
        "total_bytes,"
        "average_ciphertext_bytes,"
        "average_ciphertext_KB,"
        "minimum_ciphertext_bytes,"
        "minimum_ciphertext_KB,"
        "maximum_ciphertext_bytes,"
        "maximum_ciphertext_KB\n"
    );

    for (size_t i = 0; i < NUM_VECTOR_CONFIGS; i++) {
        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            const char *initialization_method;

            if (
                modulus_bits[j] <
                PRECOMP_THRESHOLD_BITS
            ) {
                initialization_method =
                    "cfe_ddh_init";
            } else {
                initialization_method =
                    "cfe_ddh_precomp_init";
            }

            double average_kb =
                results[i][j].average_bytes /
                BYTES_PER_KB;

            double minimum_kb =
                (double)results[i][j].minimum_bytes /
                BYTES_PER_KB;

            double maximum_kb =
                (double)results[i][j].maximum_bytes /
                BYTES_PER_KB;

            fprintf(
                csv,
                "%zux%zu,"
                "%zu,"
                "%zu,"
                "%s,"
                "%d,"
                "%" PRIu64 ","
                "%.6f,"
                "%.6f,"
                "%" PRIu64 ","
                "%.6f,"
                "%" PRIu64 ","
                "%.6f\n",
                filter_sizes[i],
                filter_sizes[i],
                vector_lengths[i],
                modulus_bits[j],
                initialization_method,
                NUM_TRIALS,
                results[i][j].total_bytes,
                results[i][j].average_bytes,
                average_kb,
                results[i][j].minimum_bytes,
                minimum_kb,
                results[i][j].maximum_bytes,
                maximum_kb
            );
        }
    }

    fclose(csv);

    return 0;
}

/*
 * 輸出適合直接繪圖或放入論文表格的矩陣 CSV。
 *
 * 表格內的數值全部是 KB：
 *
 * 1 KB = 1000 bytes
 */
static int write_matrix_csv(
    const char *filename,
    const ciphertext_size_result
        results[NUM_VECTOR_CONFIGS][NUM_MODULUS_CONFIGS]
) {
    FILE *csv = fopen(filename, "w");

    if (csv == NULL) {
        perror("Cannot open matrix CSV file");
        return -1;
    }

    fprintf(
        csv,
        "Vector configuration,Vector length"
    );

    for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
        fprintf(
            csv,
            ",%zu-bit (KB)",
            modulus_bits[j]
        );
    }

    fprintf(csv, "\n");

    for (size_t i = 0; i < NUM_VECTOR_CONFIGS; i++) {
        fprintf(
            csv,
            "%zux%zu,%zu",
            filter_sizes[i],
            filter_sizes[i],
            vector_lengths[i]
        );

        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            double average_kb =
                results[i][j].average_bytes /
                BYTES_PER_KB;

            fprintf(
                csv,
                ",%.6f",
                average_kb
            );
        }

        fprintf(csv, "\n");
    }

    fclose(csv);

    return 0;
}

int main(void) {
    ciphertext_size_result
        results[NUM_VECTOR_CONFIGS][NUM_MODULUS_CONFIGS];

    printf(
        "Ciphertext size experiment\n"
        "==========================\n"
    );

    printf(
        "Number of encryptions per configuration: %d\n",
        NUM_TRIALS
    );

    printf(
        "Precomputation threshold: %d bits\n",
        PRECOMP_THRESHOLD_BITS
    );

    printf(
        "Storage unit: KB, where 1 KB = %.0f bytes\n\n",
        BYTES_PER_KB
    );

    /*
     * 總共有：
     *
     * 4 vector lengths × 4 modulus lengths = 16 組實驗。
     */
    for (size_t i = 0; i < NUM_VECTOR_CONFIGS; i++) {
        for (size_t j = 0; j < NUM_MODULUS_CONFIGS; j++) {
            size_t vector_len =
                vector_lengths[i];

            size_t modulus_len =
                modulus_bits[j];

            printf(
                "\n"
                "--------------------------------------------------\n"
            );

            printf(
                "Testing vector configuration: %zux%zu\n",
                filter_sizes[i],
                filter_sizes[i]
            );

            printf(
                "Vector length: %zu\n",
                vector_len
            );

            printf(
                "Modulus length: %zu bits\n",
                modulus_len
            );

            printf(
                "--------------------------------------------------\n"
            );

            int status = run_size_experiment(
                vector_len,
                modulus_len,
                &results[i][j]
            );

            if (status != 0) {
                fprintf(
                    stderr,
                    "Experiment failed: "
                    "vector length = %zu, "
                    "modulus length = %zu bits\n",
                    vector_len,
                    modulus_len
                );

                return EXIT_FAILURE;
            }

            double total_kb =
                (double)results[i][j].total_bytes /
                BYTES_PER_KB;

            double average_kb =
                results[i][j].average_bytes /
                BYTES_PER_KB;

            double minimum_kb =
                (double)results[i][j].minimum_bytes /
                BYTES_PER_KB;

            double maximum_kb =
                (double)results[i][j].maximum_bytes /
                BYTES_PER_KB;

            printf(
                "Result:\n"
                "  Total size   : %" PRIu64 " bytes\n"
                "  Total size   : %.6f KB\n"
                "  Average size : %.2f bytes\n"
                "  Average size : %.6f KB\n"
                "  Minimum size : %" PRIu64 " bytes\n"
                "  Minimum size : %.6f KB\n"
                "  Maximum size : %" PRIu64 " bytes\n"
                "  Maximum size : %.6f KB\n",
                results[i][j].total_bytes,
                total_kb,
                results[i][j].average_bytes,
                average_kb,
                results[i][j].minimum_bytes,
                minimum_kb,
                results[i][j].maximum_bytes,
                maximum_kb
            );
        }
    }

    /*
     * 終端機輸出 Markdown 格式表格。
     */
    print_average_size_table(results);

    /*
     * 詳細 CSV。
     */
    const char *detailed_csv_filename =
        "ciphertext_size_detailed.csv";

    if (
        write_detailed_csv(
            detailed_csv_filename,
            results
        ) != 0
    ) {
        return EXIT_FAILURE;
    }

    /*
     * 矩陣格式 CSV，方便直接貼入 Excel 或產生圖表。
     */
    const char *matrix_csv_filename =
        "ciphertext_size_table.csv";

    if (
        write_matrix_csv(
            matrix_csv_filename,
            results
        ) != 0
    ) {
        return EXIT_FAILURE;
    }

    printf(
        "Detailed CSV saved to: %s\n",
        detailed_csv_filename
    );

    printf(
        "Matrix CSV saved to: %s\n",
        matrix_csv_filename
    );

    printf(
        "All KB values use the decimal definition: "
        "1 KB = 1000 bytes.\n"
    );

    return EXIT_SUCCESS;
}
