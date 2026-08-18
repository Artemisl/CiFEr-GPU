#include <stdio.h>
#include <stdlib.h>

#include <gmp.h>

#include "cifer/innerprod/simple/ddh.h"
#include "cifer/internal/dlog_bsgs_cuda.h"

#define BATCH_SIZE 8

int main(void) {
    const size_t max_steps = 64;
    const unsigned long exponents[BATCH_SIZE] = {
        0, 1, 42, 63, 64, 1024, 4095, 5000
    };

    mpz_t bound;
    mpz_init_set_ui(bound, 1024);

    cfe_ddh scheme;
    cfe_error err = cfe_ddh_init(&scheme, 1, 128, bound);
    if (err != CFE_ERR_NONE) {
        fprintf(stderr, "cfe_ddh_init failed: %d\n", err);
        mpz_clear(bound);
        return EXIT_FAILURE;
    }

    mpz_t h[BATCH_SIZE];
    mpz_t recovered[BATCH_SIZE];

    for (size_t i = 0; i < BATCH_SIZE; i++) {
        mpz_init(h[i]);
        mpz_init(recovered[i]);
        mpz_powm_ui(h[i], scheme.g, exponents[i], scheme.p);
    }

    int gpu_status = dlog_bsgs_cuda_batch(
        recovered,
        scheme.g,
        h,
        scheme.p,
        max_steps,
        BATCH_SIZE
    );

    int failed = 0;

    if (gpu_status != 0) {
        fprintf(stderr, "dlog_bsgs_cuda_batch returned %d\n", gpu_status);
        failed = 1;
    }

    for (size_t i = 0; i < BATCH_SIZE - 1; i++) {
        if (mpz_cmp_ui(recovered[i], exponents[i]) != 0) {
            gmp_fprintf(
                stderr,
                "Case %zu failed: expected %lu, recovered %Zd\n",
                i,
                exponents[i],
                recovered[i]
            );
            failed = 1;
        }
    }

    /*
     * max_steps=64 searches exponents in [0, 64^2).
     * The final exponent, 5000, should therefore not be found.
     */
    if (mpz_cmp_si(recovered[BATCH_SIZE - 1], -1) != 0) {
        gmp_fprintf(
            stderr,
            "Not-found case failed: expected -1, recovered %Zd\n",
            recovered[BATCH_SIZE - 1]
        );
        failed = 1;
    }

    for (size_t i = 0; i < BATCH_SIZE; i++) {
        mpz_clear(h[i]);
        mpz_clear(recovered[i]);
    }

    cfe_ddh_free(&scheme);
    mpz_clear(bound);

    if (failed) {
        return EXIT_FAILURE;
    }

    printf("GPU BSGS batch smoke test passed.\n");
    return EXIT_SUCCESS;
}
