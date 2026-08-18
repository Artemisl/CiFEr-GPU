#ifndef DLOG_BSGS_CUDA_H
#define DLOG_BSGS_CUDA_H

#include <gmp.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int dlog_bsgs_cuda_batch(mpz_t* x_array, const mpz_t g, const mpz_t* h_array,
                         const mpz_t p, size_t max_steps, size_t batch_size);

#ifdef __cplusplus
}
#endif

#endif
