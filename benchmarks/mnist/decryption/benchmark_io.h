#ifndef CIFER_BENCHMARK_IO_H
#define CIFER_BENCHMARK_IO_H

#include <stdio.h>
#include <stdlib.h>

static inline void benchmark_read_exact(
    void *buffer,
    size_t element_size,
    size_t element_count,
    FILE *stream,
    const char *description)
{
    if (element_count == 0) {
        return;
    }

    size_t count = fread(buffer, element_size, element_count, stream);
    if (count != element_count) {
        fprintf(stderr,
                "Failed to read %s: expected %zu item(s), received %zu\n",
                description, element_count, count);
        exit(EXIT_FAILURE);
    }
}

#endif
