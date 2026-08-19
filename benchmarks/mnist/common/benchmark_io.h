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

static inline void benchmark_write_exact(
    const void *buffer,
    size_t element_size,
    size_t element_count,
    FILE *stream,
    const char *description)
{
    if (element_count == 0) {
        return;
    }

    size_t count = fwrite(buffer, element_size, element_count, stream);
    if (count != element_count) {
        fprintf(stderr,
                "Failed to write %s: expected %zu item(s), wrote %zu\n",
                description, element_count, count);
        exit(EXIT_FAILURE);
    }
}

static inline void benchmark_seek(
    FILE *stream,
    long offset,
    int origin,
    const char *description)
{
    if (fseek(stream, offset, origin) != 0) {
        perror(description);
        exit(EXIT_FAILURE);
    }
}

static inline long benchmark_tell(
    FILE *stream,
    const char *description)
{
    long offset = ftell(stream);

    if (offset < 0) {
        perror(description);
        exit(EXIT_FAILURE);
    }

    return offset;
}

static inline void *benchmark_malloc(
    size_t size,
    const char *description)
{
    void *memory = malloc(size == 0 ? 1 : size);

    if (memory == NULL) {
        fprintf(stderr, "Failed to allocate memory for %s (%zu bytes)\n",
                description, size);
        exit(EXIT_FAILURE);
    }

    return memory;
}

#endif
