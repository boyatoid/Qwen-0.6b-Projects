#include <stdlib.h>
#include <string.h>
#include <stdint.h>

void *copy_array(const void *src, uint32_t count, uint32_t size)
{
    if (size != 0 && count > UINT32_MAX / size)
        return NULL;
    uint32_t total = count * size;
    void *dst = malloc(total);
    if (!dst)
        return NULL;
    for (uint32_t i = 0; i < count; i++)
        memcpy((char *)dst + (size_t)i * size, (const char *)src + (size_t)i * size, size);
    return dst;
}
