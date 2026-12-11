#include <stdlib.h>
#include <string.h>

int load(const char *src, char **out)
{
    char *buf = malloc(256);
    if (!buf)
        return -1;
    if (strlen(src) >= 256) {
        free(buf);
        goto fail;
    }
    strcpy(buf, src);
    *out = buf;
    return 0;
fail:
    free(buf);
    return -1;
}
