#include <string.h>
#include <stddef.h>

struct pkt { unsigned char len; unsigned char data[64]; };

int read_record(const unsigned char *buf, size_t n, struct pkt *out)
{
    if (n < 1)
        return -1;
    out->len = buf[0];
    if (out->len > sizeof(out->data) || (size_t)out->len > n - 1)
        return -1;
    memcpy(out->data, buf + 1, out->len);
    return out->len;
}
