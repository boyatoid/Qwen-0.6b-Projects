#include <stdlib.h>
#include <stdio.h>

struct conn { int fd; char *name; };

void close_conn(struct conn *c)
{
    fprintf(stderr, "closed %s (fd %d)\n", c->name, c->fd);
    free(c->name);
    free(c);
}
