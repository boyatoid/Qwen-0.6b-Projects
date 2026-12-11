#include <stdlib.h>
#include <string.h>

struct item { char *key; int value; };

struct item *item_new(const char *key, int value)
{
    struct item *it = malloc(sizeof(*it));
    it->key = strdup(key);
    it->value = value;
    return it;
}
