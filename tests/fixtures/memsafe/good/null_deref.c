#include <stdlib.h>
#include <string.h>

struct item { char *key; int value; };

struct item *item_new(const char *key, int value)
{
    struct item *it = malloc(sizeof(*it));
    if (!it)
        return NULL;
    it->key = strdup(key);
    if (!it->key) {
        free(it);
        return NULL;
    }
    it->value = value;
    return it;
}
