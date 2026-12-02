#include "buffer.h"
#include <stdlib.h>

#define BUF_MAX 1024

struct buffer {
    char *data;
    size_t len;
};

typedef struct {
    int x;
} point_t;

/* Allocate a buffer. */
static struct buffer *buffer_new(size_t len) {
    struct buffer *b = malloc(sizeof(*b));
    b->len = len;
    return b;
}

void buffer_free(struct buffer *b) {
    free(b->data);
    free(b);
}
