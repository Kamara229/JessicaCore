/* Exact native byte-level BPE ABI for the physical F08 tokenizer.
 * C3TK compressed payload: vocab, rank-count, byte->ID map, pair table.
 * Merge result ID = 252 + rank; no dense vocabulary strings in memory. */
#ifndef C3_TOKENIZER_H
#define C3_TOKENIZER_H
#include <stddef.h>
#include <stdint.h>
typedef struct {
    uint32_t vocab,merges;
    uint16_t byte_id[256],id_byte[252];
    uint16_t *pairs;
    uint32_t *hash;
    size_t hash_cap;
    void *regex,*digits;
} C3Tokenizer;
int tok_open(C3Tokenizer *t,const char *path);
void tok_close(C3Tokenizer *t);
int tok_encode(C3Tokenizer *t,const char *text,size_t n,uint32_t *ids,size_t cap,size_t *count);
int tok_decode(C3Tokenizer *t,const uint32_t *ids,size_t n,int skip_special,char *out,size_t cap,size_t *len);
int tok_chat(C3Tokenizer *t,const char *text,size_t n,uint32_t *ids,size_t cap,size_t *count);
#endif
