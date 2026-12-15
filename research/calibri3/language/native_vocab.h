/* Append-only tied vocabulary, exact initial FP16 rows reconstructed from
 * legacy codebook rows. Sparse corrections preserve physical migration bits.
 * Initial new rank4 corrections are zero; learned overrides not implemented. */
#ifndef C3_NATIVE_VOCAB_H
#define C3_NATIVE_VOCAB_H
#include "native_bank.h"
#define C3_OLD_VOCAB 49152
#define C3_MAX_NEW 4096
typedef struct {uint8_t *data;size_t bytes;uint32_t count;uint32_t *offset;} C3Vocab;
int vocab_open(C3Vocab *v,const char *path);
void vocab_close(C3Vocab *v);
int vocab_row(const C3Vocab *v,C3Bank *b,unsigned embedding,unsigned row,float *y);
int vocab_scores(const C3Vocab *v,C3Bank *b,unsigned embedding,const float *h,float *out);
#endif
