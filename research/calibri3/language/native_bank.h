/* Reusable resident C3PK bank, no dense weights. */
#ifndef CALIBRI_C3_BANK_H
#define CALIBRI_C3_BANK_H
#include <stdint.h>
#include <stddef.h>
typedef struct {size_t rows,cols,n;unsigned bits;const uint8_t *codes,*centers,*scales;} C3Matrix;
typedef struct {uint8_t *data;size_t bytes;C3Matrix m[409];float centers[256];float *scales;size_t max_rows;unsigned used[409];} C3Bank;
int c3_open(C3Bank *b,const char *path);
void c3_close(C3Bank *b);
int c3_linear(C3Bank *b,unsigned id,const float *x,float *y,size_t in,size_t out);
int c3_linear_many(C3Bank *b,unsigned id,const float *x,float *y,size_t in,size_t out,size_t t);
int c3_embed(C3Bank *b,unsigned id,unsigned row,float *y,size_t width);
#endif
