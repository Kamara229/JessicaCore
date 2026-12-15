/* Trainable lexical attention residual, never a rule-based copy selector.
 * Every vocabulary score remains eligible; source IDs receive learned
 * context-dependent additive evidence. Separate weights for both slots. */
#ifndef C3_COPY_HEAD_H
#define C3_COPY_HEAD_H
#include <stddef.h>
#include <stdint.h>
#define C3_COPY_RANK 32
typedef struct {uint16_t *data,*residual;size_t bytes;unsigned vocab,mixture,centered,residual_count;} C3Copy;
int copy_open(C3Copy *p,const char *path,unsigned vocab);
void copy_close(C3Copy *p);
int copy_apply(const C3Copy *p,const uint32_t *ids,const float *context,size_t t,const float *h,float *logits,unsigned slot);
#endif
