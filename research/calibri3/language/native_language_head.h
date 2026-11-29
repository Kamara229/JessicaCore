/* A trainable compact output residual, not a vocabulary mask.
 * Shared rank32 projection, sparse learned output rows, every other score
 * remains the original native tied-head score. Both slots use same weights. */
#ifndef C3_LANGUAGE_HEAD_H
#define C3_LANGUAGE_HEAD_H
#include <stdint.h>
#include <stddef.h>
#define C3_LANG_RANK 32
typedef struct {uint16_t *data;unsigned count,vocab;size_t bytes;} C3Language;
int language_open(C3Language *p,const char *path,unsigned vocab);
void language_close(C3Language *p);
int language_apply(const C3Language *p,const float *h,float *logits);
#endif
