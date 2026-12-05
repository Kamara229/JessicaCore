/* Research scratch only: immutable packed-index cache, no dense weights.
 * Each native process opens exactly one bank; pointers remain stable until exit.
 * Called by the coordinator before OpenMP loops. */
#ifndef C3_TRAIN_INDEX_CACHE_H
#define C3_TRAIN_INDEX_CACHE_H
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
typedef struct {const uint8_t *packed;uint8_t *decoded;size_t n,count;unsigned bits;} TrainIndex;
static TrainIndex train_indices[409];
static size_t train_index_count;
static const uint8_t *train_index_get(const uint8_t *p,size_t n,size_t count,unsigned bits){
    for(size_t i=0;i<train_index_count;i++){
        TrainIndex *e=train_indices+i;
        if(e->packed==p&&e->n==n&&e->count==count&&e->bits==bits)return e->decoded;
    }
    if(train_index_count==409)return NULL;
    uint8_t *d=malloc(count);if(!d)return NULL;
    for(size_t i=0;i<count;i++)d[i]=(uint8_t)code_at(p,n,i,bits);
    train_indices[train_index_count++]=(TrainIndex){p,d,n,count,bits};
    return d;
}
#endif
