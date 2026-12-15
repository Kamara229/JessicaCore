#include "native_tokenizer.h"
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv){
 if(argc!=4)return 1;
 C3Tokenizer t; if(tok_open(&t,argv[1]))return 2;
 uint32_t ids[256];size_t n=0;
 int rc=!strcmp(argv[2],"chat")?tok_chat(&t,argv[3],strlen(argv[3]),ids,256,&n):tok_encode(&t,argv[3],strlen(argv[3]),ids,256,&n);
 if(rc)return 3;
 for(size_t i=0;i<n;i++)printf("%u%s",ids[i],i+1==n?"\n":" ");
 tok_close(&t);return 0;
}
