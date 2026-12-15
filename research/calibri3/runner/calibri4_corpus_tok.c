#include "native_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
int main(int argc,char **argv){
 if(argc!=4)return 1;
 C3Tokenizer t;if(tok_open(&t,argv[1]))return 2;
 FILE *f=fopen(argv[2],"rb"),*o=fopen(argv[3],"wb");if(!f||!o)return 3;
 uint32_t count;if(fread(&count,4,1,f)!=1||count>100000||fwrite(&count,4,1,o)!=1)return 4;
 for(uint32_t i=0;i<count;i++){
  uint32_t hdr[2],ids[256];char text[8192];size_t n=0;
  if(fread(hdr,4,2,f)!=2||hdr[0]>1||hdr[1]>sizeof text||fread(text,1,hdr[1],f)!=hdr[1])return 5;
  int rc=hdr[0]?tok_chat(&t,text,hdr[1],ids,256,&n):tok_encode(&t,text,hdr[1],ids,256,&n);
  uint32_t k=rc?0:(uint32_t)n;if(fwrite(&k,4,1,o)!=1||fwrite(ids,4,k,o)!=k)return 6;
 }
 if(fgetc(f)!=EOF||fclose(f)||fclose(o))return 7;tok_close(&t);return 0;
}
