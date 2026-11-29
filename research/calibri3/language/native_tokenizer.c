#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <zlib.h>
#include "native_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static const char *special[17]={"<|endoftext|>","<|im_start|>","<|im_end|>","<repo_name>","<reponame>","<file_sep>","<filename>","<gh_stars>","<issue_start>","<issue_comment>","<issue_closed>","<jupyter_start>","<jupyter_text>","<jupyter_code>","<jupyter_output>","<jupyter_script>","<empty_output>"};
static unsigned rd16(const unsigned char *p){return p[0]|(unsigned)p[1]<<8;}
static uint32_t rd32(const unsigned char *p){return rd16(p)|(uint32_t)rd16(p+2)<<16;}
static size_t bucket(uint32_t key,size_t mask){return (key*2654435761u^(key>>16))&mask;}
static uint32_t lookup(C3Tokenizer *t,unsigned a,unsigned b){
    uint32_t key=(a<<16)|b;size_t i=bucket(key,t->hash_cap-1);
    while(t->hash[i]){
        unsigned r=t->hash[i]-1;
        if(t->pairs[2*r]==a&&t->pairs[2*r+1]==b)return r;
        i=(i+1)&(t->hash_cap-1);
    }
    return UINT32_MAX;
}
void tok_close(C3Tokenizer *t){
    free(t->pairs);free(t->hash);
    if(t->regex)pcre2_code_free(t->regex);
    if(t->digits)pcre2_code_free(t->digits);
    memset(t,0,sizeof *t);
}
int tok_open(C3Tokenizer *t,const char *path){
    memset(t,0,sizeof *t);FILE *f=fopen(path,"rb");if(!f)return 1;
    unsigned char hdr[12];if(fread(hdr,1,12,f)!=12||memcmp(hdr,"C3TK",4)||rd32(hdr+4)!=1){fclose(f);return 2;}
    unsigned n=rd32(hdr+8);
    if(n<520||n>300000){fclose(f);return 3;}
    unsigned char *raw=malloc(n),*zip=malloc(300000);
    if(!raw||!zip){fclose(f);free(raw);free(zip);return 4;}
    size_t z=fread(zip,1,300000,f);int more=fgetc(f);fclose(f);
    uLongf len=n;int rc=uncompress(raw,&len,zip,z);free(zip);
    if(more!=EOF||rc!=Z_OK||len!=n)goto bad;
    t->vocab=rd32(raw);t->merges=rd32(raw+4);
    if(t->vocab<49152||t->vocab>53248||t->merges!=t->vocab-252||n!=520+4*t->merges)goto bad;
    for(unsigned i=0;i<252;i++)t->id_byte[i]=65535;
    unsigned atoms=0;
    for(unsigned i=0;i<256;i++){
        unsigned k=rd16(raw+8+2*i);t->byte_id[i]=k;
        if(k==65535)continue;
        if(k<17||k>=252||t->id_byte[k]!=65535)goto bad;
        t->id_byte[k]=i;atoms++;
    }
    if(atoms!=235)goto bad;
    t->pairs=malloc(t->merges*4);t->hash_cap=131072;t->hash=calloc(t->hash_cap,4);
    if(!t->pairs||!t->hash)goto bad;
    for(unsigned r=0;r<t->merges;r++){
        unsigned a=rd16(raw+520+4*r),b=rd16(raw+522+4*r);
        if(a<17||b<17||a>=r+252||b>=r+252)goto bad;
        if(lookup(t,a,b)!=UINT32_MAX)goto bad;
        t->pairs[2*r]=a;t->pairs[2*r+1]=b;
        size_t i=bucket((a<<16)|b,t->hash_cap-1);
        while(t->hash[i])i=(i+1)&(t->hash_cap-1);
        t->hash[i]=r+1;
    }
    int error;PCRE2_SIZE off;
    t->regex=pcre2_compile((PCRE2_SPTR)"'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+",PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&error,&off,NULL);
    t->digits=pcre2_compile((PCRE2_SPTR)"\\p{N}",PCRE2_ZERO_TERMINATED,PCRE2_UTF|PCRE2_UCP,&error,&off,NULL);
    if(!t->regex||!t->digits)goto bad;
    free(raw);return 0;
bad:free(raw);tok_close(t);return 5;
}
static int emit(uint32_t id,uint32_t *out,size_t cap,size_t *n){
    if(*n>=cap)return 1;
    out[(*n)++]=id;return 0;
}
static int piece(C3Tokenizer *t,const char *s,size_t n,uint32_t *out,size_t cap,size_t *count){
    if(!n)return 0;
    uint32_t *ids=malloc(n*4);if(!ids)return 2;
    size_t m=0;
    for(size_t i=0;i<n;i++){unsigned k=t->byte_id[(unsigned char)s[i]];if(k!=65535)ids[m++]=k;}
    while(m>=2){
        unsigned rank=UINT32_MAX;
        for(size_t i=0;i+1<m;i++){unsigned r=lookup(t,ids[i],ids[i+1]);if(r<rank)rank=r;}
        if(rank==UINT32_MAX)break;
        size_t j=0;
        for(size_t i=0;i<m;){
            if(i+1<m&&ids[i]==t->pairs[2*rank]&&ids[i+1]==t->pairs[2*rank+1]){ids[j++]=252+rank;i+=2;}
            else ids[j++]=ids[i++];
        }m=j;
    }
    int rc=0;for(size_t i=0;i<m&&!rc;i++)rc=emit(ids[i],out,cap,count);
    free(ids);return rc;
}
static int bytelevel(C3Tokenizer *t,const char *s,size_t n,uint32_t *out,size_t cap,size_t *count){
    if(!n)return 0;
    pcre2_match_data *md=pcre2_match_data_create_from_pattern(t->regex,NULL);if(!md)return 2;
    size_t pos=0;int rc=0;
    while(pos<n){
        int k=pcre2_match(t->regex,(PCRE2_SPTR)s,n,pos,0,md,NULL);
        if(k<0){rc=3;break;}
        PCRE2_SIZE *p=pcre2_get_ovector_pointer(md);
        if(p[0]!=pos||p[1]<=pos){rc=4;break;}
        rc=piece(t,s+pos,p[1]-pos,out,cap,count);
        if(rc)break;pos=p[1];
    }
    pcre2_match_data_free(md);return rc;
}
static int plain(C3Tokenizer *t,const char *s,size_t n,uint32_t *out,size_t cap,size_t *count){
    if(!n)return 0;
    pcre2_match_data *md=pcre2_match_data_create_from_pattern(t->digits,NULL);if(!md)return 2;
    size_t pos=0;int rc=0;
    while(pos<n){
        int k=pcre2_match(t->digits,(PCRE2_SPTR)s,n,pos,0,md,NULL);
        if(k==PCRE2_ERROR_NOMATCH){rc=bytelevel(t,s+pos,n-pos,out,cap,count);break;}
        if(k<0){rc=3;break;}
        PCRE2_SIZE *p=pcre2_get_ovector_pointer(md);
        rc=bytelevel(t,s+pos,p[0]-pos,out,cap,count);
        if(!rc)rc=bytelevel(t,s+p[0],p[1]-p[0],out,cap,count);
        if(rc)break;pos=p[1];
    }
    pcre2_match_data_free(md);return rc;
}
int tok_encode(C3Tokenizer *t,const char *s,size_t n,uint32_t *out,size_t cap,size_t *count){
    if(n>65536)return 1;
    *count=0;size_t start=0,i=0;
    while(i<n){
        int which=-1;size_t match=0;
        if(s[i]=='<')for(unsigned k=0;k<17;k++){
            size_t z=strlen(special[k]);
            if(z>match&&z<=n-i&&!memcmp(s+i,special[k],z)){which=k;match=z;}
        }
        if(which<0){i++;continue;}
        if(plain(t,s+start,i-start,out,cap,count)||emit(which,out,cap,count))return 2;
        i+=match;start=i;
    }
    return plain(t,s+start,n-start,out,cap,count);
}
static int append(char *out,size_t cap,size_t *n,const char *s,size_t len){
    if(len>cap-*n)return 1;memcpy(out+*n,s,len);*n+=len;return 0;
}
static int expand(C3Tokenizer *t,unsigned id,char *out,size_t cap,size_t *n,unsigned depth){
    if(id>=t->vocab||depth>256)return 1;
    if(id<17)return append(out,cap,n,special[id],strlen(special[id]));
    if(id<252){char b=(char)t->id_byte[id];return append(out,cap,n,&b,1);}
    unsigned r=id-252;
    return expand(t,t->pairs[2*r],out,cap,n,depth+1)||expand(t,t->pairs[2*r+1],out,cap,n,depth+1);
}
int tok_decode(C3Tokenizer *t,const uint32_t *ids,size_t n,int skip_special,char *out,size_t cap,size_t *len){
    *len=0;
    for(size_t i=0;i<n;i++)if(!(skip_special&&ids[i]<17)&&expand(t,ids[i],out,cap,len,0))return 1;
    /* Raw ByteLevel bytes, caller may render malformed UTF8 with replacement.
       Test exact bytes separately from UTF8 replacement presentation. */
    return 0;
}
int tok_chat(C3Tokenizer *t,const char *s,size_t n,uint32_t *out,size_t cap,size_t *count){
    const char *a="<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n<|im_start|>user\n";
    const char *b="<|im_end|>\n<|im_start|>assistant\n";
    size_t al=strlen(a),bl=strlen(b);if(n>65536-al-bl)return 1;
    char *buf=malloc(al+n+bl);if(!buf)return 2;
    memcpy(buf,a,al);memcpy(buf+al,s,n);memcpy(buf+al+n,b,bl);
    int rc=tok_encode(t,buf,al+n+bl,out,cap,count);free(buf);return rc;
}
