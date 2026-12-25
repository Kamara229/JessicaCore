#include <fstream>
#include <vector>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <unordered_set>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
struct k35_ple {
    const uint8_t *data;size_t len;
    std::vector<float> book;
    const uint32_t d=4,bits=5;uint32_t n;
    const size_t base=280,rowbytes=27;
    std::atomic<uint64_t> hits{0},misses{0};
    uint32_t get(size_t p){uint32_t v;std::memcpy(&v,data+p,4);return v;}
    explicit k35_ple(const char *path){
        int fd=open(path,O_RDONLY);struct stat st{};
        GGML_ASSERT(fd>=0 && fstat(fd,&st)==0 && st.st_size>=280);
        len=st.st_size;data=(const uint8_t*)mmap(nullptr,len,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        GGML_ASSERT(data!=MAP_FAILED && !std::memcmp(data,"K36D",4) && get(4)==160 && get(8)==4 && get(12)==5 && get(20)==32);
        n=get(16);GGML_ASSERT(n>0 && len==base+rowbytes*n);
        for(size_t p=24;p<base;p+=2){uint16_t h;std::memcpy(&h,data+p,2);book.push_back(GGML_FP16_TO_FP32(h));}
    }
    ~k35_ple(){std::fprintf(stderr,"K35_PLE hits=%llu misses=%llu\n",(unsigned long long)hits.load(),(unsigned long long)misses.load());}
    bool row(uint32_t id,float *out){
        GGML_ASSERT(id<n);
        uint64_t count=++hits;
        if(count==1||count%256==0)std::fprintf(stderr,"K35_PLE hits=%llu misses=0\n",(unsigned long long)count);
        size_t p=base+id*rowbytes;uint16_t h;std::memcpy(&h,data+p,2);float sc=GGML_FP16_TO_FP32(h);
        for(uint32_t j=0;j<160/d;j++){
            size_t bit=j*bits,b=p+2+bit/8;uint32_t v=data[b];
            if(bit%8+bits>8)v|=(uint32_t)data[b+1]<<8;
            uint32_t code=(v>>(bit%8))&((1u<<bits)-1);
            for(uint32_t z=0;z<d;z++)out[j*d+z]=sc*book[code*d+z];
        }
        return true;
    }
};
static bool k35_read(const char *path,uint32_t id,float *out){static k35_ple a(path);return a.row(id,out);}
static void k35_trace(const char *path,uint32_t id){
    static std::mutex mu;static std::unordered_set<uint32_t> seen;
    std::lock_guard<std::mutex> l(mu);
    if(seen.insert(id).second){FILE *f=std::fopen(path,"ab");GGML_ASSERT(f);GGML_ASSERT(std::fwrite(&id,4,1,f)==1);std::fclose(f);}
}

