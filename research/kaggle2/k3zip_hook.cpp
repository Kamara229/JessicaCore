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
struct k35_ple {
    std::vector<uint8_t> data;
    std::vector<uint32_t> ids;
    std::vector<float> book;
    uint32_t d,bits,n,k; size_t base,rowbytes;
    std::atomic<uint64_t> hits{0},misses{0};
    uint32_t get(size_t off){uint32_t x;GGML_ASSERT(off+4<=data.size());std::memcpy(&x,data.data()+off,4);return x;}
    explicit k35_ple(const char *path){
        std::ifstream f(path,std::ios::binary|std::ios::ate);GGML_ASSERT(f.good());
        auto len=f.tellg();GGML_ASSERT(len>24 && len<1073741824);
        data.resize((size_t)len);f.seekg(0);f.read((char*)data.data(),len);GGML_ASSERT(f.good());
        GGML_ASSERT(!std::memcmp(data.data(),"K35P",4) && get(4)==160);
        d=get(8);bits=get(12);n=get(16);k=get(20);
        GGML_ASSERT((d==2||d==4||d==8) && bits>=4 && bits<=8 && k==(1u<<bits) && n>0);
        size_t p=24;
        for(uint32_t i=0;i<d*k;i++,p+=2){uint16_t h;GGML_ASSERT(p+2<=data.size());std::memcpy(&h,data.data()+p,2);book.push_back(GGML_FP16_TO_FP32(h));}
        for(uint32_t i=0;i<n;i++,p+=4)ids.push_back(get(p));
        GGML_ASSERT(std::is_sorted(ids.begin(),ids.end()) && std::adjacent_find(ids.begin(),ids.end())==ids.end());
        base=p;rowbytes=2+((160/d)*bits+7)/8;GGML_ASSERT(base+n*rowbytes==data.size());
    }
    ~k35_ple(){std::fprintf(stderr,"K35_PLE hits=%llu misses=%llu\n",(unsigned long long)hits.load(),(unsigned long long)misses.load());}
    bool row(uint32_t id,float *out){
        auto it=std::lower_bound(ids.begin(),ids.end(),id);
        bool hit=it!=ids.end() && *it==id;
        uint64_t count=hit?++hits:++misses;
        if(count==1||count%256==0)std::fprintf(stderr,"K35_PLE hits=%llu misses=%llu\n",(unsigned long long)hits.load(),(unsigned long long)misses.load());
        if(!hit)return false;
        size_t p=base+(it-ids.begin())*rowbytes;uint16_t h;std::memcpy(&h,data.data()+p,2);float sc=GGML_FP16_TO_FP32(h);
        for(uint32_t j=0;j<160/d;j++){
            size_t bit=j*bits,b=p+2+bit/8;uint32_t v=data[b];
            if(bit%8+bits>8)v|=(uint32_t)data.at(b+1)<<8;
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
