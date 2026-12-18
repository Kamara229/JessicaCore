#include <fstream>
#include <vector>
#include <algorithm>
#include <atomic>
#include <dlfcn.h>
// Only selected rows are replaced. All misses use the unchanged GGUF row.
struct k25_archive {
    std::vector<uint8_t> data;
    uint32_t width=0,g=0,bits=0,n=0,step=0,k=0;
    std::vector<uint32_t> ids;
    std::vector<uint64_t> offsets;
    std::vector<float> book;
    size_t base=0;
    std::atomic<uint64_t> hits{0},misses{0};
    using decomp_t=size_t(*)(void*,size_t,const void*,size_t);
    decomp_t decomp=nullptr;
    template<class T> T get(size_t pos) {
        GGML_ASSERT(pos+sizeof(T)<=data.size());T v;std::memcpy(&v,data.data()+pos,sizeof(T));return v;
    }
    explicit k25_archive(const char * path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);GGML_ASSERT(f.good());
        auto len=f.tellg();GGML_ASSERT(len>28 && len<1073741824);
        data.resize((size_t)len);f.seekg(0);f.read((char*)data.data(),len);GGML_ASSERT(f.good());
        GGML_ASSERT(std::memcmp(data.data(),"K25P",4)==0);
        width=get<uint32_t>(4);g=get<uint32_t>(8);bits=get<uint32_t>(12);n=get<uint32_t>(16);step=get<uint32_t>(20);k=get<uint32_t>(24);
        GGML_ASSERT(width==160 && (g==40||g==80||g==160) && (bits==7||bits==8) && k==(1u<<bits) && n>0 && step==256);
        size_t pos=28;for(uint32_t i=0;i<2*k;i++,pos+=2)book.push_back(GGML_FP16_TO_FP32(get<uint16_t>(pos)));
        for(uint32_t i=0;i<n;i++,pos+=4)ids.push_back(get<uint32_t>(pos));
        GGML_ASSERT(std::is_sorted(ids.begin(),ids.end()) && std::adjacent_find(ids.begin(),ids.end())==ids.end());
        for(uint32_t i=0;i<=(n+step-1)/step;i++,pos+=8)offsets.push_back(get<uint64_t>(pos));
        base=pos;GGML_ASSERT(offsets.front()==0 && offsets.back()==data.size()-base && std::is_sorted(offsets.begin(),offsets.end()));
        void * lib=dlopen("libzstd.so.1",RTLD_NOW|RTLD_LOCAL);GGML_ASSERT(lib);
        decomp=(decomp_t)dlsym(lib,"ZSTD_decompress");GGML_ASSERT(decomp);
    }
    ~k25_archive(){std::fprintf(stderr,"K25_PLE final hits=%llu misses=%llu\n",(unsigned long long)hits.load(),(unsigned long long)misses.load());}
    bool row(uint32_t id,float * out) {
        auto it=std::lower_bound(ids.begin(),ids.end(),id);
        bool hit=it!=ids.end() && *it==id;
        uint64_t count=hit?++hits:++misses;
        if(count==1||count%256==0)std::fprintf(stderr,"K25_PLE %s hits=%llu misses=%llu\n",hit?"hit":"miss",(unsigned long long)hits.load(),(unsigned long long)misses.load());
        if(!hit)return false;
        uint32_t idx=(uint32_t)(it-ids.begin()),block=idx/step,local=idx%step;
        uint32_t rows=std::min(step,n-block*step),groups=rows*width/g;
        size_t scale_bytes=groups*2,raw_size=scale_bytes+(size_t)rows*width/2*bits/8;
        struct slot {uint32_t key=UINT32_MAX;std::vector<uint8_t> raw;};
        static thread_local slot cache[32];
        slot & c=cache[block%32];
        if(c.key!=block){
            c.raw.resize(raw_size);
            GGML_ASSERT(decomp(c.raw.data(),raw_size,data.data()+base+offsets[block],offsets[block+1]-offsets[block])==raw_size);
            c.key=block;
        }
        for(uint32_t j=0;j<width/g;j++){
            uint16_t half;std::memcpy(&half,c.raw.data()+2*(local*width/g+j),2);
            float sc=GGML_FP16_TO_FP32(half);
            for(uint32_t p=0;p<g/2;p++){
                size_t bit=((size_t)local*width/2+j*g/2+p)*bits;
                size_t b=scale_bytes+bit/8;uint32_t v=c.raw[b];
                if(bit%8+bits>8)v|=(uint32_t)c.raw.at(b+1)<<8;
                uint32_t code=(v>>(bit%8))&((1u<<bits)-1);
                out[j*g+2*p]=sc*book[2*code];out[j*g+2*p+1]=sc*book[2*code+1];
            }
        }
        return true;
    }
};
static bool k25_read_row(const char * path,uint32_t id,float * dst){
    static k25_archive a(path);return a.row(id,dst);
}
