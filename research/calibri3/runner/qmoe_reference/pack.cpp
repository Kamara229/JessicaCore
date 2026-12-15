// CPU implementation of the original QMoE pair-trie greedy encoder.
#include <cstdint>
extern "C" int pack_verify(const int32_t* trie,const int32_t* dec,const uint8_t* src,int rows,int width,uint16_t* out,int32_t* offsets){
 int n=0;offsets[0]=0;
 for(int r=0;r<rows;r++){
  const auto* x=src+(long)r*width;int cur=65536;
  for(int j=0;j<width;j+=2){
   int pair=x[j]+3*x[j+1];int next=trie[9*cur+pair];
   if(next<0){if(cur==65536)return -1;out[n++]=cur;cur=65536;next=trie[9*cur+pair];}
   if(next<0||next>=65536)return -2;cur=next;
  }
  if(cur!=65536)out[n++]=cur;
  offsets[r+1]=n;int j=0;
  for(int a=offsets[r];a<n;a++){
   uint32_t d0=(uint32_t)dec[2*out[a]],d1=(uint32_t)dec[2*out[a]+1];
   int count=d0&15;if(count<1||count>14)return -3;
   for(int k=0;k<count;k++){
    uint32_t word=k<7?d0:d1;int v=(word>>(4+4*(k%7)))&15;
    if(j+1>=width||x[j]!=(v&3)||x[j+1]!=(v>>2))return -4;j+=2;
   }
  }
  if(j!=width)return -5;
 }
 return n;
}
