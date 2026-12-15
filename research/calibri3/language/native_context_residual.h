/* C3P4: learned causal attention pooled generative residual, secondary only.
 * Included after the shared norm/project definitions. Original pointer stays unchanged. */
static int residual_apply(const C3Copy *p,const float *context,size_t t,float *logits){
    const uint16_t *d=p->residual;
    float x[WIDTH],mean[WIDTH]={0},query[WIDTH],q[32],k[32],pool[WIDTH]={0},z[32];
    float *a=malloc(t*sizeof(float));if(!a)return 1;
    for(size_t i=0;i<t;i++){norm(context+i*WIDTH,x);for(unsigned j=0;j<WIDTH;j++)mean[j]+=x[j]/(float)t;}
    norm(context+(t-1)*WIDTH,query);
    for(unsigned j=0;j<WIDTH;j++)query[j]-=mean[j];
    project(d,query,q);float mx=-INFINITY,sum=0;
    for(size_t i=0;i<t;i++){norm(context+i*WIDTH,x);project(d+32*WIDTH,x,k);
        float v=0;for(unsigned j=0;j<32;j++)v+=q[j]*k[j];
        a[i]=v/sqrtf(32.f);mx=fmaxf(mx,a[i]);}
    for(size_t i=0;i<t;i++){a[i]=expf(a[i]-mx);sum+=a[i];}
    for(size_t i=0;i<t;i++){norm(context+i*WIDTH,x);for(unsigned j=0;j<WIDTH;j++)pool[j]+=a[i]/sum*x[j];}
    free(a);for(unsigned j=0;j<WIDTH;j++)pool[j]-=mean[j];
    project(d+64*WIDTH,pool,z);
    for(unsigned j=0;j<32;j++)z[j]=tanhf(z[j]+q[j]);
    const uint16_t *r=d+96*WIDTH;
    for(unsigned i=0;i<p->residual_count;i++,r+=34){float v=half(r[33]);for(unsigned j=0;j<32;j++)v+=half(r[j+1])*z[j];logits[r[0]]+=v;if(!isfinite(logits[r[0]]))return 2;}
    return 0;
}
