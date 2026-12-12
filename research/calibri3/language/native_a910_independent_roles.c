/* A9.10a: bounded independent role queries; explicit frozen basis.
 * Layout: features[t,320], values[t,32], arcs[8,t], basis[32,320],
 * query[8,32], gain[8], out[32]. No persistent model mutation.
 */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
int a910_independent_roles(const float *features,const float *values,const float *arcs,
    size_t t,const float *basis,const float *query,const float *gain,float *out){
    if(t<2 || t>8192)return 1;
    double q[8][32],gm[8],km[32]={0},vm[32]={0},ctx[8][32]={{0}};
    int active=0;
    for(unsigned r=0;r<8;r++){
        if(!isfinite(gain[r]))return 2;
        gm[r]=tanh((double)gain[r]);active|=gain[r]!=0.f;
        double norm=0.;
        for(unsigned j=0;j<32;j++){double x=query[r*32+j];if(!isfinite(x))return 2;norm+=x*x;}
        norm=fmax(sqrt(norm),1e-6);
        for(unsigned j=0;j<32;j++)q[r][j]=query[r*32+j]/norm;
    }
    memset(out,0,32*sizeof(float));
    if(!active)return 0;
    double *keys=calloc(t*33,sizeof(double));if(!keys)return 3;
    double *score=keys+t*32;
    int rc=0;
    for(size_t i=0;i<t;i++){
        const float *f=features+i*320;double m=0.,v=0.,x[320];
        for(unsigned j=0;j<320;j++)m+=f[j];m/=320.;
        for(unsigned j=0;j<320;j++){x[j]=f[j]-m;v+=x[j]*x[j];}
        double scale=1./sqrt(v/320.+1e-5);
        for(unsigned k=0;k<32;k++){
            double s=0.;
            for(unsigned j=0;j<320;j++)s+=x[j]*basis[k*320+j];
            keys[i*32+k]=s*scale;km[k]+=s*scale;vm[k]+=values[i*32+k];
        }
    }
    for(unsigned k=0;k<32;k++){km[k]/=t;vm[k]/=t;}
    for(unsigned r=0;r<8;r++){
        const float *a=arcs+r*t;double am=0.,max=-INFINITY,den=0.;
        for(size_t i=0;i<t;i++)am+=a[i];am/=t;
        for(size_t i=0;i<t;i++){
            double e=0.;
            for(unsigned k=0;k<32;k++)e+=(keys[i*32+k]-km[k])*q[r][k];
            score[i]=2.*tanh(e/2.)+.5*tanh(a[i]-am);
            max=fmax(max,score[i]);
        }
        for(size_t i=0;i<t;i++){
            double w=exp(score[i]-max);den+=w;
            for(unsigned j=0;j<32;j++)ctx[r][j]+=w*(values[i*32+j]-vm[j]);
        }
        if(!(den>0.)||!isfinite(den)){rc=4;goto done;}
        for(unsigned j=0;j<32;j++)ctx[r][j]/=den;
    }
    for(unsigned j=0;j<32;j++){
        double m=0.,s=0.;for(unsigned r=0;r<8;r++)m+=ctx[r][j];m/=8.;
        for(unsigned r=0;r<8;r++)s+=gm[r]*(ctx[r][j]-m)/8.;
        out[j]=(float)s;if(!isfinite(out[j])){rc=5;goto done;}
    }
done:
    free(keys);return rc;
}
