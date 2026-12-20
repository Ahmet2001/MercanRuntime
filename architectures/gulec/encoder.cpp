#include "mercan.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

namespace {
constexpr int D=512, H=8, HD=64, FF=2048, L=10, R=32001, M=338;
constexpr float EPS=std::numeric_limits<float>::epsilon();
using V=std::vector<float>;
thread_local std::string error;
struct Layer { V n1,n2,qkv,o,ff1,ff2; };
void require(bool ok,const char * message) { if(!ok) throw std::runtime_error(message); }
void read_exact(std::istream & in,void * p,size_t bytes) {
    require(bool(in.read(static_cast<char *>(p),static_cast<std::streamsize>(bytes))),"truncated Gulec artifact");
}
V weights(std::istream & in,size_t count) {
    V a(count); read_exact(in,a.data(),count*sizeof(float));
    for(float x:a) require(std::isfinite(x),"non-finite Gulec weight");
    return a;
}
void rms(float * x,const V & w) {
    float sum=0;
    for(int j=0;j<D;++j) sum+=x[j]*x[j];
    const float s=1.0f/std::sqrt(sum/D+EPS);
    for(int j=0;j<D;++j) x[j]=x[j]*s*w[j];
}
V norm(const V & x,const V & w) {
    V y=x;
    for(size_t i=0;i<y.size();i+=D) rms(y.data()+i,w);
    return y;
}
// PyTorch linear weights are row-major [out,in]. Input and output are [N,dim].
V linear(const V & x,const V & w,int n,int in,int out) {
    V y(size_t(n)*out);
#if defined(__APPLE__)
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,out,in,1.0f,
                x.data(),in,w.data(),in,0.0f,y.data(),out);
#else
    for(int i=0;i<n;++i) for(int j=0;j<out;++j) {
        const float * a=x.data()+size_t(i)*in, * b=w.data()+size_t(j)*in;
        float sum=0;
        for(int k=0;k<in;++k) sum+=a[k]*b[k];
        y[size_t(i)*out+j]=sum;
    }
#endif
    return y;
}
void add(V & a,const V & b) { for(size_t i=0;i<a.size();++i) a[i]+=b[i]; }
void rope(float * x,const float * c,const float * s) {
    for(int j=0;j<HD/2;++j) {
        float a=x[j], b=x[j+HD/2];
        x[j]=a*c[j]-b*s[j]; x[j+HD/2]=b*c[j]+a*s[j];
    }
}
V attention(V & qkv,int n,const V & cosines,const V & sines) {
    for(int i=0;i<n;++i) for(int h=0;h<H;++h) {
        float * q=qkv.data()+size_t(i)*3*D+h*HD;
        rope(q,cosines.data()+size_t(i)*HD/2,sines.data()+size_t(i)*HD/2);
        rope(q+D,cosines.data()+size_t(i)*HD/2,sines.data()+size_t(i)*HD/2);
    }
    V y(size_t(n)*D), scores(n);
    for(int i=0;i<n;++i) for(int h=0;h<H;++h) {
        const float * q=qkv.data()+size_t(i)*3*D+h*HD;
        float max_score=-std::numeric_limits<float>::infinity();
        for(int j=0;j<n;++j) {
            const float * k=qkv.data()+size_t(j)*3*D+D+h*HD;
            float dot=0; for(int a=0;a<HD;++a) dot+=q[a]*k[a];
            scores[j]=dot/8.0f; max_score=std::max(max_score,scores[j]);
        }
        float denom=0;
        for(float & z:scores) { z=std::exp(z-max_score); denom+=z; }
        float * dst=y.data()+size_t(i)*D+h*HD;
        for(int j=0;j<n;++j) {
            const float * v=qkv.data()+size_t(j)*3*D+2*D+h*HD;
            const float p=scores[j]/denom;
            for(int a=0;a<HD;++a) dst[a]+=p*v[a];
        }
    }
    return y;
}
void check_offsets(const uint32_t * off,size_t count,uint32_t n,bool roots) {
    require(off && off[0]==0 && off[n]==count,"invalid Gulec offsets");
    for(uint32_t i=0;i<n;++i) {
        require(off[i]<=off[i+1],"nonmonotonic Gulec offsets");
        if(roots) require(off[i+1]-off[i]>=1 && off[i+1]-off[i]<=64,"root length must be 1..64");
    }
}
}
struct mercan_gulec_model {
    V roots,morphs,root_norm,out_norm,final_norm;
    std::vector<int8_t> signs;
    Layer layers[L];
};
extern "C" {
const char * mercan_gulec_last_error(void) { return error.c_str(); }
mercan_gulec_model * mercan_gulec_load(const char * path) {
    error.clear();
    try {
        require(path && *path,"missing Gulec artifact path");
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE FP32 required");
        uint32_t endian=1; require(*reinterpret_cast<unsigned char *>(&endian)==1,"little-endian host required");
        std::ifstream in(path,std::ios::binary);
        require(bool(in),"cannot open Gulec artifact");
        char magic[8]; read_exact(in,magic,8);
        require(std::memcmp(magic,"GULEC001",8)==0,"unsupported Gulec artifact magic");
        uint32_t geometry[6]; read_exact(in,geometry,sizeof(geometry));
        require(geometry[0]==D && geometry[1]==L && geometry[2]==H &&
                geometry[3]==FF && geometry[4]==R && geometry[5]==M,"incompatible Gulec geometry");
        auto m=std::make_unique<mercan_gulec_model>();
        m->roots=weights(in,size_t(R)*D);
        m->morphs=weights(in,size_t(M)*D);
        m->root_norm=weights(in,D); m->out_norm=weights(in,D);
        m->signs.resize(64*D); read_exact(in,m->signs.data(),m->signs.size());
        for(auto s:m->signs) require(s==1 || s==-1,"invalid Gulec sign mask");
        for(auto & l:m->layers) {
            l.n1=weights(in,D); l.n2=weights(in,D); l.qkv=weights(in,3*D*D);
            l.o=weights(in,D*D); l.ff1=weights(in,FF*D); l.ff2=weights(in,D*FF);
        }
        m->final_norm=weights(in,D);
        require(in.peek()==std::char_traits<char>::eof() && !in.bad(),"unexpected trailing Gulec artifact bytes");
        return m.release();
    } catch(const std::exception & e) { error=e.what(); return nullptr; }
}
void mercan_gulec_free(mercan_gulec_model * m) { delete m; }
int32_t mercan_gulec_encode(const mercan_gulec_model * m,const int32_t * roots,size_t nr,
        const uint32_t * ro,const int32_t * morphs,size_t nm,const uint32_t * mo,
        uint32_t n,float * output,size_t capacity) {
    error.clear();
    try {
        require(m && roots && output && (morphs || nm==0),"null Gulec input");
        require(n>0 && n<=MERCAN_GULEC_MAX_UNITS && capacity>=size_t(n)*D,"invalid Gulec unit/output count");
        require(nr<=size_t(n)*64 && nm<=UINT32_MAX,"invalid Gulec ID count");
        check_offsets(ro,nr,n,true); check_offsets(mo,nm,n,false);
        for(size_t i=0;i<nr;++i) require(roots[i]>=0 && roots[i]<R-1,"root ID outside native vocabulary");
        for(size_t i=0;i<nm;++i) require(morphs[i]>=0 && morphs[i]<M-1,"morph ID outside native vocabulary");
        V x(size_t(n)*D);
        for(uint32_t i=0;i<n;++i) {
            float * y=x.data()+size_t(i)*D;
            for(uint32_t j=ro[i];j<ro[i+1];++j) {
                const float * e=m->roots.data()+size_t(roots[j])*D;
                const int8_t * sign=m->signs.data()+size_t(j-ro[i])*D;
                for(int d=0;d<D;++d) y[d]+=e[d]*sign[d];
            }
            const float rs=1.0f/std::sqrt(float(ro[i+1]-ro[i]));
            for(int d=0;d<D;++d) y[d]*=rs;
            rms(y,m->root_norm);
            if(mo[i+1]>mo[i]) {
                float sum[D]={};
                for(uint32_t j=mo[i];j<mo[i+1];++j) {
                    const float * e=m->morphs.data()+size_t(morphs[j]+1)*D;
                    const float w=1.0f+float(j-mo[i])/16.0f;
                    for(int d=0;d<D;++d) sum[d]+=e[d]*w;
                }
                const float ms=1.0f/std::sqrt(float(mo[i+1]-mo[i]));
                for(int d=0;d<D;++d) y[d]+=sum[d]*ms;
                rms(y,m->out_norm);
            }
        }
        V cosines(size_t(n)*HD/2),sines(cosines.size());
        for(uint32_t i=0;i<n;++i) for(int j=0;j<HD/2;++j) {
            const float phase=float(i)/std::pow(10000.0f,float(2*j)/HD);
            cosines[size_t(i)*HD/2+j]=std::cos(phase);
            sines[size_t(i)*HD/2+j]=std::sin(phase);
        }
        for(const auto & l:m->layers) {
            V qkv=linear(norm(x,l.n1),l.qkv,n,D,3*D);
            add(x,linear(attention(qkv,n,cosines,sines),l.o,n,D,D));
            V z=linear(norm(x,l.n2),l.ff1,n,D,FF);
            for(float & v:z) v=0.5f*v*(1.0f+std::tanh(0.7978845608028654f*(v+0.044715f*v*v*v)));
            add(x,linear(z,l.ff2,n,FF,D));
        }
        x=norm(x,m->final_norm);
        for(float v:x) require(std::isfinite(v),"non-finite Gulec output");
        std::copy(x.begin(),x.end(),output);
        return 0;
    } catch(const std::exception & e) { error=e.what(); return -1; }
}
}
