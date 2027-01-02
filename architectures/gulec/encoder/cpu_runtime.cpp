// Standalone CPU FP32 implementation of the signed T-free V4 encoder.
// No CUDA, Torch, tokenizer executable or training dependency.
#include "mercan_gulec_encoder.h"
#include "../core/fp32_container.hpp"
#include "../core/cst.hpp"
extern "C" {
#include <cblas.h>
}
#include <cmath>
#include <memory>
#include <mutex>
#include <limits>
#include <unordered_map>
#include <algorithm>

namespace {
constexpr auto CFG=gulec::encoder_v4;
constexpr int D=512,H=8,K=64,FF=2048,L=10;
constexpr float EPS=1.1920928955078125e-7f;
constexpr const char* SURFACE="72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600";
constexpr const char* MORPH="46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1";
thread_local std::string error;
using V=std::vector<float>;
void need(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
template<class T,class F>T guard(T fail,F f){
    error.clear();try{return f();}catch(const std::exception& e){error=e.what();}
    catch(...){error="unknown CPU encoder error";}return fail;
}
struct Weights {
    gulec::Fp32Container c;
    const float *lex,*morph,*rn,*on,*final_norm;
    const int32_t* signs;
    struct Layer {const float *n1,*n2,*qkv,*o,*f1,*f2;};
    std::vector<Layer> layers;
    explicit Weights(const char* p):c(p,[](gulec::Fp32Container& c){
        auto& s=c.strings;auto& i=c.ints;
        need(s["mercan.format"]=="mercan"&&i["mercan.format_version"]==1&&i["mercan.runtime_abi"]==1,"unsupported ABI");
        need(s["general.architecture"]=="gulec-encoder"&&s["mercan.model_family"]=="gulec-encoder"&&
            s["gulec-encoder.profile"]=="experimental.cuda.pretokenized.bf16.v1","unsupported encoder weight profile");
        need(s["mercan.tokenizer.type"]=="gulec_mixed_root_control_v4"&&s["mercan.tokenizer.surface_vocab_sha256"]==SURFACE&&
            s["mercan.tokenizer.morph_contract_sha256"]==MORPH,"tokenizer mismatch");
        need(i["general.alignment"]==32&&i["gulec-encoder.embedding_length"]==D&&i["gulec-encoder.block_count"]==L&&
            i["gulec-encoder.attention.head_count"]==H&&i["gulec-encoder.feed_forward_length"]==FF&&
            i["gulec-encoder.lexical_vocab"]==32000&&i["gulec-encoder.morph_vocab"]==337,"geometry mismatch");
    }){
        auto get=[&](const std::string& n,std::initializer_list<size_t> sh){
            const float* x=c.f(n,sh);const auto& t=c.get(n);
            for(size_t j=0;j<t.n;++j)need(std::isfinite(x[j]),"nonfinite weight");
            return x;
        };
        lex=get("lex_emb_weight",{32001,D});morph=get("lex_cst_morph_weight",{338,D});
        rn=get("lex_cst_root_norm_weight",{D});on=get("lex_cst_out_norm_weight",{D});
        const auto& t=c.get("lex_cst_sign_masks");
        need(t.shape==std::vector<size_t>({64,D}),"sign mask shape");
        signs=t.i();for(size_t j=0;j<t.n;++j)need(signs[j]==-1||signs[j]==1,"invalid sign mask");
        for(int j=0;j<L;++j){
            auto p="backbone_layers_"+std::to_string(j)+"_";
            layers.push_back({get(p+"n1_weight",{D}),get(p+"n2_weight",{D}),get(p+"qkv_weight",{3*D,D}),
                get(p+"o_weight",{D,D}),get(p+"ff1_weight",{FF,D}),get(p+"ff2_weight",{D,FF})});
        }
        final_norm=get("backbone_norm_weight",{D});
        need(c.tensors.size()==66,"unexpected encoder weights");
    }
};
void rms(float* x,const float* w){
    float sum=0;for(int j=0;j<D;++j)sum+=x[j]*x[j];
    float f=1.f/std::sqrt(sum/D+EPS);
    for(int j=0;j<D;++j)x[j]=x[j]*f*w[j];
}
void linear(const float* x,const float* w,float* y,int n,int in,int out){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,out,in,1.f,x,in,w,in,0.f,y,out);
}
void check_unit(const mercan_gulec_encoder_unit_v1& u){
    need(u.root_count>0&&u.root_count<=64&&u.morph_count<=64-u.root_count,"invalid slot count");
    for(size_t i=0;i<u.root_count;++i)need(gulec::V4::lexical(u.roots[i]),"invalid root ID");
    for(size_t i=0;i<u.morph_count;++i)need(gulec::V4::morph(u.morphs[i]),"invalid morph ID");
}
void compose(const Weights& w,const mercan_gulec_encoder_unit_v1& u,float* y){
    std::fill(y,y+D,0.f);
    for(size_t i=0;i<u.root_count;++i){
        const float* a=w.lex+size_t(u.roots[i])*D;const int32_t* sign=w.signs+i*D;
        for(int j=0;j<D;++j)y[j]+=a[j]*float(sign[j]);
    }
    float inv=1.f/std::sqrt(float(u.root_count));for(int j=0;j<D;++j)y[j]*=inv;
    rms(y,w.rn);
    if(u.morph_count){
        float m[D]={};
        for(size_t i=0;i<u.morph_count;++i){
            const float* a=w.morph+size_t(u.morphs[i]+1)*D;
            for(int j=0;j<D;++j)m[j]+=a[j]*gulec::position_weight(i);
        }
        inv=1.f/std::sqrt(float(u.morph_count));for(int j=0;j<D;++j)y[j]+=m[j]*inv;
        rms(y,w.on);
    }
}
void run_doc(const Weights& w,const mercan_gulec_encoder_unit_v1* u,int n,float* out){
    V x(size_t(n)*D),norm(x.size()),qkv(size_t(n)*3*D),attn(x.size()),tmp(x.size()),
      ff(size_t(n)*FF),q(size_t(n)*K),k(q.size()),v(q.size()),z(q.size()),scores(size_t(n)*n),
      co(size_t(n)*K/2),si(co.size());
    for(int t=0;t<n;++t){
        compose(w,u[t],x.data()+size_t(t)*D);
        for(int j=0;j<K/2;++j){
            float ph=t*std::pow(10000.f,-float(2*j)/K);
            co[size_t(t)*K/2+j]=std::cos(ph);si[size_t(t)*K/2+j]=std::sin(ph);
        }
    }
    for(const auto& l:w.layers){
        norm=x;for(int t=0;t<n;++t)rms(norm.data()+size_t(t)*D,l.n1);
        linear(norm.data(),l.qkv,qkv.data(),n,D,3*D);
        for(int h=0;h<H;++h){
            for(int t=0;t<n;++t){
                const float* a=qkv.data()+size_t(t)*3*D+h*K;
                const float* b=a+D;const float* c=b+D;
                auto p=size_t(t)*K, r=size_t(t)*K/2;
                for(int j=0;j<K/2;++j){
                    q[p+j]=a[j]*co[r+j]-a[j+K/2]*si[r+j];
                    q[p+j+K/2]=a[j+K/2]*co[r+j]+a[j]*si[r+j];
                    k[p+j]=b[j]*co[r+j]-b[j+K/2]*si[r+j];
                    k[p+j+K/2]=b[j+K/2]*co[r+j]+b[j]*si[r+j];
                }
                std::copy(c,c+K,v.data()+p);
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,n,K,0.125f,q.data(),K,k.data(),K,0.f,scores.data(),n);
            for(int t=0;t<n;++t){
                float* a=scores.data()+size_t(t)*n;
                float mx=*std::max_element(a,a+n),sum=0;
                for(int j=0;j<n;++j){a[j]=std::exp(a[j]-mx);sum+=a[j];}
                for(int j=0;j<n;++j)a[j]/=sum;
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,K,n,1.f,scores.data(),n,v.data(),K,0.f,z.data(),K);
            for(int t=0;t<n;++t)std::copy_n(z.data()+size_t(t)*K,K,attn.data()+size_t(t)*D+h*K);
        }
        linear(attn.data(),l.o,tmp.data(),n,D,D);
        for(size_t j=0;j<x.size();++j)x[j]+=tmp[j];
        norm=x;for(int t=0;t<n;++t)rms(norm.data()+size_t(t)*D,l.n2);
        linear(norm.data(),l.f1,ff.data(),n,D,FF);
        for(auto& a:ff)a=.5f*a*(1.f+std::tanh(.7978845608028654f*(a+.044715f*a*a*a)));
        linear(ff.data(),l.f2,tmp.data(),n,FF,D);
        for(size_t j=0;j<x.size();++j)x[j]+=tmp[j];
    }
    std::fill(out,out+D,0.f);
    for(int t=0;t<n;++t){
        float* a=x.data()+size_t(t)*D;rms(a,w.final_norm);
        for(int j=0;j<D;++j)out[j]+=a[j]/float(n);
    }
    float sum=0;for(int j=0;j<D;++j)sum+=out[j]*out[j];
    float inv=1.f/std::max(std::sqrt(sum),1e-12f);
    for(int j=0;j<D;++j){out[j]*=inv;need(std::isfinite(out[j]),"nonfinite CPU embedding");}
}
}
struct mercan_gulec_encoder { Weights w; std::mutex m; explicit mercan_gulec_encoder(const char* p):w(p){} };
extern "C" {
uint32_t mercan_gulec_encoder_api_version(){return 1;}
const char* mercan_gulec_encoder_last_error(){return error.c_str();}
mercan_gulec_encoder* mercan_gulec_encoder_load_v1(const char* p,int32_t device){
    return guard<mercan_gulec_encoder*>(nullptr,[&]{need(device==-1,"CPU SDK requires device=-1");return new mercan_gulec_encoder(p);});
}
void mercan_gulec_encoder_free_v1(mercan_gulec_encoder* p){delete p;}
uint32_t mercan_gulec_encoder_size_v1(const mercan_gulec_encoder* p){return p?D:0;}
int32_t mercan_gulec_encoder_embed_v1(mercan_gulec_encoder* p,const mercan_gulec_encoder_unit_v1* u,size_t n,
 const uint32_t* off,size_t docs,float* out,size_t cap){
    return guard<int32_t>(-1,[&]{
        need(p&&u&&off&&out&&docs>0&&docs<=n&&docs<=cap/D&&n<=131072,"invalid CPU encoder batch");
        need(off[0]==0&&off[docs]==n,"invalid document offsets");
        for(size_t i=0;i<docs;++i)need(off[i]<off[i+1]&&off[i+1]<=n&&off[i+1]-off[i]<=4096,"invalid document length");
        for(size_t j=0;j<n;++j)check_unit(u[j]);
        std::lock_guard<std::mutex> lock(p->m);
        for(size_t i=0;i<docs;++i)run_doc(p->w,u+off[i],int(off[i+1]-off[i]),out+i*D);
        return 0;
    });
}
}
