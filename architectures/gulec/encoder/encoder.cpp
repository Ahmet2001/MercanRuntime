#include <torch/script.h>
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_map>
#include <vector>
using at::Tensor;
using Map=std::unordered_map<std::string,Tensor>;
using Clock=std::chrono::steady_clock;
extern "C" void gulec_cst(const float*,const float*,const float*,const float*,const int8_t*,const int64_t*,const int64_t*,const int64_t*,const int64_t*,float*,int,cudaStream_t);
static void sync(){auto e=cudaDeviceSynchronize();TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));}
static Map load(const std::string& p) {
    auto mod=torch::jit::load(p,c10::Device(c10::kCPU));
    Map out;
    for(const auto& b:mod.named_buffers())out.emplace(b.name,b.value);
    return out;
}
static Tensor rms(Tensor x,const Tensor& w){return x*at::rsqrt(x.square().mean(-1,true)+1.1920928955078125e-7)*w;}
static Tensor flash(const Tensor& q,const Tensor& k,const Tensor& v,const Tensor& cu,int64_t len) {
    static auto op=c10::Dispatcher::singleton().findSchemaOrThrow("aten::_flash_attention_forward","");
    std::vector<c10::IValue> st;
    for(const auto &a:op.schema().arguments()){
        const auto& n=a.name();
        if(n=="query"||n=="q")st.emplace_back(q);
        else if(n=="key"||n=="k")st.emplace_back(k);
        else if(n=="value"||n=="v")st.emplace_back(v);
        else if(n=="cum_seq_q"||n=="cum_seq_k"||n=="cu_seqlens_q"||n=="cu_seqlens_k")st.emplace_back(cu);
        else if(n=="max_q"||n=="max_k"||n=="max_seqlen_q"||n=="max_seqlen_k")st.emplace_back(len);
        else if(n=="dropout_p")st.emplace_back(0.);
        else if(n=="is_causal"||n=="causal"||n=="return_debug_mask")st.emplace_back(false);
        else if(a.default_value().has_value())st.push_back(*a.default_value());
        else TORCH_CHECK(false,"Unknown FlashAttention arg: ",n);
    }
    op.callBoxed(&st);
    return st[0].toTensor();
}
static Tensor rotate(Tensor t,const Tensor& co,const Tensor& si){
    auto a=t.slice(-1,0,32), b=t.slice(-1,32,64);
    return at::cat({a*co-b*si,b*co+a*si},-1).to(at::kBFloat16);
}
struct Input {
    Map a; int64_t len; Tensor gold,hidden;
    Input device() const {
        Input out;out.len=len;
        for(auto& kv:a)out.a.emplace(kv.first,kv.second.to(at::kCUDA));
        return out;
    }
    Tensor get(const std::string& k)const{return a.at(k);}
};
struct Net {
    Map w; bool native; Tensor freq; 
    Net(const std::string& file,bool n):native(n){
        for(auto& kv:load(file)){
            auto t=kv.second.to(at::kCUDA);
            if(kv.first.find("_qkv_weight")!=std::string::npos||kv.first.find("_o_weight")!=std::string::npos||
               kv.first.find("_ff1_weight")!=std::string::npos||kv.first.find("_ff2_weight")!=std::string::npos)t=t.to(at::kBFloat16);
            w.emplace(kv.first,t.contiguous());
        }
        freq=at::pow(10000.,-at::arange(0,64,2,at::TensorOptions().device(at::kCUDA).dtype(at::kFloat))/64.);
    }
    Tensor get(const std::string& k)const{return w.at(k);}
    Tensor lexical(const Input& b)const {
        if(!native)return get("lex_weight").index_select(0,b.get("ids"));
        auto ri=b.get("root_ids"),ro=b.get("root_off"),mi=b.get("morph_ids"),mo=b.get("morph_off");
        auto y=at::empty({ro.numel()-1,512},get("lex_emb_weight").options());
        gulec_cst(get("lex_emb_weight").data_ptr<float>(),get("lex_cst_morph_weight").data_ptr<float>(),
            get("lex_cst_root_norm_weight").data_ptr<float>(),get("lex_cst_out_norm_weight").data_ptr<float>(),
            get("lex_cst_sign_masks").data_ptr<int8_t>(),ri.data_ptr<int64_t>(),ro.data_ptr<int64_t>(),
            mi.data_ptr<int64_t>(),mo.data_ptr<int64_t>(),y.data_ptr<float>(),ro.numel()-1,c10::cuda::getCurrentCUDAStream().stream());
        return y.index_select(0,b.get("lexical_inverse"));
    }
    Tensor hidden(const Input& b)const {
        auto x=lexical(b);
        auto phase=b.get("pos").to(at::kFloat).unsqueeze(-1)*freq.unsqueeze(0);
        auto co=phase.cos().unsqueeze(1),si=phase.sin().unsqueeze(1);
        auto cu=b.get("cu");
        for(int j=0;j<10;j++){
            auto p="backbone_layers_"+std::to_string(j)+"_";
            auto qkv=at::linear(rms(x,get(p+"n1_weight")).to(at::kBFloat16),get(p+"qkv_weight")).reshape({-1,3,8,64});
            auto q=rotate(qkv.select(1,0),co,si).contiguous(), k=rotate(qkv.select(1,1),co,si).contiguous(),v=qkv.select(1,2).contiguous();
            x=x+at::linear(flash(q,k,v,cu,b.len).reshape({-1,512}),get(p+"o_weight"));
            auto a=at::linear(rms(x,get(p+"n2_weight")).to(at::kBFloat16),get(p+"ff1_weight"));
            x=x+at::linear(at::gelu(a,"tanh"),get(p+"ff2_weight"));
        }
        return rms(x,get("backbone_norm_weight"));
    }
    Tensor pool(Tensor h,const Input& b)const {
        auto c=at::cat({at::zeros({1,512},h.options()),h.cumsum(0)},0);
        auto cu=b.get("cu").to(at::kLong);
        auto a=cu.slice(0,0,-1),z=cu.slice(0,1);
        auto y=(c.index_select(0,z)-c.index_select(0,a))/(z-a).to(at::kFloat).unsqueeze(1);
        return y/y.square().sum(-1,true).sqrt().clamp_min(1e-12);
    }
    Tensor run(const Input& b)const {return pool(hidden(b),b);}
};
static Input input(const Map& pack,int i,bool n) {
    Input out;
    std::string p="b"+std::to_string(i)+(n?"_native_":"_bpe_");
    for(auto k:{"pos","cu"})out.a.emplace(k,pack.at(p+k));
    if(n)for(auto k:{"root_ids","root_off","morph_ids","morph_off","lexical_inverse"})out.a.emplace(k,pack.at(p+k));
    else out.a.emplace("ids",pack.at(p+"ids"));
    out.len=pack.at(p+"maxlen").item<int64_t>();
    out.gold=pack.at(p+"gold");out.hidden=pack.at(p+"hidden");return out;
}
static double rel(const Tensor& a,const Tensor& b){return (a-b).norm().item<double>()/std::max(1e-12,b.norm().item<double>());}
static double timeit(const Net& net,const Input& src,bool transfer){
    sync();auto start=Clock::now();
    auto y=transfer?net.run(src.device()).cpu():net.run(src);
    sync();return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
static double pct(std::vector<double> a,double p){std::sort(a.begin(),a.end());return a[std::min(a.size()-1,size_t(std::ceil(p*a.size())-1))];}
int main(int argc,char**argv){
    TORCH_CHECK(argc==2,"usage: mercan-encoder-bench <result dir>");
    c10::InferenceMode guard;
    std::string dir=argv[1];auto pack=load(dir+"/fixtures.pt");
    Net bpe(dir+"/bpe_weights.pt",false),native(dir+"/native_weights.pt",true);
    std::ifstream f(dir+"/meta.tsv");int i,docs,bytes,bpe_count,bp,np;
    std::cout<<std::setprecision(9);
    while(f>>i>>docs>>bytes>>bpe_count>>bp>>np){
        Input host[2]={input(pack,i,false),input(pack,i,true)};
        Input gpu[2]={host[0].device(),host[1].device()};
        const Net* models[2]={&bpe,&native};
        double pe[2],he[2];
        for(int j=0;j<2;j++){
            auto h=models[j]->hidden(gpu[j]);
            auto y=models[j]->pool(h,gpu[j]).cpu();
            auto idx=at::tensor(std::vector<int64_t>{0,h.size(0)/2,h.size(0)-1},at::TensorOptions().dtype(at::kLong)).to(at::kCUDA);
            auto check=h.index_select(0,idx).cpu();
            pe[j]=rel(y,host[j].gold);he[j]=rel(check,host[j].hidden);
            std::cout<<"PARITY "<<i<<" "<<j<<" "<<pe[j]<<" "<<he[j]<<std::endl;
            TORCH_CHECK(at::isfinite(y).all().item<bool>()&&at::isfinite(check).all().item<bool>()&&pe[j]<.015&&he[j]<.025,"Encoder parity gate failed");
            for(int k=0;k<4;k++)models[j]->run(gpu[j]);
        }
        sync();
        std::vector<double> r[2],t[2];
        for(int k=0;k<20;k++)for(int s=0;s<2;s++){
            int j=(s+k)%2;
            r[j].push_back(timeit(*models[j],gpu[j],false));
            t[j].push_back(timeit(*models[j],host[j],true));
        }
        std::cout<<"ROW "<<i<<" "<<docs<<" "<<bytes<<" "<<bpe_count<<" "<<bp<<" "<<np;
        for(int j=0;j<2;j++){
            std::cout<<" "<<pct(r[j],.5)<<" "<<pct(r[j],.95)<<" "<<pct(t[j],.5)<<" "<<pct(t[j],.95)<<" "<<pe[j]<<" "<<he[j];
        }
        std::cout<<std::endl;
    }
    std::cout<<"NATIVE_ENCODER_BENCH_COMPLETE"<<std::endl;
}
