#include "mercan_gulec_encoder.h"
#include "model.hpp"
#include "../core/fp32_container.hpp"
#include <c10/cuda/CUDAGuard.h>
#include <mutex>
#include <memory>
#include <limits>

namespace {
constexpr auto CFG=gulec::encoder_v4;
constexpr int64_t D=CFG.width, H=CFG.heads, FF=CFG.feed_forward;
constexpr size_t MAX_CONTEXT=4096, MAX_BATCH_UNITS=131072;
constexpr const char* SURFACE="72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600";
constexpr const char* MORPH="46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1";
thread_local std::string error;
void need(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
template<class T,class F>T guard(T fail,F fn){
    error.clear();try{return fn();}catch(const std::exception&e){error=e.what();}
    catch(...){error="unknown encoder error";}return fail;
}
Map weights(const char* path){
    gulec::Fp32Container c(path,[](gulec::Fp32Container& c){
        auto& s=c.strings;auto& i=c.ints;
        need(s["mercan.format"]=="mercan"&&i["mercan.format_version"]==1&&i["mercan.runtime_abi"]==1,"unsupported Mercan ABI");
        need(s["general.architecture"]=="gulec-encoder"&&s["mercan.model_family"]=="gulec-encoder"&&
             s["gulec-encoder.profile"]=="experimental.cuda.pretokenized.bf16.v1","unsupported encoder profile");
        need(s["mercan.tokenizer.type"]=="gulec_mixed_root_control_v4"&&
             s["mercan.tokenizer.surface_vocab_sha256"]==SURFACE&&s["mercan.tokenizer.morph_contract_sha256"]==MORPH,"encoder tokenizer contract mismatch");
        need(i["general.alignment"]==32&&i["gulec-encoder.embedding_length"]==D&&i["gulec-encoder.block_count"]==CFG.layers&&
             i["gulec-encoder.attention.head_count"]==H&&i["gulec-encoder.feed_forward_length"]==FF&&
             i["gulec-encoder.lexical_vocab"]==CFG.lexical_vocab&&i["gulec-encoder.morph_vocab"]==CFG.morph_vocab,"encoder geometry mismatch");
    });
    Map out;
    auto take=[&](const std::string& name,std::vector<size_t> shape,bool signs=false){
        const auto& t=c.get(name);need(t.shape==shape,"encoder tensor shape mismatch");
        std::vector<int64_t> dims(shape.begin(),shape.end());
        Tensor x;
        if(signs){
            const auto* p=t.i();
            for(size_t j=0;j<t.n;++j)need(p[j]==1||p[j]==-1,"invalid CST sign mask");
            x=at::from_blob(const_cast<int32_t*>(p),dims,at::TensorOptions().dtype(at::kInt)).to(at::kChar);
        }else{
            x=at::from_blob(const_cast<float*>(t.f()),dims,at::TensorOptions().dtype(at::kFloat)).clone();
            need(at::isfinite(x).all().item<bool>(),"nonfinite encoder weights");
        }
        out.emplace(name,std::move(x));
    };
    take("lex_emb_weight",{CFG.lexical_vocab+1,CFG.width});
    take("lex_cst_morph_weight",{CFG.morph_vocab+1,CFG.width});
    take("lex_cst_root_norm_weight",{CFG.width});
    take("lex_cst_out_norm_weight",{CFG.width});
    take("lex_cst_sign_masks",{CFG.max_slots,CFG.width},true);
    for(size_t j=0;j<CFG.layers;++j){
        auto p="backbone_layers_"+std::to_string(j)+"_";
        take(p+"n1_weight",{CFG.width});take(p+"n2_weight",{CFG.width});
        take(p+"qkv_weight",{3*CFG.width,CFG.width});take(p+"o_weight",{CFG.width,CFG.width});
        take(p+"ff1_weight",{CFG.feed_forward,CFG.width});take(p+"ff2_weight",{CFG.width,CFG.feed_forward});
    }
    take("backbone_norm_weight",{CFG.width});
    need(out.size()==c.tensors.size(),"unexpected encoder tensors");
    return out;
}
Input batch(const mercan_gulec_encoder_unit_v1* units,size_t n,const uint32_t* offsets,size_t docs){
    need(units&&offsets&&n>0&&n<=MAX_BATCH_UNITS&&docs>0&&docs<=n,"invalid encoder batch");
    need(offsets[0]==0&&offsets[docs]==n,"invalid document offsets");
    std::vector<int64_t> pos,ri,ro{0},mi,mo{0},inv;
    std::vector<int32_t> cu{0};
    std::map<std::vector<int32_t>,int64_t> dedup;
    pos.reserve(n);inv.reserve(n);
    int64_t maxlen=0;
    for(size_t d=0;d<docs;++d){
        const size_t a=offsets[d],b=offsets[d+1];
        need(a<b&&b<=n&&b-a<=MAX_CONTEXT,"invalid or oversized encoder document");
        maxlen=std::max(maxlen,int64_t(b-a));cu.push_back(int32_t(b));
        for(size_t i=a;i<b;++i){
            const auto& u=units[i];
            need(u.root_count>0&&u.root_count<=CFG.max_slots&&u.morph_count<=CFG.max_slots-u.root_count,"invalid encoder slot count");
            std::vector<int32_t> key;key.reserve(u.root_count+u.morph_count+1);
            for(size_t j=0;j<u.root_count;++j){need(gulec::V4::lexical(u.roots[j]),"invalid encoder root ID");key.push_back(u.roots[j]);}
            key.push_back(-1);
            for(size_t j=0;j<u.morph_count;++j){need(gulec::V4::morph(u.morphs[j]),"invalid encoder morph ID");key.push_back(u.morphs[j]);}
            auto inserted=dedup.emplace(std::move(key),int64_t(dedup.size()));
            if(inserted.second){
                for(size_t j=0;j<u.root_count;++j)ri.push_back(u.roots[j]);
                for(size_t j=0;j<u.morph_count;++j)mi.push_back(int64_t(u.morphs[j])+1); // table row 0 is padding
                ro.push_back(int64_t(ri.size()));mo.push_back(int64_t(mi.size()));
            }
            inv.push_back(inserted.first->second);pos.push_back(int64_t(i-a));
        }
    }
    Input in;in.len=maxlen;
    auto add64=[&](const char* name,const std::vector<int64_t>& v){in.a.emplace(name,at::tensor(v,at::TensorOptions().dtype(at::kLong)));};
    add64("pos",pos);add64("root_ids",ri);add64("root_off",ro);add64("morph_ids",mi);add64("morph_off",mo);add64("lexical_inverse",inv);
    in.a.emplace("cu",at::tensor(cu,at::TensorOptions().dtype(at::kInt)));
    return in;
}
}
struct mercan_gulec_encoder{
    c10::Device device;
    Net net;
    std::mutex mutex;
    mercan_gulec_encoder(c10::Device d,Map w):device(d),net(std::move(w),true){}
};
extern "C" {
uint32_t mercan_gulec_encoder_api_version(void){return 1;}
const char* mercan_gulec_encoder_last_error(void){return error.c_str();}
mercan_gulec_encoder* mercan_gulec_encoder_load_v1(const char* path,int32_t index){
    return guard<mercan_gulec_encoder*>(nullptr,[&]{
        int count=0;need(cudaGetDeviceCount(&count)==cudaSuccess&&index>=0&&index<count&&index<=127,"requested CUDA device unavailable");
        c10::Device device(c10::kCUDA,static_cast<c10::DeviceIndex>(index));
        c10::cuda::CUDAGuard dg(device);
        c10::InferenceMode inference;
        return new mercan_gulec_encoder(device,weights(path));
    });
}
void mercan_gulec_encoder_free_v1(mercan_gulec_encoder* m){delete m;}
uint32_t mercan_gulec_encoder_size_v1(const mercan_gulec_encoder* m){return m?uint32_t(D):0;}
int32_t mercan_gulec_encoder_embed_v1(mercan_gulec_encoder* m,const mercan_gulec_encoder_unit_v1* units,size_t n,
                                     const uint32_t* offsets,size_t docs,float* output,size_t capacity){
    return guard<int32_t>(-1,[&]{
        need(m&&output&&docs<=capacity/size_t(D),"invalid encoder output buffer");
        std::lock_guard<std::mutex> lock(m->mutex);
        c10::cuda::CUDAGuard dg(m->device);c10::InferenceMode inference;
        auto in=batch(units,n,offsets,docs).device();
        auto y=m->net.run(in).cpu().contiguous();
        need(y.dim()==2&&y.size(0)==int64_t(docs)&&y.size(1)==D&&at::isfinite(y).all().item<bool>(),"invalid encoder output");
        std::memcpy(output,y.data_ptr<float>(),docs*size_t(D)*sizeof(float));
        return 0;
    });
}
}
