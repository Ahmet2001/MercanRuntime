#include "mercan_internal.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
thread_local std::string error;
void need(bool ok,const char *msg){if(!ok)throw std::runtime_error(msg);}
void checked(int rc,const char*(*last)(),const char *fallback){if(rc<0){const char* e=last?last():nullptr;throw std::runtime_error(e&&*e?e:fallback);}}
void *opened(void *p,const char*(*last)(),const char *fallback){if(!p)checked(-1,last,fallback);return p;}
template<class T,class F>T guard(T fail,F f){error.clear();try{return f();}catch(const std::exception&e){error=e.what();return fail;}catch(...){error="unknown program session error";return fail;}}
void metadata(const char *path,mercan_metadata_probe&m){
    std::string e;need(path&&*path,"empty model path");
    if(!mercan_metadata_open(path,m,e))throw std::runtime_error(e);
    need(mercan_metadata_string(&m.view,"mercan.format")=="mercan" &&
         m.view.get_i64(&m.view,"mercan.format_version",-1)==1 &&
         m.view.get_i64(&m.view,"mercan.runtime_abi",-1)==1,"unsupported Mercan format/ABI");
}
const mercan_architecture_v1 *arch_of(const mercan_metadata_v1*m){
    return mercan_arch_find_v1(mercan_metadata_string(m,"general.architecture").c_str());
}
bool program_arch(const mercan_architecture_v1*a){
    return a&&(a->flags&MERCAN_ARCH_PROGRAM_V1)&&MERCAN_ARCH_HAS_V1(a,program)&&a->program;
}
void frame(const mercan_program_v1& p){need(p.count>0&&p.count<=MERCAN_PROGRAM_MAX_IDS,"invalid program frame");}
}
struct mercan_program_session{
    const mercan_program_arch_v1*a=nullptr;
    const mercan_program_tokenizer_v1*t=nullptr;
    void *engine=nullptr,*codec=nullptr;
    uint32_t capacity=0;
    bool ready=false,finished=false,gulec_eos=false;
    ~mercan_program_session(){if(engine)a->close(engine);if(codec)t->close(codec);}
    std::vector<mercan_program_v1> encode(const char *text,size_t n){
        need(text||!n,"missing text");need(n<=1024*1024,"prompt exceeds one MiB");
        const int32_t count=t->encode(codec,text,n,nullptr,0);
        checked(count,t->last_error,"tokenizer count failed");
        need(count>0&&count<=65536,"invalid/excessive program count");
        std::vector<mercan_program_v1> v(static_cast<size_t>(count));
        const int32_t actual=t->encode(codec,text,n,v.data(),count);
        checked(actual,t->last_error,"tokenizer encode failed");
        need(actual==count,"unstable tokenizer program count");
        for(const auto&p:v)frame(p);
        return v;
    }
};
extern "C"{
const char *mercan_program_last_error(){return error.c_str();}
int32_t mercan_program_probe(const char*path){return guard<int32_t>(-1,[&]{mercan_metadata_probe m;metadata(path,m);return program_arch(arch_of(&m.view))?1:0;});}
mercan_program_session *mercan_program_open(const char*path,uint32_t capacity,uint64_t seed,const char*preview){
    return guard<mercan_program_session*>(nullptr,[&]{
        need(capacity>1&&capacity<=4096,"program context capacity must be 2..4096");
        mercan_metadata_probe m;metadata(path,m);auto arch=arch_of(&m.view);
        need(program_arch(arch),"architecture has no native program provider");
        char detail[512]={};if(arch->validate&&arch->validate(&m.view,detail,sizeof detail))throw std::runtime_error(detail[0]?detail:"architecture validation failed");
        auto declared=mercan_metadata_string(&m.view,"mercan.tokenizer.type");
        if(declared.empty()&&arch->default_tokenizer)declared=arch->default_tokenizer;
        bool alternative=preview&&*preview;
        auto name=alternative?std::string(preview):declared;
        auto tok=mercan_tokenizer_find_v1(name.c_str());
        need(tok&&(tok->flags&MERCAN_TOKENIZER_PROGRAM_V1)&&MERCAN_TOKENIZER_HAS_V1(tok,program)&&tok->program,"model-declared structured tokenizer is not installed");
        need(alternative?bool(tok->flags&MERCAN_TOKENIZER_PREVIEW):!(tok->flags&MERCAN_TOKENIZER_PREVIEW),"preview tokenizer requires explicit override");
        std::memset(detail,0,sizeof detail);
        need(!alternative||tok->validate,"preview provider must validate model contract");
        if(tok->validate&&tok->validate(&m.view,detail,sizeof detail))throw std::runtime_error(detail[0]?detail:"tokenizer validation failed");
        auto a=arch->program;auto t=tok->program;
        need(a->abi_version==1&&a->struct_size>=sizeof(*a)&&a->open&&a->close&&a->reset&&a->decode&&a->predict&&a->position,"invalid program architecture ABI");
        need(t->abi_version==1&&t->struct_size>=sizeof(*t)&&t->open&&t->close&&t->encode&&t->realize,"invalid program tokenizer ABI");
        auto s=std::make_unique<mercan_program_session>();s->a=a;s->t=t;s->capacity=capacity;
        s->gulec_eos=mercan_metadata_string(&m.view,"general.architecture")=="gulec-vmtp" &&
            mercan_metadata_string(&m.view,"gulec-vmtp.eos_supervision")=="first_root_compact_id_2";
        s->codec=opened(t->open(&m.view),t->last_error,"tokenizer open failed");
        s->engine=opened(a->open(path,capacity,seed),a->last_error,"program model open failed");
        return s.release();
    });
}
void mercan_program_free(mercan_program_session*s){delete s;}
int32_t mercan_program_count(mercan_program_session*s,const char*t,size_t n){return guard<int32_t>(-1,[&]{need(s,"missing session");return int32_t(s->encode(t,n).size());});}
int32_t mercan_program_reset(mercan_program_session*s,uint64_t seed){return guard<int32_t>(-1,[&]{need(s,"missing session");s->ready=false;s->finished=false;checked(s->a->reset(s->engine,seed),s->a->last_error,"reset failed");return 0;});}
int32_t mercan_program_prefill(mercan_program_session*s,const char*t,size_t n,uint64_t seed){return guard<int32_t>(-1,[&]{
    need(s,"missing session");s->ready=false;s->finished=false;auto v=s->encode(t,n);need(v.size()<s->capacity,"prompt leaves no generation capacity");
    checked(s->a->reset(s->engine,seed),s->a->last_error,"reset failed");
    for(const auto&p:v)checked(s->a->decode(s->engine,&p),s->a->last_error,"prefill failed");
    s->ready=true;return int32_t(v.size());
});}
uint32_t mercan_program_position(const mercan_program_session*s){return s?s->a->position(s->engine):0;}
int32_t mercan_program_next(mercan_program_session*s,float temp,uint32_t top,char*out,int32_t cap){return guard<int32_t>(-1,[&]{
    need(s&&s->ready&&out&&cap>=16384,"session not ready or output buffer smaller than 16 KiB");
    if(s->finished||s->a->position(s->engine)>=s->capacity)return 0;
    mercan_program_v1 predicted{},accepted{};
    checked(s->a->predict(s->engine,temp,top,&predicted),s->a->last_error,"program prediction failed");frame(predicted);
    // The Güleç EOS singleton is terminal, not a tokenizer program.
    // Keep terminal sticky until reset/prefill and do not mutate the KV cache.
    if(s->gulec_eos&&predicted.count==1&&predicted.ids[0]==2){s->finished=true;return 0;}
    int32_t n=s->t->realize(s->codec,&predicted,&accepted,out,cap);
    checked(n,s->t->last_error,"program realization failed");need(n>0&&n<=cap,"invalid realization byte count");frame(accepted);
    checked(s->a->decode(s->engine,&accepted),s->a->last_error,"commit program failed");
    return n;
});}
}
