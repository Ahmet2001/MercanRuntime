#include "mercan_arch.h"
#include "core/contracts.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
namespace {
static_assert(MERCAN_PROGRAM_MAX_IDS >= gulec::V4::max_frame, "program ABI capacity");
static_assert(MERCAN_GULEC_VMTP_MAX_SLOTS == gulec::V4::max_slots, "unit ABI capacity");
thread_local std::string error;
void need(bool b,const char*m){if(!b)throw std::runtime_error(m);}
template<class T,class F>T guard(T f,F fn){error.clear();try{return fn();}catch(const std::exception&e){error=e.what();return f;}catch(...){error="unknown Gulec program error";return f;}}
const char*last(){return error.empty()?mercan_gulec_vmtp_last_error():error.c_str();}
int validate(const mercan_metadata_v1*m,char*e,size_t cap){
    auto s=m&&m->get_string?m->get_string(m,"gulec-vmtp.profile"):nullptr;
    auto a=m&&m->get_string?m->get_string(m,"general.architecture"):nullptr;
    if(a&&s&&!std::strcmp(a,"gulec-vmtp")&&!std::strcmp(s,"experimental.cpu.pretokenized.fp32.v1"))return 0;
    if(e&&cap)std::snprintf(e,cap,"unsupported Gulec program profile");return -1;
}
mercan_gulec_vmtp_unit parse(const mercan_program_v1&p){
    auto z=gulec::parse_frame(p.ids,p.count,true);
    mercan_gulec_vmtp_unit u{};
    u.root_count=static_cast<uint32_t>(z.root_count);
    u.morph_count=static_cast<uint32_t>(z.morph_count);
    std::copy_n(z.roots.begin(),z.root_count,u.roots);
    std::copy_n(z.morphs.begin(),z.morph_count,u.morphs);
    return u;
}
mercan_program_v1 flatten(const mercan_gulec_vmtp_unit&u){
    need(u.root_count>0&&u.root_count<=gulec::V4::max_slots&&u.morph_count<=gulec::V4::max_slots-u.root_count,"invalid slot count");
    gulec::Unit z;
    z.root_count=u.root_count; z.morph_count=u.morph_count;
    std::copy_n(u.roots,u.root_count,z.roots.begin());
    std::copy_n(u.morphs,u.morph_count,z.morphs.begin());
    mercan_program_v1 p{};
    p.count=static_cast<uint32_t>(gulec::write_frame(z,p.ids,MERCAN_PROGRAM_MAX_IDS));
    return p;
}
void*open(const char*p,uint32_t n,uint64_t seed){error.clear();auto m=mercan_gulec_vmtp_load(p);if(!m)return nullptr;auto c=mercan_gulec_vmtp_context_create(m,n,seed);mercan_gulec_vmtp_free(m);return c;}
void close(void*p){mercan_gulec_vmtp_context_free(static_cast<mercan_gulec_vmtp_context*>(p));}
int32_t reset(void*p,uint64_t seed){error.clear();return mercan_gulec_vmtp_reset(static_cast<mercan_gulec_vmtp_context*>(p),seed);}
int32_t decode(void*p,const mercan_program_v1*u){return guard<int32_t>(-1,[&]{need(p&&u,"missing program");auto z=parse(*u);return mercan_gulec_vmtp_decode_unit(static_cast<mercan_gulec_vmtp_context*>(p),&z);});}
int32_t predict(void*p,float temp,uint32_t top,mercan_program_v1*u){return guard<int32_t>(-1,[&]{need(p&&u,"missing program");mercan_gulec_vmtp_unit z{};auto rc=mercan_gulec_vmtp_predict(static_cast<mercan_gulec_vmtp_context*>(p),temp,top,&z);if(rc<0)return rc;*u=flatten(z);return 0;});}
uint32_t position(const void*p){return mercan_gulec_vmtp_position(static_cast<const mercan_gulec_vmtp_context*>(p));}
const mercan_program_arch_v1 OPS={1,sizeof(mercan_program_arch_v1),open,close,reset,decode,predict,position,last};
const mercan_architecture_v1 ARCH={MERCAN_ARCH_ABI_VERSION,sizeof(mercan_architecture_v1),"gulec-vmtp","Gulec vMTP","gulec_mixed_root_control_v4",MERCAN_ARCH_BUILTIN|MERCAN_ARCH_PROGRAM_V1,nullptr,validate,nullptr,&OPS};
}
void mercan_register_gulec_program_architecture(){(void)mercan_arch_register_v1(&ARCH);}
