#include "core/contracts.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cstdio>
#include <memory>
#include "mercan_tokenizer.h"
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using IDs=std::vector<int64_t>;
struct Unit { IDs roots,morphs; };
static constexpr int64_t LEX=gulec::V4::lexical_vocab, MORPH=gulec::V4::morph_vocab, START=gulec::V4::start, END=gulec::V4::end;
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static std::string hex(const std::string& s){const char* h="0123456789abcdef";std::string o;for(unsigned char c:s){o+=h[c>>4];o+=h[c&15];}return o;}
static std::string unhex(const std::string& s){require(s.size()%2==0,"invalid hex");std::string o;for(size_t i=0;i<s.size();i+=2){auto d=[](char c)->int{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("invalid hex");};o+=char(d(s[i])*16+d(s[i+1]));}return o;}
static IDs parse_ids(const std::string& s){std::istringstream is(s);IDs a;int64_t x;while(is>>x)a.push_back(x);require(is.eof(),"bad ids");return a;}
static std::string join(const IDs& ids){std::string s;for(auto x:ids){if(!s.empty())s+=' ';s+=std::to_string(x);}return s;}
static std::vector<Unit> parse(const IDs& a){
    std::vector<Unit> units;
    for(size_t i=0;i<a.size();){
        size_t n=1;
        if(a[i]==gulec::V4::start){
            while(i+n<a.size() && n<gulec::V4::max_frame && a[i+n]!=gulec::V4::end)++n;
            require(i+n<a.size() && n<gulec::V4::max_frame,"unterminated V4 frame");
            ++n;
        }
        auto z=gulec::parse_frame(a.data()+i,n);
        units.push_back({IDs(z.roots.begin(),z.roots.begin()+z.root_count),
                         IDs(z.morphs.begin(),z.morphs.begin()+z.morph_count)});
        i+=n;
    }
    return units;
}
static IDs flatten(const Unit& u){
    require(!u.roots.empty() && u.roots.size()<=gulec::V4::max_slots &&
            u.morphs.size()<=gulec::V4::max_slots-u.roots.size(),"invalid slot count");
    gulec::Unit z;
    z.root_count=u.roots.size(); z.morph_count=u.morphs.size();
    for(size_t i=0;i<z.root_count;++i){
        require(gulec::V4::lexical(u.roots[i]),"invalid root ID");
        z.roots[i]=static_cast<int32_t>(u.roots[i]);
    }
    for(size_t i=0;i<z.morph_count;++i){
        require(gulec::V4::morph(u.morphs[i]),"invalid morph ID");
        z.morphs[i]=static_cast<int32_t>(u.morphs[i]);
    }
    IDs out(gulec::V4::max_frame);
    out.resize(gulec::write_frame(z,out.data(),out.size()));
    return out;
}


extern "C" {
void* gulec_nedo_new(const unsigned char*,size_t);
void gulec_nedo_drop(void*);
void gulec_nedo_string_free(char*);
char* gulec_nedo_encode(void*,const unsigned char*,size_t);
char* gulec_nedo_scan(void*,const unsigned char*,size_t);
void* gulec_morph_new();
void gulec_morph_drop(void*);
void gulec_morph_free(char*);
char* gulec_morph_realize(void*,const unsigned char*,size_t);
char* gulec_morph_analyze(void*,const unsigned char*,size_t);
int gulec_sha256_equal(const unsigned char*,size_t,const char*);
}
#include "preview_codec.hpp"
namespace {
thread_local std::string error;
const char*last(){return error.c_str();}
template<class T,class F>T guard(T failure,F f){error.clear();try{return f();}catch(const std::exception&e){error=e.what();return failure;}catch(...){error="unknown preview tokenizer error";return failure;}}
std::string asset(const mercan_metadata_v1*m,const char*key,const char*sha){
    require(m&&m->struct_size>=offsetof(mercan_metadata_v1,get_bytes)+sizeof(m->get_bytes)&&m->get_bytes,"metadata byte-array callback unavailable");
    size_t n=0;auto p=m->get_bytes(m,key,&n);
    require(p&&n>0&&n<=8*1024*1024,"missing or invalid tokenizer asset");
    require(gulec_sha256_equal(p,n,sha)==1,"tokenizer asset SHA256 mismatch");
    return std::string(reinterpret_cast<const char*>(p),n);
}
int validate(const mercan_metadata_v1*m,char*e,size_t cap){
    auto a=m&&m->get_string?m->get_string(m,"general.architecture"):nullptr;
    auto t=m&&m->get_string?m->get_string(m,"mercan.tokenizer.type"):nullptr;
    auto s=m&&m->get_string?m->get_string(m,"mercan.tokenizer.surface_vocab_sha256"):nullptr;
    auto h=m&&m->get_string?m->get_string(m,"mercan.tokenizer.morph_contract_sha256"):nullptr;
    if(a&&t&&s&&h&&!std::strcmp(a,"gulec-vmtp")&&!std::strcmp(t,"gulec_mixed_root_control_v4")&&!std::strcmp(s,"72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600")&&!std::strcmp(h,"46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1"))return 0;
    if(e&&cap)std::snprintf(e,cap,"preview accepts only the pinned Gulec V4 tokenizer assets");return -1;
}
struct State{
    Codec codec;
    std::string prompt;
    std::vector<mercan_program_v1> frames;
    State(const mercan_metadata_v1*m):codec(
      asset(m,"mercan.tokenizer.gulec.pieces.tsv","799ab6cd412c3d8ab921b4cc477de3b4eb5be370d5cdf2ad2c590affbaa1f637"),
      asset(m,"mercan.tokenizer.gulec.morph.tsv","7e251e39e036a1359b94d7a9392a181c0fdf0a4af9eacd621cf64c0f2af40f86"),
      asset(m,"mercan.tokenizer.gulec.unicode.tsv","c2bcede242cfc37fa18ef43f50caf87d944a1093ee8624465aed9baadef5ebc6"),
      asset(m,"mercan.tokenizer.surface_vocab","72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600")){}
};
mercan_program_v1 frame(const IDs& ids){require(!ids.empty()&&ids.size()<=MERCAN_PROGRAM_MAX_IDS,"invalid program length");mercan_program_v1 p{};p.count=uint32_t(ids.size());for(size_t i=0;i<ids.size();++i)p.ids[i]=int32_t(ids[i]);return p;}
void*open(const mercan_metadata_v1*m){return guard<void*>(nullptr,[&]{return static_cast<void*>(new State(m));});}
void close(void*p){delete static_cast<State*>(p);}
int32_t encode(void*p,const char*text,size_t n,mercan_program_v1*out,int32_t capacity){return guard<int32_t>(-1,[&]{
    require(p&&(text||!n)&&n<=1024*1024&&capacity>=0,"invalid encode arguments");
    auto&s=*static_cast<State*>(p);std::string raw(text?text:"",n);
    if(s.frames.empty()||raw!=s.prompt){
        auto ids=s.codec.encode(raw);auto units=parse(ids);
        require(units.size()<65536,"program count limit");
        std::vector<mercan_program_v1> frames;frames.reserve(units.size()+1);frames.push_back(frame({1}));
        for(const auto&u:units)frames.push_back(frame(flatten(u)));
        s.prompt=std::move(raw);s.frames=std::move(frames);
    }
    auto count=int32_t(s.frames.size());
    if(out&&capacity>=count)std::copy(s.frames.begin(),s.frames.end(),out);
    return count;
});}
int32_t realize(void*p,const mercan_program_v1*pred,mercan_program_v1*accepted,char*out,int32_t cap){return guard<int32_t>(-1,[&]{
    require(p&&pred&&accepted&&out&&cap>0&&pred->count>0&&pred->count<=MERCAN_PROGRAM_MAX_IDS,"invalid realize arguments");
    auto&s=*static_cast<State*>(p);IDs ids(pred->ids,pred->ids+pred->count);
    auto units=parse(ids);require(units.size()==1,"expected one program");auto u=units[0];
    auto q=s.codec.decode(ids);
    if(!q.first){require(!u.morphs.empty(),"invalid lexical realization");u.morphs.clear();ids=flatten(u);q=s.codec.decode(ids);}
    require(q.first&&!q.second.empty()&&q.second.size()<=size_t(cap),"realization failed or buffer too small");
    *accepted=frame(ids);std::memcpy(out,q.second.data(),q.second.size());return int32_t(q.second.size());
});}
const mercan_program_tokenizer_v1 OPS={1,sizeof(mercan_program_tokenizer_v1),open,close,encode,realize,last};
const mercan_tokenizer_v1 TOKENIZER={MERCAN_TOKENIZER_ABI_VERSION,sizeof(mercan_tokenizer_v1),"gulec_v4_native017_preview","Gulec V4 native 0.17 preview",MERCAN_TOKENIZER_BUILTIN|MERCAN_TOKENIZER_PROGRAM_V1|MERCAN_TOKENIZER_PREVIEW,nullptr,validate,nullptr,nullptr,nullptr,nullptr,&OPS};
}
void mercan_register_gulec_preview_tokenizer(){(void)mercan_tokenizer_register_v1(&TOKENIZER);}
