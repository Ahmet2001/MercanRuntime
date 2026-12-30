#include "mercan_internal.hpp"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <memory>
#include <chrono>
void mercan_register_nedolm_architecture(){}
void mercan_register_ndsurf004_tokenizer(){}
void mercan_register_lfm3_architecture(){}
void mercan_register_gguf_vocab_tokenizer(){}
using IDs=std::vector<int32_t>;
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
static std::string unhex(const std::string&s){need(s.size()%2==0,"hex");std::string r;for(size_t i=0;i<s.size();i+=2)r+=char(std::stoi(s.substr(i,2),nullptr,16));return r;}
static std::string hex(const std::string&s){const char*d="0123456789abcdef";std::string r;for(unsigned char c:s){r+=d[c>>4];r+=d[c&15];}return r;}
static IDs ids(const std::string&s){std::istringstream in(s);IDs r;int32_t x;while(in>>x)r.push_back(x);need(in.eof(),"invalid IDs");return r;}
static mercan_program_v1 frame(const IDs&v){mercan_program_v1 p{};need(!v.empty()&&v.size()<=MERCAN_PROGRAM_MAX_IDS,"frame");p.count=uint32_t(v.size());std::copy(v.begin(),v.end(),p.ids);return p;}
static bool same(const mercan_program_v1&a,const mercan_program_v1&b){return a.count==b.count&&std::equal(a.ids,a.ids+a.count,b.ids);}
int main(int argc,char**argv){try{
    need(argc==4,"usage: program-sdk-test model parity.tsv trace.tsv");
    auto a=mercan_arch_find_v1("gulec-vmtp");
    auto t=mercan_tokenizer_find_v1("gulec_v4_native017_preview");
    need(a&&(a->flags&MERCAN_ARCH_PROGRAM_V1)&&a->program,"missing architecture provider");
    need(t&&(t->flags&MERCAN_TOKENIZER_PREVIEW)&&t->program,"missing preview tokenizer provider");
    mercan_architecture_v1 olda{};olda.abi_version=1;olda.struct_size=MERCAN_ARCHITECTURE_V1_BASE_SIZE;olda.name="legacy-prefix-test";
    mercan_tokenizer_v1 oldt{};oldt.abi_version=1;oldt.struct_size=MERCAN_TOKENIZER_V1_BASE_SIZE;oldt.name="legacy-prefix-test";
    need(mercan_arch_register_v1(&olda)==0&&mercan_tokenizer_register_v1(&oldt)==0,"legacy registration");
    auto oa=mercan_arch_find_v1(olda.name);auto ot=mercan_tokenizer_find_v1(oldt.name);
    need(oa&&!MERCAN_ARCH_HAS_V1(oa,program)&&!oa->program&&ot&&!MERCAN_TOKENIZER_HAS_V1(ot,program)&&!ot->program,"legacy prefix invalid");
    need(mercan_program_probe(argv[1])==1,"program detection");
    need(!mercan_program_open(argv[1],128,42,nullptr),"unexpected implicit preview");
    std::cout<<"STRICT_GATE "<<mercan_program_last_error()<<std::endl;
    mercan_metadata_probe m;std::string e;need(mercan_metadata_open(argv[1],m,e),e.c_str());
    auto ops=t->program;void*st=ops->open(&m.view);need(st,ops->last_error());
    std::unique_ptr<void,void(*)(void*)> owner(st,ops->close);
    std::ifstream f(argv[2]);need(bool(f),"parity file");
    int total=0,exact=0,roundtrip=0;std::string line;
    while(std::getline(f,line)){
        ++total;std::istringstream in(line);std::string h,g,bpe;std::getline(in,h,'\t');std::getline(in,g,'\t');std::getline(in,bpe,'\t');
        auto raw=unhex(h);int n=ops->encode(st,raw.data(),raw.size(),nullptr,0);need(n>0,ops->last_error());
        std::vector<mercan_program_v1> v(n);need(ops->encode(st,raw.data(),raw.size(),v.data(),n)==n,ops->last_error());
        need(v[0].count==1&&v[0].ids[0]==1,"BOS");IDs flat;std::string realized;
        for(size_t i=1;i<v.size();++i){auto&p=v[i];flat.insert(flat.end(),p.ids,p.ids+p.count);char out[16384];mercan_program_v1 accepted{};
          int rc=ops->realize(st,&p,&accepted,out,sizeof out);need(rc>0,ops->last_error());need(same(p,accepted),"encoded program needed fallback");realized.append(out,size_t(rc));}
        exact+=flat==ids(g);roundtrip+=realized==raw;
    }
    std::cout<<"PREVIEW_TOKENIZER cases="<<total<<" exact_mixed_ids="<<exact<<" byte_roundtrip="<<roundtrip<<std::endl;
    need(total==300&&exact>=213&&roundtrip==total,"preview regression against 0.17 baseline");
    std::ifstream tr(argv[3]);need(bool(tr),"trace file");int traces=0,match=0;size_t units=0;
    while(std::getline(tr,line)){++traces;auto tab=line.find('\t');need(tab!=std::string::npos,"trace");auto raw=unhex(line.substr(0,tab));std::istringstream in(line.substr(tab+1));std::string token,decoded;
      while(std::getline(in,token,';')){if(token.empty())continue;auto p=frame(ids(token));mercan_program_v1 accepted{};char out[16384];int rc=ops->realize(st,&p,&accepted,out,sizeof out);need(rc>0,ops->last_error());need(same(p,accepted),"historical trace needed fallback");decoded.append(out,size_t(rc));++units;}
      match+=raw==decoded;
    }
    std::cout<<"PREVIEW_TRACES "<<match<<"/"<<traces<<" units="<<units<<std::endl;need(traces==48&&match==48,"preview realization regression");
    owner.reset();
    auto s=mercan_program_open(argv[1],128,42,"gulec_v4_native017_preview");need(s,mercan_program_last_error());
    std::unique_ptr<mercan_program_session,void(*)(mercan_program_session*)> session(s,mercan_program_free);
    const std::string prompt=u8"Türkiye'nin başkenti";
    int n=mercan_program_count(s,prompt.data(),prompt.size());need(n>1,mercan_program_last_error());
    need(mercan_program_prefill(s,prompt.data(),prompt.size(),42)==n,mercan_program_last_error());
    std::string generated;auto start=std::chrono::steady_clock::now();
    int unitsGenerated=0;bool stopped=false;
    auto eos=mercan_metadata_string(&m.view,"gulec-vmtp.eos_supervision")=="first_root_compact_id_2";
    for(int i=0;i<12;++i){char out[16384];int bytes=mercan_program_next(s,0,40,out,sizeof out);need(bytes>=0,mercan_program_last_error());if(bytes==0){need(eos,"unexpected stop on legacy model");need(mercan_program_next(s,0,40,out,sizeof out)==0,"EOS is not sticky");stopped=true;break;}generated.append(out,size_t(bytes));++unitsGenerated;}
    need(mercan_program_position(s)==uint32_t(n+unitsGenerated),"KV position");
    std::cout<<"RAW_TEXT_CPU_SMOKE prompt_units="<<n<<" generated_units="<<unitsGenerated<<" eos_observed="<<stopped<<" elapsed="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" utf8_hex="<<hex(generated)<<std::endl;
    need(mercan_program_reset(s,42)==0&&mercan_program_position(s)==0,"reset");
    char buf[16384];need(mercan_program_next(s,0,40,buf,sizeof buf)==-1,"predict before prefill");
    std::cout<<"PROGRAM_SDK_PREVIEW_PASS (NOT EXACT 0.21 PARITY)"<<std::endl;
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}}
