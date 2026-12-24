#include "mercan.h"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
static void need(bool b,const char* detail){if(!b)throw std::runtime_error(detail?detail:"error");}
static int test(const std::filesystem::path& path){try{
    const auto p=path.u8string();
    need(!mercan_gulec_vmtp_load((p+".missing").c_str()),"missing file accepted");
    need(mercan_program_probe(p.c_str())==1,mercan_program_last_error());
    need(!mercan_program_open(p.c_str(),8,42,nullptr),"strict tokenizer gate failed");
    auto m=std::unique_ptr<mercan_gulec_vmtp_model,decltype(&mercan_gulec_vmtp_free)>(
        mercan_gulec_vmtp_load(p.c_str()),mercan_gulec_vmtp_free);
    need(bool(m),mercan_gulec_vmtp_last_error());
    auto c=std::unique_ptr<mercan_gulec_vmtp_context,decltype(&mercan_gulec_vmtp_context_free)>(
        mercan_gulec_vmtp_context_create(m.get(),2,42),mercan_gulec_vmtp_context_free);
    need(bool(c),mercan_gulec_vmtp_last_error());
    m.reset();
    mercan_gulec_vmtp_unit input{},out{};
    input.root_count=1;input.roots[0]=1;
    need(mercan_gulec_vmtp_predict(c.get(),0,40,&out)<0,"prediction before prefill");
    for(unsigned step=0;step<2;++step){
        need(mercan_gulec_vmtp_decode_unit(c.get(),&input)==0,mercan_gulec_vmtp_last_error());
        need(mercan_gulec_vmtp_position(c.get())==step+1,"position mismatch");
        float hidden[MERCAN_GULEC_VMTP_DIM]{};
        need(mercan_gulec_vmtp_hidden(c.get(),hidden,MERCAN_GULEC_VMTP_DIM)==0,mercan_gulec_vmtp_last_error());
        for(float x:hidden)need(std::isfinite(x)&&std::abs(x-1.0f)<0.001f,"synthetic hidden mismatch");
        need(mercan_gulec_vmtp_predict(c.get(),0,40,&out)==0,mercan_gulec_vmtp_last_error());
        need(out.root_count==1&&out.roots[0]==3&&out.morph_count==0,"synthetic program mismatch");
        input=out;
    }
    need(mercan_gulec_vmtp_decode_unit(c.get(),&input)<0,"context limit failed");
    need(mercan_gulec_vmtp_reset(c.get(),42)==0,mercan_gulec_vmtp_last_error());
    need(mercan_gulec_vmtp_position(c.get())==0,"reset failed");
    c.reset();
    need(std::filesystem::remove(path),"mapped fixture could not be deleted");
    std::cout<<"VMTP_NATIVE_MAPPING_AND_SYNTHETIC_DECODE_PASS\n";
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
#ifdef _WIN32
int wmain(int argc,wchar_t**argv){return argc==2?test(std::filesystem::path(argv[1])):2;}
#else
int main(int argc,char**argv){return argc==2?test(std::filesystem::u8path(argv[1])):2;}
#endif
