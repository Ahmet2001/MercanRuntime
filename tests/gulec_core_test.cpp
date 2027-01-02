#include "../architectures/gulec/core/cst.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace gulec;
void check(bool ok){if(!ok)throw std::runtime_error("Gulec core regression");}
template<class F> void rejects(F f){bool rejected=false;try{f();}catch(const std::invalid_argument&){rejected=true;}check(rejected);}
int main(){
    check(decoder_v4.head_width()==64 && encoder_v4.head_width()==64);
    auto bad=decoder_v4;bad.heads=13;check(!bad.valid());
    int32_t a[]={V4::start,3,4,V4::lexical_vocab,V4::start-1,V4::end};
    auto u=parse_frame(a,6);
    check(u.root_count==2&&u.morph_count==2&&u.morphs[1]==336);
    int32_t out[V4::max_frame]{};
    check(write_frame(u,out,V4::max_frame)==6);
    for(int i=0;i<6;++i)check(a[i]==out[i]);
    rejects([&]{write_frame(u,out,5);});
    int32_t bos[]={1}; rejects([&]{parse_frame(bos,1);});
    check(parse_frame(bos,1,true).roots[0]==1);
    int32_t redundant[]={V4::start,3,V4::end}; rejects([&]{parse_frame(redundant,3);});
    int32_t bad_order[]={V4::start,3,V4::lexical_vocab,4,V4::end};
    rejects([&]{parse_frame(bad_order,5);});
    int32_t empty_root[]={V4::start,V4::lexical_vocab,V4::end};
    rejects([&]{parse_frame(empty_root,3);});
    Unit max;max.root_count=64;max.roots.fill(3);
    check(write_frame(max,out,V4::max_frame)==V4::max_frame);
    check(parse_frame(out,V4::max_frame).root_count==64);
    max.morph_count=1;rejects([&]{write_frame(max,out,V4::max_frame);});
    // Tiny arithmetic fixture: identity norm isolates signed/ordered pooling.
    float lex[]={2,4,6,8}, morph[]={1,2,3,4}, space[]={2,4}, norm[]={1,1};
    int32_t signs[]={1,1,-1,1},map[]={0,1},flags[]={0,1},spaced[]={1,1};
    SignedCpuWeights w{2,lex,morph,space,norm,norm,signs,map,flags,spaced};
    Unit z;z.root_count=2;z.roots[0]=0;z.roots[1]=1;
    z.morph_count=2;z.morphs[0]=0;z.morphs[1]=1;
    int calls=0;
    auto result=compose_signed_cpu(z,w,[&](const std::vector<float>& x,const float*){++calls;return x;});
    const float inv=1.f/std::sqrt(2.f);
    check(calls==2);
    check(std::abs(result[0]-(-4.f+.0625f+1.f+3.f*1.0625f)*inv)<1e-5f);
    check(std::abs(result[1]-(12.f+.125f+2.f+4.f*1.0625f)*inv)<1e-5f);
    z.root_count=1;z.morph_count=0;calls=0;
    result=compose_signed_cpu(z,w,[&](const std::vector<float>& x,const float*){++calls;return x;});
    check(calls==1&&result[0]==1.f&&result[1]==2.f);
    std::cout<<"GULEC_CORE_PASS\n";
}
