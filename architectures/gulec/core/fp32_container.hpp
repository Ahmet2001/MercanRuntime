#pragma once
// Read-only GGUF v3 FP32/I32 container shared by fixed Gulec runtime profiles.
#include "contracts.hpp"
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <initializer_list>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
namespace gulec {
struct Mapping {
    const unsigned char *p=nullptr; size_t n=0;
    explicit Mapping(const char *path){
        require(path&&*path,"missing model path");
        uint32_t endian=1;
        require(*reinterpret_cast<unsigned char*>(&endian)==1&&sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"little endian IEEE FP32 required");
#if defined(_WIN32)
        const int count=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,nullptr,0);
        require(count>0,"invalid UTF-8 model path");
        std::wstring wide(size_t(count),L'\0');
        require(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,wide.data(),count)==count,"model path conversion failed");
        HANDLE file=CreateFileW(wide.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot open model (Win32 "+std::to_string(GetLastError())+")");
        LARGE_INTEGER size{};
        if(GetFileType(file)!=FILE_TYPE_DISK||!GetFileSizeEx(file,&size)||size.QuadPart<=0||
           uint64_t(size.QuadPart)>uint64_t(4)*1024*1024*1024||
           uint64_t(size.QuadPart)>std::numeric_limits<size_t>::max()){
            CloseHandle(file);throw std::runtime_error("invalid model file size");
        }
        n=size_t(size.QuadPart);
        HANDLE mapping=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
        const DWORD map_error=mapping?0:GetLastError();CloseHandle(file);
        if(!mapping)throw std::runtime_error("CreateFileMappingW failed (Win32 "+std::to_string(map_error)+")");
        void* view=MapViewOfFile(mapping,FILE_MAP_READ,0,0,0);
        const DWORD view_error=view?0:GetLastError();CloseHandle(mapping);
        if(!view)throw std::runtime_error("MapViewOfFile failed (Win32 "+std::to_string(view_error)+")");
        p=static_cast<const unsigned char*>(view);
#else
        int fd=open(path,O_RDONLY);require(fd>=0,"cannot open model");
        struct stat s{};
        if(fstat(fd,&s)||!S_ISREG(s.st_mode)||s.st_size<=0||uint64_t(s.st_size)>uint64_t(4)*1024*1024*1024){close(fd);throw std::runtime_error("invalid model file size");}
        n=size_t(s.st_size);
        auto a=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        require(a!=MAP_FAILED,"mmap failed");p=static_cast<const unsigned char*>(a);
#endif
    }
    Mapping(const Mapping&)=delete; Mapping& operator=(const Mapping&)=delete;
    ~Mapping(){
#if defined(_WIN32)
        if(p)UnmapViewOfFile(p);
#else
        if(p)munmap(const_cast<unsigned char*>(p),n);
#endif
    }
};
struct Reader {
    const Mapping&m;size_t pos=0;
    const unsigned char *take(size_t n){require(pos<=m.n&&n<=m.n-pos,"truncated GGUF");auto p=m.p+pos;pos+=n;return p;}
    template<class T>T get(){T t;std::memcpy(&t,take(sizeof(T)),sizeof(T));return t;}
    std::string str(){auto n=get<uint64_t>();require(n<=8u*1024*1024,"oversized GGUF string");auto p=take(size_t(n));return std::string(reinterpret_cast<const char*>(p),size_t(n));}
};
struct Tensor {
    std::vector<size_t> shape;
    size_t n=0,off=0; uint32_t type=0;
    const unsigned char* data=nullptr;
    const float* f()const{require(type==0,"expected FP32");return reinterpret_cast<const float*>(data);}
    const int32_t* i()const{require(type==26,"expected I32");return reinterpret_cast<const int32_t*>(data);}
};
struct Fp32Container {
    Mapping map;
    std::map<std::string,Tensor> tensors;
    std::map<std::string,std::string> strings;
    std::map<std::string,uint64_t> ints;
    template<class Validate> explicit Fp32Container(const char *path, Validate validate):map(path){
        Reader r{map};require(!std::memcmp(r.take(4),"GGUF",4),"bad GGUF magic");
        require(r.get<uint32_t>()==3,"expected GGUF v3");
        auto nt=r.get<uint64_t>(), nm=r.get<uint64_t>();
        require(nt>0&&nt<=4096&&nm>0&&nm<=128,"unsupported GGUF header size");
        std::map<std::string,bool> seen;
        for(uint64_t j=0;j<nm;++j){
            auto k=r.str();require(seen.emplace(k,true).second,"duplicate GGUF metadata");
            auto ty=r.get<uint32_t>();
            if(ty==8)strings.emplace(k,r.str());
            else if(ty==4)ints.emplace(k,r.get<uint32_t>());
            else if(ty==10)ints.emplace(k,r.get<uint64_t>());
            else if(ty==9){require(r.get<uint32_t>()==0,"unsupported metadata array");auto n=r.get<uint64_t>();require(n<=8u*1024*1024,"oversized metadata array");r.take(size_t(n));}
            else throw std::runtime_error("unsupported metadata type for FP32 profile");
        }
        validate(*this);
        for(uint64_t j=0;j<nt;++j){
            auto k=r.str();auto nd=r.get<uint32_t>();require(nd>=1&&nd<=4,"bad tensor dimensions");
            Tensor t;t.n=1;
            for(uint32_t i=0;i<nd;++i){auto d=r.get<uint64_t>();require(d>0&&d<=map.n/4&&t.n<=map.n/4/d,"tensor size overflow");t.n*=size_t(d);t.shape.push_back(size_t(d));}
            std::reverse(t.shape.begin(),t.shape.end());t.type=r.get<uint32_t>();require(t.type==0||t.type==26,"expected FP32/I32 tensors");
            auto off=r.get<uint64_t>();require(off<=map.n&&off%32==0,"bad tensor offset");t.off=size_t(off);
            require(tensors.emplace(k,std::move(t)).second,"duplicate tensor");
        }
        require(r.pos<=std::numeric_limits<size_t>::max()-31,"alignment overflow");
        size_t start=(r.pos+31)&~size_t(31),end=0;
        require(start<=map.n,"truncated tensor data");
        std::vector<Tensor*> ordered;
        for(auto &x:tensors)ordered.push_back(&x.second);
        std::sort(ordered.begin(),ordered.end(),[](auto a,auto b){return a->off<b->off;});
        for(auto t:ordered){
            require(t->off>=end&&t->off<=map.n-start&&t->n<=(map.n-start-t->off)/4,"overlapping/truncated tensor");
            t->data=map.p+start+t->off;end=t->off+t->n*4;
        }
        require(end==map.n-start,"unexpected trailing tensor data");
    }
    const Tensor& get(const std::string&n)const{auto i=tensors.find(n);if(i==tensors.end())throw std::runtime_error("missing tensor "+n);return i->second;}
    const float* f(const std::string&n,std::initializer_list<size_t>shape)const{auto&t=get(n);if(t.shape!=std::vector<size_t>(shape))throw std::runtime_error("weight shape mismatch: "+n);return t.f();}
    const int32_t* i(const std::string&n,size_t len)const{auto&t=get(n);if(t.shape!=std::vector<size_t>{len})throw std::runtime_error("index shape mismatch: "+n);return t.i();}
};

} // namespace gulec
