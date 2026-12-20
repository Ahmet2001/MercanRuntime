#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "libgulec_morph_aot.h"
typedef struct {graal_isolate_t* isolate; graal_isolatethread_t* thread;} state;
void* gulec_morph_new(void){
 state* s=calloc(1,sizeof(*s));if(!s)return NULL;
 if(graal_create_isolate(NULL,&s->isolate,&s->thread)!=0){free(s);return NULL;}return s;
}
void gulec_morph_drop(void* p){if(!p)return;state* s=p;graal_tear_down_isolate(s->thread);free(s);}
void gulec_morph_free(char* p){free(p);}
static char* call(void* p,const unsigned char* d,size_t n,int analyze){
 if(!p||(!d&&n)||n==SIZE_MAX)return NULL;
 state* s=p;char* req=malloc(n+1);if(!req)return NULL;memcpy(req,d,n);req[n]=0;
 char* result=analyze?gulec_aot_analyze(s->thread,req):gulec_aot_realize(s->thread,req);free(req);if(!result)return NULL;
 char* copy=strdup(result);gulec_aot_free(s->thread,result);return copy;
}
char* gulec_morph_analyze(void* p,const unsigned char* d,size_t n){return call(p,d,n,1);}
char* gulec_morph_realize(void* p,const unsigned char* d,size_t n){return call(p,d,n,0);}
