/* Dense multiclass classifier. Contiguous row-major input, no process-global state. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#define API __declspec(dllexport)
static int shape(int n,int d,int k){
 return n>0&&n<=10000000&&d>0&&d<=65536&&k>1&&k<=4096&&
 (uint64_t)n*d<=INT32_MAX&&(uint64_t)n*k<=INT32_MAX;
}
static inline float dot(const float *x,const float *w,int d){
 __m256 a=_mm256_setzero_ps(),b=a;
 int i=0;
 for(;i+16<=d;i+=16){
  a=_mm256_fmadd_ps(_mm256_loadu_ps(x+i),_mm256_loadu_ps(w+i),a);
  b=_mm256_fmadd_ps(_mm256_loadu_ps(x+i+8),_mm256_loadu_ps(w+i+8),b);
 }
 a=_mm256_add_ps(a,b);
 __m128 s=_mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));
 s=_mm_add_ps(s,_mm_movehl_ps(s,s));
 float r=_mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1)));
 for(;i<d;i++)r+=x[i]*w[i];
 return r;
}
API int vt_predict(const float *w,const float *x,int n,int d,int k,int32_t *out){
 if(!w||!x||!out||!shape(n,d,k))return 1;
 for(int i=0;i<n;i++){
  float best=-INFINITY;int label=0;
  for(int j=0;j<k;j++){
   float z=dot(x+i*d,w+j*d,d)+w[d*k+j];
   if(!isfinite(z))return 2;
   if(z>best){best=z;label=j;}
  }
  out[i]=label;
 }
 return 0;
}
API int vt_train(float *w,const float *x,const int32_t *y,int n,int d,int k,int batch,int epochs,float rate){
 if(!w||!x||!y||!shape(n,d,k)||batch<1||batch>n||epochs<1||!isfinite(rate)||rate<=0)return 1;
 for(int i=0;i<n;i++)if(y[i]<0||y[i]>=k)return 2;
 size_t count=(d+1)*k;
 float *g=malloc((count+k)*sizeof(float));
 if(!g)return 3;
 float *p=g+count;
 for(int e=0;e<epochs;e++)for(int base=0;base<n;base+=batch){
  int end=base+batch<n?base+batch:n;
  memset(g,0,count*sizeof(float));
  for(int i=base;i<end;i++){
   const float *row=x+i*d;
   float high=-INFINITY,sum=0;
   for(int j=0;j<k;j++){
    p[j]=dot(row,w+j*d,d)+w[d*k+j];
    if(p[j]>high)high=p[j];
   }
   for(int j=0;j<k;j++){p[j]=expf(p[j]-high);sum+=p[j];}
   if(!isfinite(sum)){free(g);return 4;}
   float scale=1.f/sum;
   for(int j=0;j<k;j++){
    float err=p[j]*scale-(j==y[i]);
    g[d*k+j]+=err;
    float *dst=g+j*d;
    int a=0;
    __m256 delta=_mm256_set1_ps(err);
    for(;a+8<=d;a+=8)_mm256_storeu_ps(dst+a,_mm256_fmadd_ps(delta,_mm256_loadu_ps(row+a),_mm256_loadu_ps(dst+a)));
    for(;a<d;a++)dst[a]+=err*row[a];
   }
  }
  float step=rate/(end-base);
  for(size_t a=0;a<count;a++)w[a]-=step*g[a];
 }
 free(g);
 for(size_t i=0;i<count;i++)if(!isfinite(w[i]))return 4;
 return 0;
}
#ifndef LIBRARY
static void *load(FILE *f,size_t n){
 void *p=malloc(n);
 if(!p||fread(p,1,n,f)!=n){free(p);return NULL;}
 return p;
}
static int number(const wchar_t *s,int *v){
 wchar_t *end;long x=wcstol(s,&end,10);
 if(*end||x<=0||x>1000000)return 0;
 *v=x;return 1;
}
int wmain(int argc,wchar_t **argv){
 int training=argc==8&&!wcscmp(argv[1],L"train");
 if(!training&&!(argc==5&&!wcscmp(argv[1],L"predict"))){
  fputs("vaytorch train DATA MODEL CLASSES BATCH EPOCHS RATE\nvaytorch predict DATA MODEL LABELS\n",stderr);return 1;
 }
 FILE *f=_wfopen(argv[2],L"rb");
 int dims[2],k,batch=0,epochs=0;
 if(!f||fread(dims,4,2,f)!=2)return 2;
 int n=dims[0],d=dims[1];
 if(!shape(n,d,2))return 2;
 float *x=load(f,(size_t)n*d*4);
 int32_t *y=training?load(f,n*4):malloc(n*4);
 if(!x||!y||fgetc(f)!=EOF)return 2;
 fclose(f);
 float *w;
 if(training){
  wchar_t *end;
  float rate=wcstof(argv[7],&end);
  if(*end||!number(argv[4],&k)||!number(argv[5],&batch)||!number(argv[6],&epochs)||!shape(n,d,k))return 2;
  w=calloc((d+1)*k,4);
  if(vt_train(w,x,y,n,d,k,batch,epochs,rate))return 3;
  f=_wfopen(argv[3],L"wbx");
  if(!f||fwrite("VT01",1,4,f)!=4||fwrite(&d,4,1,f)!=1||fwrite(&k,4,1,f)!=1||
     fwrite(w,4,(d+1)*k,f)!=(size_t)(d+1)*k)return 4;
 }else{
  f=_wfopen(argv[3],L"rb");
  int header[3];
  if(!f||fread(header,4,3,f)!=3||memcmp(header,"VT01",4)||header[1]!=d||!shape(n,d,k=header[2]))return 2;
  w=load(f,(d+1)*k*4);
  if(!w||fgetc(f)!=EOF)return 2;
  fclose(f);
  if(vt_predict(w,x,n,d,k,y))return 3;
  f=_wfopen(argv[4],L"wbx");
  if(!f||fwrite(y,4,n,f)!=(size_t)n)return 4;
 }
 free(x);free(w);free(y);
 return fclose(f)?4:0;
}
#endif
