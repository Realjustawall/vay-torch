/* Optional FP32 AdamW with BF16 moment storage. Build without contraction. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
static inline float expand(uint16_t x){
    uint32_t bits=(uint32_t)x<<16;
    float f;
    memcpy(&f,&bits,4);
    return f;
}
static inline uint16_t pack(float x){
    uint32_t bits;
    memcpy(&bits,&x,4);
    return (bits+0x7fffu+((bits>>16)&1u))>>16;
}
#ifdef _WIN32
__declspec(dllexport)
#endif
void update_compact(float *restrict w,const float *restrict g,
                    uint16_t *restrict m,uint16_t *restrict v,
                    size_t count,float decay,float step,float correction){
    for(size_t i=0;i<count;++i){
        float u=expand(m[i])*.9f+.1f*g[i];
        float r=expand(v[i])*.999f+.001f*g[i]*g[i];
        w[i]=w[i]*decay-step*u/(sqrtf(r/correction)+1e-8f);
        m[i]=pack(u);
        v[i]=pack(r);
    }
}
