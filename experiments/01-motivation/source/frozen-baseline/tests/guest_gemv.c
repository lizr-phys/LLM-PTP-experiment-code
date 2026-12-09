/* Run ONLY under gem5. Coherent DMA reads dirty CPU data and invalidates results. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define MMIO ((volatile uint64_t *)(uintptr_t)0xFFFF0000)
#define BUF ((uint8_t *)(uintptr_t)0x40000000)
#define PA 0x1F000000ULL
static uint16_t half_bits(float x) {
    _Float16 h=(_Float16)x; uint16_t b; memcpy(&b,&h,2); return b;
}
static float half_float(uint16_t b) {
    _Float16 h; memcpy(&h,&b,2); return (float)h;
}
static float wval(unsigned r,unsigned c,unsigned pass) {
    return ((int)((r+2*c+pass)%5)-2)/64.0f;
}
static float xval(unsigned c,unsigned pass) {
    return ((int)((c+pass)%7)-3)/8.0f;
}
int main(int argc,char **argv) {
    unsigned m=argc>1?atoi(argv[1]):64,n=argc>2?atoi(argv[2]):256;
    if (!m||!n||(uint64_t)m*n*2>0x180000) return 2;
    uint16_t *w=(uint16_t *)BUF,*x=(uint16_t *)(BUF+0x200000),
             *out=(uint16_t *)(BUF+0x300000);
    for (unsigned pass=0;pass<2;pass++) {
        for (unsigned r=0;r<m;r++)
            for (unsigned c=0;c<n;c++) w[r*n+c]=half_bits(wval(r,c,pass));
        for (unsigned c=0;c<n;c++) x[c]=half_bits(xval(c,pass));
        for (unsigned j=0;j<m*16;j++) out[j]=half_bits(-12.0f);
        __sync_synchronize();
        MMIO[0x50/8]=1;
        MMIO[0]=1; MMIO[0x10/8]=PA; MMIO[0x18/8]=PA+0x200000;
        MMIO[0x20/8]=PA+0x300000; MMIO[0x30/8]=m; MMIO[0x38/8]=n;
        MMIO[0x40/8]=1; MMIO[0x48/8]=1;
        unsigned spins=0;
        while (!(MMIO[1]&6)) { if (++spins>10000000) return 3; }
        if (MMIO[1]&4) {
            printf("GUEST_ERROR %llu\n",(unsigned long long)MMIO[0x58/8]); return 4;
        }
        __sync_synchronize();
        double maxerr=0; unsigned nonzero=0;
        for (unsigned r=0;r<m;r++) {
            double ref=0,got=0;
            for (unsigned c=0;c<n;c++) ref+=wval(r,c,pass)*xval(c,pass);
            for (unsigned j=0;j<16;j++) got+=half_float(out[r*16+j]);
            double e=fabs(ref-got); if(e>maxerr) maxerr=e; nonzero+=got!=0;
        }
        printf("GUEST_RESULT {\"rows\":%u,\"cols\":%u,\"pass\":%u,"
               "\"max_abs_error\":%.9g,\"nonzero_outputs\":%u,"
               "\"load_cycles\":%llu,\"compute_cycles\":%llu,"
               "\"readback_cycles\":%llu,\"start_tick\":%llu,"
               "\"end_tick\":%llu,\"passed\":%s}\n",
               m,n,pass,maxerr,nonzero,
               (unsigned long long)MMIO[0x60/8],(unsigned long long)MMIO[0x68/8],
               (unsigned long long)MMIO[0x70/8],(unsigned long long)MMIO[0x78/8],
               (unsigned long long)MMIO[0x80/8],
               maxerr<=0.001 && nonzero?"true":"false");
        if(maxerr>0.001||!nonzero) return 5;
    }
    return 0;
}
