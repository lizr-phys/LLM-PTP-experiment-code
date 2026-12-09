#include <cmath>
#include <iostream>
#include <stdexcept>
#include "tensor_backend.h"
using namespace DRAMSim;
static uint16_t bits(float f){BurstType b;b.fp16Data_[0]=convertF2H(f);return b.u16Data_[0];}
static float wf(unsigned h,unsigned r,unsigned c){return ((int)((3*h+r+2*c)%7)-3)/128.0f;}
static float xf(unsigned h,unsigned c){return ((int)((h+c)%5)-2)/8.0f;}
static void check(bool b,const char *s){if(!b)throw std::runtime_error(s);}
static void drain(TensorBackend &b,MultiChannelMemorySystem &m){
    unsigned limit=1000000;
    while(b.busy()&&limit--){m.update();b.poll();}
    check(!b.busy(),"Backend failed to complete within bound");
}
static double verify(const std::vector<uint16_t> &p,unsigned pass){
    std::vector<BurstType> values(p.size()/16);
    for(size_t i=0;i<p.size();i++)values[i/16].u16Data_[i%16]=p[i];
    double error=0;
    for(unsigned h=0;h<12;h++)for(unsigned r=0;r<64;r++){
        double ref=0,got=0;
        for(unsigned c=0;c<64;c++){
            float w=wf(h,r,c);
            if(pass>=1&&h==0&&r==0&&c==0)w=1.0f;
            if(pass>=2&&h==1&&r==0&&c==0)w=0.5f;
            ref+=w*xf(h,c);
        }
        unsigned pr=(h/4)*64+r;
        for(unsigned l=(h%4)*4;l<(h%4+1)*4;l++)
            got+=float(values[pr].fp16Data_[l]);
        error=std::max(error,std::abs(ref-got));
    }
    return error;
}

static int alignment_regression(const std::string &root) {
    auto mem=std::make_shared<MultiChannelMemorySystem>(
        root+"/configs/hardware/hbm2_device.ini",root+"/configs/hardware/hbm2_2ch.ini",
        ".","tensor-alignment-probe",1024);
    TensorBackend backend(mem,2);
    std::vector<uint16_t>leading(128*256,bits(0.03125f)),weights(128*256,0),input(2*256);
    for(unsigned ch=0;ch<2;ch++)for(unsigned c=0;c<256;c++)
        input[ch*256+c]=bits((c+1+ch)/512.0f);
    for(unsigned r=0;r<128;r++)weights[r*256+r]=bits((r+1)/256.0f);
    backend.load("leading",128,256,leading);drain(backend,*mem);
    backend.load("subject",128,256,weights);drain(backend,*mem);
    backend.run("subject",input);drain(backend,*mem);
    auto out=backend.result();double error=0;
    for(unsigned r=0;r<128;r++) {
        BurstType b;double sum=0;
        for(unsigned l=0;l<16;l++){b.u16Data_[l]=out[r*16+l];sum+=float(b.fp16Data_[l]);}
        double ref=(r+1)/256.0*(r+1+r/64)/512.0;
        error=std::max(error,std::abs(sum-ref));
    }
    std::cout<<"ALIGNMENT_RESULT {\"max_abs_error\":"<<error
             <<",\"resident_rows\":"<<backend.allocatedRows()
             <<",\"nonuniform_rows\":128,\"passed\":"<<(error<=0.0001?"true":"false")<<"}"<<std::endl;
    check(error<=0.0001,"Resident base row changed GRF-B output ordering");
    return 0;
}

int main(int argc,char **argv){
 try{
    if(argc>2&&std::string(argv[2])=="alignment")return alignment_regression(argv[1]);
    std::string root=argv[1];
    auto mem=std::make_shared<MultiChannelMemorySystem>(
        root+"/configs/hardware/hbm2_device.ini",root+"/configs/hardware/hbm2_2ch.ini",
        ".","tensor-backend-probe",1024);
    TensorBackend backend(mem,2);
    std::vector<uint16_t>w(256*256,0),x(4*256,0);
    for(unsigned h=0;h<12;h++)for(unsigned c=0;c<64;c++){
        unsigned pc=(c/4)*16+(h%4)*4+c%4;
        x[(h/4)*256+pc]=bits(xf(h,c));
        for(unsigned r=0;r<64;r++)w[((h/4)*64+r)*256+pc]=bits(wf(h,r,c));
    }
    backend.load("kv",256,256,w);drain(backend,*mem);
    backend.run("kv",x);drain(backend,*mem);double error=verify(backend.result(),0);
    check(error<=0.001,"Channel/output-tile ownership error");
    // Independent resident image must not corrupt the earlier one.
    std::vector<uint16_t>other(128*256,bits(0.03125f));
    backend.load("other",128,256,other);drain(backend,*mem);
    backend.run("kv",x);drain(backend,*mem);error=std::max(error,verify(backend.result(),0));
    check(error<=0.001,"Resident base-row alias");
    std::vector<uint16_t>update(16,0);update[0]=bits(1.0f);
    backend.update("kv",{0},{1},update);drain(backend,*mem);
    check(backend.cycles()[3]>0&&backend.cycles()[4]>0,"RMW has no real memory time");
    auto rmw=backend.cycles();
    backend.run("kv",x);drain(backend,*mem);error=std::max(error,verify(backend.result(),1));
    check(error<=0.001,"Masked RMW corrupted another lane");
    uint64_t before=mem->currentClockCycle;update[4]=bits(0.5f);
    backend.idealUpdate("kv",{0},{16},update);
    check(mem->currentClockCycle==before,"Ideal oracle advanced the clock");
    backend.run("kv",x);drain(backend,*mem);error=std::max(error,verify(backend.result(),2));
    check(error<=0.001,"Ideal did not perform the data transformation");
    // A finite producer must obey the byte budget as well as the DRAM queue.
    std::vector<uint16_t>limited(128*256,bits(0.03125f)),query(2*256,bits(0.0625f));
    backend.load("limited",128,256,limited,16.0);drain(backend,*mem);
    const auto finiteLoad=backend.cycles()[0];
    check(finiteLoad>=limited.size()*2/16,"Load ignored producer bandwidth");
    std::vector<uint16_t>whole(16,bits(0.03125f));
    backend.update("limited",{0},{65535},whole,8.0,17);drain(backend,*mem);
    check(backend.cycles()[3]==0,"Full word update incorrectly read old data");
    check(backend.cycles()[4]>=4&&backend.cycles()[5]>=17,"Update ignored bandwidth or merge wait");
    whole[0]=bits(0.0625f);
    backend.update("limited",{0},{1},whole,8.0,17);drain(backend,*mem);
    const auto finiteRmw=backend.cycles();
    check(finiteRmw[3]>=4&&finiteRmw[4]>=4&&finiteRmw[5]>=17,"Masked update ignored finite rate");
    backend.run("limited",query);drain(backend,*mem);
    auto out=backend.result();
    for(unsigned r=0;r<128;r++){
        double sum=0;BurstType b;
        for(unsigned l=0;l<16;l++){b.u16Data_[l]=out[r*16+l];sum+=float(b.fp16Data_[l]);}
        double ref=0.5+(r==0?0.03125*0.0625:0.0);
        check(std::abs(sum-ref)<0.001,"Rate-limited RMW changed numerical semantics");
    }
    std::cout<<"TENSOR_RESULT {\"channels\":2,\"heads\":12,\"rows\":64,"
             "\"resident_rows\":"<<backend.allocatedRows()<<",\"rmw_read_cycles\":"<<rmw[3]
             <<",\"rmw_write_cycles\":"<<rmw[4]<<",\"finite_load_cycles\":"<<finiteLoad
             <<",\"finite_rmw_read_cycles\":"<<finiteRmw[3]
             <<",\"finite_rmw_write_cycles\":"<<finiteRmw[4]
             <<",\"gpu_merge_wait_cycles\":"<<finiteRmw[5]
             <<",\"max_abs_error\":"<<error
             <<",\"ideal_zero_time_data_update\":true,\"passed\":true}"<<std::endl;
    return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
