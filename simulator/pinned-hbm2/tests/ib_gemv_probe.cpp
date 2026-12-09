// Lane-ownership test using real PIM MACs. Host reduction is untimed.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include "MultiChannelMemorySystem.h"
#include "tests/PIMKernel.h"
using namespace DRAMSim;
static NumpyBurstType tensor(unsigned r,unsigned c) {
    NumpyBurstType t;t.shape={r,c};t.loadTobShape(16);t.bData.resize(r*c/16);return t;
}
static void put(NumpyBurstType &t,size_t i,float x) {
    t.bData[i/16].fp16Data_[i%16]=convertF2H(x);
}
static float wval(unsigned h,unsigned r,unsigned c) {
    return ((int)((h*3+r+2*c)%7)-3)/128.0f;
}
static float xval(unsigned h,unsigned c) { return ((int)((h+c)%5)-2)/8.0f; }
int main(int argc,char **argv) {
 try {
    const std::string root=argv[1],mode=argc>2?argv[2]:"interleaving";
    if(mode!="sequential"&&mode!="interleaving")throw std::runtime_error("Unknown layout");
    const unsigned seq=argc>3?std::stoul(argv[3]):64;
    const unsigned heads=12,dim=64,chans=64,group=mode=="interleaving"?4:1;
    const unsigned cpg=(seq+63)/64,used=(heads/group)*cpg,tiles=(used+chans-1)/chans,cols=256;
    auto mem=std::make_shared<MultiChannelMemorySystem>(
        root+"/ini/HBM2_samsung_2M_16B_x64.ini",root+"/system_hbm_64ch.ini",".",
        "ib-gemv-probe",32768);
    PIMKernel kernel(mem,chans,1);
    auto x=tensor(1,cols);x.bData.resize(chans*cols/16);
    double error=0;unsigned nonzero=0;uint64_t load=0,compute=0,read=0;
    for(unsigned tile=0;tile<tiles;tile++) {
      auto w=tensor(chans*64,cols);
      for(auto &b:x.bData)b=BurstType();
      for(unsigned ch=0;ch<chans;ch++) {
        unsigned logicalch=tile*chans+ch,g=logicalch/cpg;
        if(g>=heads/group)continue;
        for(unsigned h=0;h<group;h++)for(unsigned c=0;c<dim;c++) {
          unsigned pc=group==4?(c/4)*16+h*4+c%4:c;
          put(x,ch*cols+pc,xval(g*group+h,c));
          for(unsigned j=0;j<64;j++) {
            unsigned rr=(logicalch%cpg)*64+j;
            if(rr<seq)put(w,(ch*64+j)*cols+pc,wval(g*group+h,rr,c));
          }
        }
      }
      kernel.setChannelInputStride(cols/16);
      uint64_t start=kernel.getCycle();kernel.preloadGemv(&w);
      kernel.runPIM();load+=kernel.getCycle()-start;
      start=kernel.getCycle();kernel.executeGemv(&w,&x,false);
      kernel.runPIM();compute+=kernel.getCycle()-start;
      std::vector<BurstType> partial(chans*64);
      unsigned resultCol=kernel.getResultColGemv(cols/16,chans*64);
      start=kernel.getCycle();kernel.readResult(partial.data(),pimBankType::ODD_BANK,
                                              chans*64,0,0,resultCol);
      kernel.runPIM();read+=kernel.getCycle()-start;
      for(unsigned ch=0;ch<chans;ch++) {
        unsigned logicalch=tile*chans+ch,g=logicalch/cpg;
        if(g>=heads/group)continue;
        for(unsigned j=0;j<64;j++) {
          unsigned rr=(logicalch%cpg)*64+j;if(rr>=seq)continue;
          for(unsigned h=0;h<group;h++) {
            double ref=0,actual=0;
            for(unsigned c=0;c<dim;c++)ref+=wval(g*group+h,rr,c)*xval(g*group+h,c);
            unsigned begin=group==4?h*4:0,end=group==4?begin+4:16;
            for(unsigned lane=begin;lane<end;lane++)
              actual+=float(partial[ch*64+j].fp16Data_[lane]);
            error=std::max(error,std::abs(ref-actual));nonzero+=actual!=0;
          }
        }
      }
    }
    if(error>0.001||!nonzero||kernel.getCycle()!=mem->currentClockCycle)
      throw std::runtime_error("IB/Sequential numerical or clock mismatch");
    std::cout<<"RESULT {\"layout\":\""<<mode<<"\",\"heads\":"<<heads
             <<",\"head_dim\":"<<dim<<",\"sequence\":"<<seq
             <<",\"load_cycles\":"<<load<<",\"compute_cycles\":"<<compute
             <<",\"read_cycles\":"<<read<<",\"max_abs_error\":"<<error
             <<",\"nonzero_outputs\":"<<nonzero<<",\"passed\":true}"<<std::endl;
    return 0;
 }catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
}
