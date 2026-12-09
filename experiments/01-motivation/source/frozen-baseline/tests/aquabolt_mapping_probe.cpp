#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include "AddressMapping.h"
#include "MultiChannelMemorySystem.h"
#include "tests/PIMKernel.h"

static void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
int main(int argc,char**argv) {
    try {
        check(argc==2,"Expected PAISE root");
        const std::string root=argv[1];
        auto mem=std::make_shared<DRAMSim::MultiChannelMemorySystem>(
            root+"/configs/hardware/hbm2_aquabolt_1p2.ini",
            root+"/configs/hardware/hbm2_aquabolt_64ch.ini",
            ".", "aquabolt_mapping",32768);
        check(getConfigParam(UINT,"NUM_RANKS")==2,"Expected two capacity-derived ranks");
        PIMKernel kernel(mem,64,1);
        auto& gen=*kernel.pim_addr_mgr_;
        // Independent one-field golden addresses from the bit labels of Fig13.
        struct Golden {unsigned ch,rank,bg,bank,row,col,bit;};
        const Golden goldens[]={
            {1,0,0,0,0,0,6},{2,0,0,0,0,0,8},{32,0,0,0,0,0,12},
            {0,0,0,1,0,0,13},{0,0,0,2,0,0,16},
            {0,0,1,0,0,0,14},{0,0,2,0,0,0,15},
            {0,0,0,0,0,1,5},{0,0,0,0,0,2,7},{0,0,0,0,0,4,17},
            {0,0,0,0,0,16,19},{0,0,0,0,1,0,20},
            {0,0,0,0,8192,0,33},{0,1,0,0,0,0,34}};
        for(const auto& g:goldens)
            check(gen.addrGen(g.ch,g.rank,g.bg,g.bank,g.row,g.col)==(1ULL<<g.bit),
                  "Fig13 golden field mismatch");
        unsigned count=0;
        for(unsigned ch=0;ch<64;++ch)
        for(unsigned rank=0;rank<2;++rank)
        for(unsigned bank=0;bank<16;++bank)
        for(unsigned row:{0u,17u,8191u,16383u})
        for(unsigned col:{0u,1u,2u,15u,31u}) {
            const auto address=gen.addrGen(ch,rank,bank/4,bank%4,row,col);
            unsigned dc,dr,db,drow,dcol;
            mem->addrMapping->addressMapping(address,dc,dr,db,drow,dcol);
            check(dc==ch&&dr==rank&&db==bank&&drow==row&&dcol==col,
                  "Aquabolt encoder/decoder mismatch");
            ++count;
        }
        std::cout<<"AQUABOLT_MAPPING_RESULT {\"passed\":true,\"golden_fields\":14,"
                 <<"\"roundtrips\":"<<count<<",\"mapping\":\"Scheme9/Fig13\"}\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"AQUABOLT_MAPPING_ERROR "<<e.what()<<"\n";return 1;
    }
}
