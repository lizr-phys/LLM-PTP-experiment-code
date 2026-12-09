#include "tensor_backend.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include "AddressMapping.h"
#include "BusPacket.h"
#include "MemorySystem.h"
#include "Rank.h"
using namespace DRAMSim;
static void require(bool ok,const char *why) {
    if(!ok)throw std::runtime_error(why);
}
TensorBackend::Matrix::Matrix(std::shared_ptr<MultiChannelMemorySystem> mem,
                               unsigned ch,unsigned m,unsigned n,unsigned row)
 : kernel(mem,ch,1),rows(m),cols(n),baseRow(row) {
    weight.shape={m,n};weight.loadTobShape(16);weight.bData.resize(m*n/16);
    input.shape={1,n};input.loadTobShape(16);
    result.resize(m);
    kernel.setWeightRow(row);
    kernel.setChannelInputStride(n/16);
    kernel.setOutputTileInputStride(ch*n/16);
}
TensorBackend::TensorBackend(std::shared_ptr<MultiChannelMemorySystem> mem,unsigned ch)
 :mem_(mem),channels_(ch) {}
void TensorBackend::ensureIdle() const {
    require(!busy()&&!mem_->hasPendingTransactions(),"Tensor request requires drained exclusive backend");
}
void TensorBackend::load(const std::string &id,unsigned m,unsigned n,
                         const std::vector<uint16_t> &weights,double bytesPerCycle) {
    ensureIdle();
    require(!matrices_.count(id),"Duplicate resident tensor");
    require(m&&n&&m%(64*channels_)==0&&n%256==0,"Unpadded tensor geometry");
    require(weights.size()==size_t(m)*n,"Wrong tensor weight size");
    unsigned tiles=m/(64*channels_);
    unsigned span=(tiles*(n/4)+tiles*8+31)/32;
    // MAC auto GRF-B index includes row bit0 (PIMRank::getGrfIdxHigh).
    // Reserve complete two-row groups so every resident matrix preserves the
    // same logical output order as a matrix at row zero.
    span=(span+1)&~1u;
    require(nextRow_+span<=8192,"PIM data rows exhausted");
    auto state=std::unique_ptr<Matrix>(new Matrix(mem_,channels_,m,n,nextRow_));
    nextRow_+=span;
    for(size_t i=0;i<weights.size();i++)
        state->weight.bData[i/16].u16Data_[i%16]=weights[i];
    active_=state.get();matrices_[id]=std::move(state);
    cycles_={0,0,0,0,0,0};phaseStart_=mem_->currentClockCycle;operation_=1;stage_=0;
    validResult_=false;issueBytesPerCycle_=bytesPerCycle;
    std::vector<Request> requests;
    requests.reserve(weights.size()/16);
    for(size_t i=0;i<weights.size()/16;i++)
        requests.push_back({address(*active_,i),&active_->weight.bData[i],true});
    queueRequests(std::move(requests));
}
void TensorBackend::run(const std::string &id,const std::vector<uint16_t> &x) {
    ensureIdle();active_=matrices_.at(id).get();
    unsigned tiles=active_->rows/(64*channels_);
    require(x.size()==size_t(tiles)*channels_*active_->cols,"Wrong per-channel/tile input vectors");
    active_->input.bData.resize(x.size()/16);
    for(size_t i=0;i<x.size();i++)active_->input.bData[i/16].u16Data_[i%16]=x[i];
    cycles_={0,0,0,0,0,0};phaseStart_=mem_->currentClockCycle;operation_=2;stage_=0;
    validResult_=false;
    active_->kernel.executeGemv(&active_->weight,&active_->input,false);
}
uint64_t TensorBackend::address(const Matrix &m,uint64_t word) const {
    require(word<size_t(m.rows)*m.cols/16,"Word outside matrix");
    unsigned rr=word/(m.cols/16),cc=word%(m.cols/16);
    unsigned tile=rr/(channels_*64),local=rr%(channels_*64),ch=local/64;
    unsigned pu=(local%64)/8,grfb=local%8,it=cc/8;
    unsigned column=tile*(m.cols/256)*64+(it/2)*64+grfb*8+cc%8;
    return m.kernel.pim_addr_mgr_->addrGen(ch,0,pu/2,(pu%2)*2+it%2,
                                          m.baseRow+column/32,column%32);
}
std::vector<TensorBackend::Update>
TensorBackend::buildUpdates(const Matrix &m,const std::vector<uint64_t> &words,
                             const std::vector<uint16_t> &masks,
                             const std::vector<uint16_t> &values) const {
    require(words.size()==masks.size()&&values.size()==words.size()*16,"Malformed tensor update");
    std::vector<Update> u(words.size());
    std::unordered_set<uint64_t> unique;
    for(size_t i=0;i<words.size();i++) {
        require(masks[i]!=0,"Empty update mask");
        require(unique.insert(words[i]).second,"Duplicate update word: merge masks first");
        u[i].address=address(m,words[i]);u[i].mask=masks[i];
        for(unsigned l=0;l<16;l++)u[i].newWord.u16Data_[l]=values[i*16+l];
    }
    return u;
}
void TensorBackend::update(const std::string &id,const std::vector<uint64_t> &words,
                           const std::vector<uint16_t> &masks,
                           const std::vector<uint16_t> &values,
                           double bytesPerCycle,uint64_t mergeWaitCycles) {
    ensureIdle();active_=matrices_.at(id).get();
    updates_=buildUpdates(*active_,words,masks,values);
    require(!updates_.empty(),"Empty update request");
    cycles_={0,0,0,0,0,0};operation_=3;stage_=0;phaseStart_=mem_->currentClockCycle;
    validResult_=false;issueBytesPerCycle_=bytesPerCycle;mergeWaitCycles_=mergeWaitCycles;
    std::vector<Request> reads;
    for(auto &u:updates_)if(u.mask!=0xFFFF)
        reads.push_back({u.address,&u.oldWord,false});
    hasRmwReads_=!reads.empty();
    queueRequests(std::move(reads));
}
void TensorBackend::mergeUpdates() {
    for(auto &u:updates_)
        for(unsigned l=0;l<16;l++)if(u.mask&(1u<<l))u.oldWord.u16Data_[l]=u.newWord.u16Data_[l];
}
void TensorBackend::idealUpdate(const std::string &id,const std::vector<uint64_t> &words,
                                const std::vector<uint16_t> &masks,
                                const std::vector<uint16_t> &values) {
    ensureIdle();validResult_=false;
    auto &m=*matrices_.at(id);auto updates=buildUpdates(m,words,masks,values);
    for(auto &u:updates) {
        unsigned ch,rank,bank,row,col;
        mem_->addrMapping->addressMapping(u.address,ch,rank,bank,row,col);
        BusPacket packet(READ,u.address,col,row,rank,bank,&u.oldWord,functionalLog_);
        auto &target=(*mem_->channels[ch]->ranks)[rank]->banks[bank];
        target.read(&packet);
        for(unsigned l=0;l<16;l++)if(u.mask&(1u<<l))u.oldWord.u16Data_[l]=u.newWord.u16Data_[l];
        packet.busPacketType=WRITE;
        target.write(&packet);
    }
}
void TensorBackend::queueRequests(std::vector<Request> requests) {
    // Physical-address order distributes a GPU store wave across pseudo-channels.
    std::sort(requests.begin(),requests.end(),[](const Request&a,const Request&b){
        return a.address<b.address;
    });
    requests_=std::move(requests);issued_=0;
    if(issueBytesPerCycle_<=0)issueRequests();
}
void TensorBackend::issueRequests() {
    uint64_t now=mem_->currentClockCycle;
    size_t permitted=issueBytesPerCycle_<=0?requests_.size():
        size_t((now-phaseStart_)*issueBytesPerCycle_/32);
    permitted=std::min(permitted,requests_.size());
    while(issued_<permitted) {
        auto &r=requests_[issued_];
        if(issueBytesPerCycle_>0&&!mem_->willAcceptTransaction(r.address))break;
        require(mem_->addTransaction(r.write,r.address,r.write?"GPU_DLA_STORE":"KV_RMW_READ",r.data),
                "Tensor transaction rejected");
        ++issued_;
    }
}
bool TensorBackend::poll() {
    if(!busy())return false;
    if(operation_==1||(operation_==3&&stage_!=2)) {
        issueRequests();
        if(issued_!=requests_.size())return false;
    }
    if(mem_->hasPendingTransactions())return false;
    uint64_t now=mem_->currentClockCycle;
    if(operation_==1) {
        cycles_[0]=now-phaseStart_;
        std::vector<BurstType>().swap(active_->weight.bData);
        requests_.clear();operation_=0;return true;
    }
    if(operation_==2&&stage_==0) {
        cycles_[1]=now-phaseStart_;phaseStart_=now;stage_=1;
        unsigned col=active_->kernel.getResultColGemv(active_->cols/16,active_->rows);
        active_->kernel.readResult(active_->result.data(),pimBankType::ODD_BANK,
                                    active_->rows,0,active_->baseRow,col);
    }else if(operation_==2) {
        cycles_[2]=now-phaseStart_;operation_=0;validResult_=true;return true;
    }else if(operation_==3&&stage_==0) {
        cycles_[3]=hasRmwReads_?now-phaseStart_:0;phaseStart_=now;stage_=2;
        requests_.clear();mergeReadyCycle_=now+mergeWaitCycles_;
    }
    if(operation_==3&&stage_==2&&now>=mergeReadyCycle_) {
        cycles_[5]=now-phaseStart_;phaseStart_=now;stage_=1;mergeUpdates();
        std::vector<Request> writes;
        for(auto &u:updates_)writes.push_back({u.address,&u.oldWord,true});
        queueRequests(std::move(writes));
        return false;
    }
    if(operation_==3&&stage_==1&&!mem_->hasPendingTransactions()&&
        issued_==requests_.size()) {
        cycles_[4]=now-phaseStart_;operation_=0;updates_.clear();requests_.clear();return true;
    }
    return false;
}
std::vector<uint16_t> TensorBackend::result() const {
    require(!busy()&&active_&&validResult_,"Result not complete");
    std::vector<uint16_t> out(active_->rows*16);
    for(size_t i=0;i<out.size();i++)out[i]=active_->result[i/16].u16Data_[i%16];
    return out;
}
void TensorBackend::clear() {
    ensureIdle();matrices_.clear();active_=nullptr;nextRow_=0;validResult_=false;
}
