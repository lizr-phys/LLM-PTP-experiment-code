"""Prepare a source-only optimization overlay without touching the pinned build."""
import difflib
from pathlib import Path
import shutil

root=Path("/home/lizr/projects/PAISE")
here=Path(__file__).resolve().parent
overlay=here/"fast-host-src"
vendor=Path("vendor/gem5-pim/ext/pimsim/PIMSimulator")
overlay.mkdir()
shutil.copy2(root/"CMakeLists.txt",overlay/"CMakeLists.txt")
shutil.copytree(root/"src/pim",overlay/"src/pim")
for relative in ("src","lib"):
    shutil.copytree(root/vendor/relative,overlay/vendor/relative)
(overlay/"tests").symlink_to(root/"tests",target_is_directory=True)
guest=overlay/"vendor/gem5-pim/tests/test-progs/pim_runtime"
guest.parent.mkdir(parents=True)
guest.symlink_to(root/"vendor/gem5-pim/tests/test-progs/pim_runtime",target_is_directory=True)


def replace_one(content,old,new):
    if content.count(old)!=1:
        raise ValueError("The pinned source changed; audit the host transformation before building")
    return content.replace(old,new,1)


def transform_queue(s):
    s=replace_one(s,"using namespace DRAMSim;\n",'''using namespace DRAMSim;

static bool canPrecharge(const BankState& bank, uint64_t clock)
{
    return bank.currentBankState == RowActive && clock >= bank.nextPrecharge;
}
''')
    start=s.index("bool CommandQueue::process_refresh(")
    stop=s.index("bool CommandQueue::process_command(",start)
    s=s[:start]+'''bool CommandQueue::process_refresh(BusPacket** busPacket)
{
    if (refreshWaiting)
    {
        bool sendREF = true;
        for (size_t b = 0; b < num_banks_; b++)
        {
            const auto& bank = bankStates[refreshRank][b];
            if (bank.currentBankState == RowActive)
            {
                sendREF = false;
                if (canPrecharge(bank, currentClockCycle))
                {
                    *busPacket = new BusPacket(PRECHARGE, 0, 0, bank.openRowAddress,
                                               refreshRank, b, nullptr, dramsimLog);
                    return true;
                }
            }
        }
        // A REF is always issuable once the original refresh precondition holds.
        if (sendREF)
        {
            *busPacket = new BusPacket(REF, 0, 0, 0, refreshRank, 0, nullptr, dramsimLog);
            refreshWaiting = false;
            return true;
        }
    }
    return false;
}

'''+s[stop:]
    start=s.index("bool CommandQueue::process_precharge(")
    stop=s.index("bool CommandQueue::pop(",start)
    s=s[:start]+'''bool CommandQueue::process_precharge(BusPacket** busPacket)
{
    const unsigned startingRank = nextRankPRE;
    const unsigned startingBank = nextBankPRE;

    do
    {
        const auto& bank = bankStates[nextRankPRE][nextBankPRE];
        // A bank that cannot precharge this cycle never changes the selected command.
        if (canPrecharge(bank, currentClockCycle))
        {
            bool found = false;
            const auto& queue = getCommandQueue(nextRankPRE, nextBankPRE);
            for (const auto* packet : queue)
            {
                found = nextRankPRE == packet->rank && nextBankPRE == packet->bank &&
                        packet->row == bank.openRowAddress;
                if (found || packet->tag.find("BAR", 0) != std::string::npos)
                    break;
            }
            if (!found)
            {
                *busPacket = new BusPacket(PRECHARGE, 0, 0, bank.openRowAddress,
                                           nextRankPRE, nextBankPRE, nullptr, dramsimLog);
                return true;
            }
        }
        nextRankAndBank(nextRankPRE, nextBankPRE);
    } while (!(startingRank == nextRankPRE && startingBank == nextBankPRE));

    return false;
}

'''+s[stop:]
    before='''        case PRECHARGE:
            if (bankStates[busPacket->rank][busPacket->bank].currentBankState == RowActive &&
                currentClockCycle >= bankStates[busPacket->rank][busPacket->bank].nextPrecharge)
            {
                return true;
            }
            else
            {
                return false;
            }
            break;'''
    after='''        case PRECHARGE:
            return canPrecharge(bankStates[busPacket->rank][busPacket->bank], currentClockCycle);'''
    return replace_one(s,before,after)


def transform_controller(s):
    return replace_one(s,'return transactionQueue.size() < getConfigParam(UINT, "TRANS_QUEUE_DEPTH");',
                         'return transactionQueue.size() < config.TRANS_QUEUE_DEPTH;')


diff=[]
for source,transform in (("CommandQueue.cpp",transform_queue),("MemoryController.cpp",transform_controller)):
    dst=overlay/vendor/"src"/source
    old=dst.read_text()
    new=transform(old)
    dst.write_text(new)
    source_path=str(vendor/"src"/source)
    diff.extend(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),
                                     fromfile="a/"+source_path,tofile="b/"+source_path))
(here/"fast-host-overlay.patch").write_text("".join(diff))

