/* Run only as an X86 guest under gem5; native execution would access unmapped MMIO. */
#include <inttypes.h>
#include <stdio.h>
#include "pim_runtime.h"

static int expect_error(uint64_t expected)
{
    uint64_t status = pim_read(PIM_REG_STATUS);
    uint64_t error = pim_error();
    if (!(status & PIM_STATUS_ERROR) || (status & (PIM_STATUS_BUSY | PIM_STATUS_DONE)) || error != expected) {
        printf("FAIL status=%" PRIu64 " error=%" PRIu64 " expected=%" PRIu64 "\n",
               status, error, expected);
        return 1;
    }
    return 0;
}

int main(void)
{
    pim_clear();
    pim_write(PIM_REG_CMD, 99);
    pim_write(PIM_REG_START, 1);
    if (expect_error(2)) return 1;
    pim_clear();
    pim_write(PIM_REG_CMD, PIM_CMD_ADD);
    pim_write(PIM_REG_NUM_TILE, 0);
    pim_write(PIM_REG_START, 1);
    if (expect_error(3)) return 1;
    pim_clear();
    pim_write(PIM_REG_CMD, PIM_CMD_GEMV);
    pim_write(PIM_REG_M, 64);
    pim_write(PIM_REG_N, 256);
    pim_write(PIM_REG_START, 1);
    if (expect_error(5)) return 1;
    pim_clear();
    if (pim_read(PIM_REG_STATUS) != 0 || pim_error() != 0) return 1;
    puts("PASS: invalid commands and unimplemented GEMV cannot report DONE");
    return 0;
}
