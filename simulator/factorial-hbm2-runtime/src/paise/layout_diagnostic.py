"""Legal permutations of complete PIM rows/tiles, used ONLY as offline references."""
import numpy as np
from .layout import Layout,ColumnSequentialLayout

class BalancedKLayout(Layout):
    """Stripe consecutive logical KV positions across the reserved 64-row groups."""
    def __post_init__(self):
        super().__post_init__()
        if self.rows%64:raise ValueError("Balanced K needs a complete 64-row reservation")
    @property
    def mapping_steps(self):
        from .dla_trace import op
        return [op("modulo",self.channels_per_group),op("divide",self.channels_per_group),
                op("multiply"),op("add")]
    def row_index(self,matrix,rows):
        physical=(rows%self.channels_per_group)*64+rows//self.channels_per_group
        return (matrix//self.group*self.channels_per_group+physical//64)*64+physical%64

class BalancedVLayout(ColumnSequentialLayout):
    """Transpose head/block slot ownership, preserving all 64-row tile boundaries."""
    def block_rows(self,matrix,block,rows):
        slot=(block*self.matrices+matrix)*self.channels_per_group+rows//64
        return slot*64+rows%64
    def inputs(self,queries):
        if queries.shape!=(self.matrices,self.cols):raise ValueError("Input vector shape mismatch")
        out=np.zeros((self.physical_rows//64,256),np.float16)
        for matrix in range(self.matrices):
            for block in range(self.column_blocks):
                start=block*256;count=min(256,self.cols-start)
                for slot in range(self.channels_per_group):
                    physical=self.block_rows(matrix,block,slot*64)//64
                    out[physical,:count]=queries[matrix,start:start+count]
        return out

def bank_ids(layout,physical_rows,physical_cols):
    """Exact channel/bank projection of TensorBackend::address (rank0, Scheme9).

    Physical row allocation changes row bits, not these channel/bank identities.
    Counts describe DATA placement/transfer targets, never inferred bank busy time.
    """
    rr=np.asarray(physical_rows,np.int64);cc=np.asarray(physical_cols,np.int64)//16
    channel=(rr//64)%layout.channels
    pu=(rr%64)//8
    bank=(pu//2)*4+(pu%2)*2+(cc//8)%2
    return channel*16+bank

def valid_histogram(layout,kind,context):
    histogram=np.zeros(layout.channels*16,np.int64)
    for matrix in range(layout.matrices):
        if kind=="k":
            rr=np.arange(context)[:,None];cc=np.arange(layout.cols)[None,:]
            pr=np.broadcast_to(layout.row_index(matrix,rr),(context,layout.cols))
            pc=np.broadcast_to(layout.col_index(matrix,cc),(context,layout.cols))
        else:
            rr=np.arange(layout.rows)[:,None];cc=np.arange(context)[None,:]
            pr=np.broadcast_to(layout.block_rows(matrix,cc//256,rr),(layout.rows,context))
            pc=np.broadcast_to(cc%256,(layout.rows,context))
        histogram+=np.bincount(bank_ids(layout,pr,pc).ravel(),minlength=histogram.size)*2
    return histogram

def update_histogram(layout,words,masks):
    histogram=np.zeros(layout.channels*16,np.int64)
    words=np.asarray(words,np.int64)
    ids=bank_ids(layout,words//(layout.physical_cols//16),(words%(layout.physical_cols//16))*16)
    # Actual transactions: one write per word, plus a read for masked words.
    weight=1+(np.asarray(masks)!=65535).astype(np.int64)
    np.add.at(histogram,ids,weight)
    return histogram

def imbalance(histogram):
    values=np.asarray(histogram,np.float64)
    return float(values.max()/values.mean()) if np.any(values) else 0.0
