"""Reversible lane ownership and per-channel/tile input layout."""
from dataclasses import dataclass
import math
import numpy as np

@dataclass
class Layout:
    matrices:int
    rows:int
    cols:int
    channels:int
    group:int=4
    def __post_init__(self):
        if self.group not in (1,4):raise ValueError("Supported Sequential/IB groups: 1/4")
        self.fragment=16//self.group
        self.channels_per_group=math.ceil(self.rows/64)
        self.groups=math.ceil(self.matrices/self.group)
        total=self.groups*self.channels_per_group
        self.physical_rows=math.ceil(total/self.channels)*self.channels*64
        self.physical_cols=math.ceil(self.cols*self.group/256)*256
        self.image=np.zeros((self.physical_rows,self.physical_cols),np.float16)
    @property
    def physical_bytes(self):return self.image.nbytes
    @property
    def span_rows(self):
        tiles=self.physical_rows//(64*self.channels)
        raw=math.ceil((tiles*(self.physical_cols//4)+tiles*8)/32)
        # Match TensorBackend: MAC GRF-B auto indexing uses the row parity.
        return ((raw+1)//2)*2
    def row_index(self,matrix,rows):
        return (matrix//self.group*self.channels_per_group+rows//64)*64+rows%64
    def col_index(self,matrix,cols):
        return (cols//self.fragment)*16+(matrix%self.group)*self.fragment+cols%self.fragment
    def pack(self,values):
        if values.shape!=(self.matrices,self.rows,self.cols):raise ValueError("Logical shape mismatch")
        rr=np.arange(self.rows);cc=np.arange(self.cols)
        for m in range(self.matrices):
            self.image[np.ix_(self.row_index(m,rr),self.col_index(m,cc))]=values[m]
        return self.image
    def unpack(self):
        rr=np.arange(self.rows);cc=np.arange(self.cols)
        return np.stack([self.image[np.ix_(self.row_index(m,rr),self.col_index(m,cc))]
                         for m in range(self.matrices)])
    def inputs(self,queries):
        if queries.shape!=(self.matrices,self.cols):raise ValueError("Input vector shape mismatch")
        out=np.zeros((self.physical_rows//64,self.physical_cols),np.float16)
        cc=np.arange(self.cols)
        for m in range(self.matrices):
            g=m//self.group
            for ch in range(g*self.channels_per_group,(g+1)*self.channels_per_group):
                out[ch,self.col_index(m,cc)]=queries[m]
        return out
    @property
    def reduction_terms(self):return self.fragment
    def output_words(self,rows):return math.ceil(self.matrices/self.group)*rows
    def reduce(self,partials,active_rows=None,bias=None):
        partials=np.asarray(partials,np.uint16).view(np.float16).reshape(self.physical_rows,16)
        rows=self.rows if active_rows is None else active_rows
        rr=np.arange(rows)
        result=np.empty((self.matrices,rows),np.float16)
        for m in range(self.matrices):
            lane=(m%self.group)*self.fragment
            total=partials[self.row_index(m,rr),lane:lane+self.fragment].sum(axis=-1,dtype=np.float32)
            if bias is not None:total+=bias[m].astype(np.float32)
            result[m]=total.astype(np.float16)
        return result
    def update(self,indices,values):
        """indices [N,3]=(matrix,row,col); unique words combine all lane masks."""
        words={}
        for (m,r,c),v in zip(indices,values,strict=True):
            pr=int(self.row_index(int(m),int(r)));pc=int(self.col_index(int(m),int(c)))
            word=pr*(self.physical_cols//16)+pc//16;lane=pc%16
            self.image[pr,pc]=v
            if word not in words:words[word]=[0,np.zeros(16,np.uint16)]
            words[word][0]|=1<<lane
            words[word][1][lane]=self.image[pr,pc:pc+1].view(np.uint16)[0]
        order=sorted(words)
        return (order,[words[w][0] for w in order],
                np.concatenate([words[w][1] for w in order]).tolist())
    def k_update(self,position,new_keys):
        # new_keys [matrices,head_dim], updates one K row per matrix.
        m,c=np.indices(new_keys.shape)
        idx=np.column_stack((m.ravel(),np.full(m.size,position),c.ravel()))
        return self.update(idx,new_keys.ravel())
    def v_update(self,position,new_values):
        # V^T [head_dim,sequence], updates one column per matrix.
        m,rr=np.indices(new_values.shape)
        idx=np.column_stack((m.ravel(),rr.ravel(),np.full(m.size,position)))
        return self.update(idx,new_values.ravel())


class ColumnSequentialLayout(Layout):
    """Fig7 column-wise DLA: fold 256-column blocks into channel/row slots.

    A GPT2 V^T [64,1024] occupies four channel slots of [64,256].
    Sixteen heads therefore fill one [4096,256] unit without padded columns.
    The final output sums independent partials across these column blocks.
    """
    def __post_init__(self):
        if self.group!=1:raise ValueError("Column sequential layout requires group1")
        self.fragment=16
        self.column_blocks=math.ceil(self.cols/256)
        self.channels_per_group=math.ceil(self.rows/64)
        slots=self.matrices*self.column_blocks*self.channels_per_group
        self.physical_rows=math.ceil(slots/self.channels)*self.channels*64
        self.physical_cols=256
        self.image=np.zeros((self.physical_rows,256),np.float16)
    @property
    def reduction_terms(self):return self.column_blocks*16
    def output_words(self,rows):return self.matrices*rows*self.column_blocks
    def block_rows(self,matrix,block,rows):
        slot=(matrix*self.column_blocks+block)*self.channels_per_group+rows//64
        return slot*64+rows%64
    def pack(self,values):
        if values.shape!=(self.matrices,self.rows,self.cols):raise ValueError("Logical shape mismatch")
        self.image.fill(0);rr=np.arange(self.rows)
        for m in range(self.matrices):
            for block in range(self.column_blocks):
                start=block*256;count=min(256,self.cols-start)
                self.image[np.ix_(self.block_rows(m,block,rr),np.arange(count))]=values[m,:,start:start+count]
        return self.image
    def unpack(self):
        out=np.empty((self.matrices,self.rows,self.cols),np.float16);rr=np.arange(self.rows)
        for m in range(self.matrices):
            for block in range(self.column_blocks):
                start=block*256;count=min(256,self.cols-start)
                out[m,:,start:start+count]=self.image[np.ix_(self.block_rows(m,block,rr),np.arange(count))]
        return out
    def inputs(self,queries):
        if queries.shape!=(self.matrices,self.cols):raise ValueError("Input vector shape mismatch")
        out=np.zeros((self.physical_rows//64,256),np.float16)
        for m in range(self.matrices):
            for block in range(self.column_blocks):
                slot=(m*self.column_blocks+block)*self.channels_per_group
                start=block*256;count=min(256,self.cols-start)
                out[slot:slot+self.channels_per_group,:count]=queries[m,start:start+count]
        return out
    def reduce(self,partials,active_rows=None,bias=None):
        partials=np.asarray(partials,np.uint16).view(np.float16).reshape(self.physical_rows,16)
        count=self.rows if active_rows is None else active_rows
        rr=np.arange(count);out=np.empty((self.matrices,count),np.float16)
        for m in range(self.matrices):
            total=np.zeros(count,np.float32)
            for block in range(self.column_blocks):
                total+=partials[self.block_rows(m,block,rr)].sum(axis=-1,dtype=np.float32)
            if bias is not None:total+=bias[m].astype(np.float32)
            out[m]=total.astype(np.float16)
        return out
    def update(self,indices,values):
        words={}
        for (matrix,row,column),value in zip(indices,values,strict=True):
            pr=int(self.block_rows(int(matrix),int(column)//256,int(row)))
            pc=int(column)%256;word=pr*16+pc//16;lane=pc%16
            self.image[pr,pc]=value
            if word not in words:words[word]=[0,np.zeros(16,np.uint16)]
            words[word][0]|=1<<lane
            words[word][1][lane]=self.image[pr,pc:pc+1].view(np.uint16)[0]
        order=sorted(words)
        return (order,[words[w][0] for w in order],
                np.concatenate([words[w][1] for w in order]).tolist())
