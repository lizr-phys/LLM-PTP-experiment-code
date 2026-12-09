"""Read verified GPT2 safetensors and byte-BPE using NumPy/stdlib only.

Format: safetensors README; model/key conventions: HuggingFace GPT2 Conv1D.
No pickle deserialization and no network access occur during model execution.
"""
from collections import OrderedDict
import hashlib,json,math,struct,unicodedata
from pathlib import Path
import numpy as np

GPT2_SHA256="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
GPT2_REVISION="607a30d783dfa663caf39e06633721c8d4cfcd7e"

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

class SafeTensorFile:
    def __init__(self,path):
        self.path=Path(path);size=self.path.stat().st_size
        with self.path.open("rb") as f:
            length=f.read(8)
            if len(length)!=8:raise ValueError("Truncated safetensors prefix")
            n=struct.unpack("<Q",length)[0]
            if not 2<=n<=min(16*1024*1024,size-8):
                raise ValueError("Invalid safetensors header length")
            def unique(items):
                result={}
                for key,value in items:
                    if key in result:raise ValueError("Duplicate safetensors JSON key")
                    result[key]=value
                return result
            self.header=json.loads(f.read(n),object_pairs_hook=unique)
        self.start=8+n;self.tensors={};ranges=[]
        types={"F32":"<f4","F16":"<f2","I64":"<i8","I32":"<i4","BOOL":"?","U8":"u1"}
        for name,item in self.header.items():
            if name=="__metadata__":continue
            if item["dtype"] not in types:raise ValueError("Unsupported tensor dtype")
            dtype=np.dtype(types[item["dtype"]]);shape=item["shape"]
            if any(not isinstance(v,int) or v<0 for v in shape):raise ValueError("Invalid tensor shape")
            begin,end=item["data_offsets"]
            if not 0<=begin<=end<=size-self.start or end-begin!=math.prod(shape)*dtype.itemsize:
                raise ValueError("Invalid tensor offsets/size")
            self.tensors[name]=(dtype,tuple(shape),begin)
            ranges.append((begin,end))
        cursor=0
        for begin,end in sorted(ranges):
            if begin!=cursor:raise ValueError("Safetensors data overlap or gap")
            cursor=end
        if cursor!=size-self.start:raise ValueError("Unindexed safetensors data")
        self.buffer=np.memmap(self.path,mode="r",dtype=np.uint8,offset=self.start)
    def get(self,name):
        dtype,shape,begin=self.tensors[name]
        return np.ndarray(shape,dtype=dtype,buffer=self.buffer,offset=begin)

class GPT2Weights:
    pretrained=True
    data_kind="pretrained_gpt2_fp16"
    def __init__(self,directory,cache_bytes=400_000_000,expected_sha256=GPT2_SHA256):
        self.directory=Path(directory)
        self.config=json.loads((self.directory/"config.json").read_text())
        self.sha256=file_hash(self.directory/"model.safetensors")
        if self.sha256!=expected_sha256:raise ValueError("GPT2 weight SHA256 mismatch")
        self.file=SafeTensorFile(self.directory/"model.safetensors")
        self.prefix="transformer." if "transformer.wte.weight" in self.file.tensors else ""
        self.limit=cache_bytes;self.cache=OrderedDict();self.bytes=0;self.generated_shapes={}
    def validate_spec(self,spec):
        expected={"n_layer":spec.layers,"n_embd":spec.hidden,"n_head":spec.heads,
                  "n_positions":spec.max_sequence,"vocab_size":spec.vocab}
        if spec.architecture!="gpt2" or any(self.config[k]!=v for k,v in expected.items()):
            raise ValueError("Checkpoint configuration does not match complete GPT2 spec")
    def tensor(self,key,transpose=False):
        key=self.prefix+key;cache_key=(key,transpose)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key);return self.cache[cache_key]
        raw=self.file.get(key)
        value=np.array(raw.T if transpose else raw,dtype=np.float16,order="C")
        value.flags.writeable=False
        while self.cache and self.bytes+value.nbytes>self.limit:
            _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
        if value.nbytes<=self.limit:
            self.cache[cache_key]=value;self.bytes+=value.nbytes
        return value
    @staticmethod
    def projection(layer,name):
        key={"qkv":"attn.c_attn","projection":"attn.c_proj",
             "ffn_up":"mlp.c_fc","ffn_down":"mlp.c_proj"}[name]
        return f"h.{layer}."+key
    def get(self,name,shape,scale=.02):
        if name=="token_embedding":value=self.tensor("wte.weight")
        elif name=="position_embedding":value=self.tensor("wpe.weight")
        else:
            layer,operator=name.split(".",1)
            value=self.tensor(self.projection(int(layer),operator)+".weight",True)
        if value.shape!=tuple(shape):raise ValueError(f"Checkpoint shape mismatch {name}")
        self.generated_shapes[name]=list(shape)
        return value
    def bias(self,layer,name):
        return self.tensor(self.projection(layer,name)+".bias")
    def norm(self,layer,kind):
        prefix="ln_f" if layer<0 else f"h.{layer}."+("ln_1" if kind=="attention" else "ln_2")
        return self.tensor(prefix+".weight"),self.tensor(prefix+".bias")

def pretokenize(text):
    """Unicode-category equivalent of GPT2's ordered token pattern."""
    def category(c):return unicodedata.category(c)[0]
    i=0;pieces=[]
    while i<len(text):
        found=next((s for s in ["'s","'t","'re","'ve","'m","'ll","'d"] if text.startswith(s,i)),None)
        if found:pieces.append(found);i+=len(found);continue
        begin=i;j=i+1 if text[i]==" " and i+1<len(text) and not text[i+1].isspace() else i
        if j<len(text) and not text[j].isspace():
            kind=category(text[j])
            cls=kind if kind in ("L","N") else "other"
            end=j
            while end<len(text) and not text[end].isspace():
                current=category(text[end]);current=current if current in ("L","N") else "other"
                if current!=cls:break
                end+=1
            pieces.append(text[begin:end]);i=end;continue
        end=i
        while end<len(text) and text[end].isspace():end+=1
        stop=end if end==len(text) or end-i==1 else end-1
        pieces.append(text[i:stop]);i=stop
    return pieces

class GPT2Tokenizer:
    def __init__(self,directory):
        directory=Path(directory)
        self.encoder=json.loads((directory/"vocab.json").read_text())
        self.decoder={v:k for k,v in self.encoder.items()}
        merges=(directory/"merges.txt").read_text().splitlines()
        self.ranks={tuple(line.split()):i for i,line in enumerate(merges) if line and not line.startswith("#")}
        byte_values=list(range(33,127))+list(range(161,173))+list(range(174,256))
        values=byte_values.copy();extra=0
        for b in range(256):
            if b not in byte_values:values.append(256+extra);byte_values.append(b);extra+=1
        self.byte_encoder=dict(zip(byte_values,map(chr,values)))
        self.byte_decoder={v:k for k,v in self.byte_encoder.items()};self.cache={}
    def bpe(self,text):
        if text in self.cache:return self.cache[text]
        word=tuple(text)
        while len(word)>1:
            pairs=set(zip(word,word[1:]))
            pair=min(pairs,key=lambda p:self.ranks.get(p,float("inf")))
            if pair not in self.ranks:break
            out=[];i=0
            while i<len(word):
                if i+1<len(word) and (word[i],word[i+1])==pair:
                    out.append(word[i]+word[i+1]);i+=2
                else:out.append(word[i]);i+=1
            word=tuple(out)
        self.cache[text]=word;return word
    def encode(self,text):
        out=[]
        for piece in pretokenize(text):
            encoded="".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            out.extend(self.encoder[word] for word in self.bpe(encoded))
        return out
    def decode(self,tokens):
        encoded="".join(self.decoder[int(t)] for t in tokens)
        return bytes(self.byte_decoder[c] for c in encoded).decode("utf-8",errors="replace")
