"""FAIE's bounded, read-only safetensors row loader and numeric decoder adapter.

Newly authored from the documented container layout, not an imported loader.
Runtime: Python standard library; optional FAIE numeric DLL uses CUDA/MSVC.
Limits bound individual header/read/output buffers and cached header count,
not total Python process RSS. No whole-model loading, network or writes.
"""
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import ctypes
import json
import math
import os
import struct
import sys

WIDTHS = {'BOOL':1,'U8':1,'I8':1,'I16':2,'U16':2,'I32':4,'U32':4,
          'I64':8,'U64':8,'F16':2,'BF16':2,'F32':4,'F64':8,
          'F8_E4M3':1,'F8_E8M0':1}


def unique_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:raise ValueError('Duplicate JSON key')
        result[key]=value
    return result


def parse_json(raw):
    def reject_constant(value):raise ValueError('Nonfinite JSON constant')
    return json.loads(raw.decode('utf8'),object_pairs_hook=unique_object,parse_constant=reject_constant)


def fingerprint(stat):
    return stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns


@dataclass(frozen=True)
class Limits:
    header_bytes:int=16*1024*1024
    index_bytes:int=32*1024*1024
    read_bytes:int=8*1024*1024
    output_bytes:int=16*1024*1024
    cached_headers:int=2
    row_count:int=65536

    def __post_init__(self):
        if any(type(value)is not int or value<1 for value in self.__dict__.values()):
            raise ValueError('Limits must be positive integers')


@dataclass(frozen=True)
class Tensor:
    name:str
    dtype:str
    shape:tuple
    begin:int
    end:int


class Shard:
    def __init__(self,path,limits):
        self.path=Path(path)
        with self.path.open('rb') as handle:
            stat=os.fstat(handle.fileno());self.identity=fingerprint(stat)
            prefix=handle.read(8)
            if len(prefix)!=8:raise ValueError('Truncated header length')
            length=struct.unpack('<Q',prefix)[0]
            if length<2 or length>limits.header_bytes or length>stat.st_size-8:
                raise ValueError('Header length exceeds admitted range')
            raw=handle.read(length)
            if len(raw)!=length:raise ValueError('Truncated header')
            if not raw.startswith(b'{'):raise ValueError('Header must start with an object')
            header=parse_json(raw)
            if not isinstance(header,dict):raise ValueError('Invalid header')
            self.base=8+length;payload=stat.st_size-self.base
            self.tensors={};spans=[]
            for name,record in header.items():
                if name=='__metadata__':
                    if not isinstance(record,dict) or not all(isinstance(v,str) for v in record.values()):
                        raise ValueError('Metadata must contain strings')
                    continue
                if not isinstance(record,dict):raise ValueError('Invalid tensor entry')
                dtype=record.get('dtype');shape=record.get('shape');span=record.get('data_offsets')
                if dtype not in WIDTHS:raise ValueError('Unsupported storage dtype')
                if not isinstance(shape,list) or any(type(v)is not int or v<0 for v in shape):
                    raise ValueError('Invalid tensor shape')
                if not isinstance(span,list) or len(span)!=2 or any(type(v)is not int for v in span):
                    raise ValueError('Invalid tensor offsets')
                begin,end=span
                if not 0<=begin<=end<=payload or end-begin!=math.prod(shape)*WIDTHS[dtype]:
                    raise ValueError('Tensor byte count does not match storage')
                tensor=Tensor(name,dtype,tuple(shape),begin,end);self.tensors[name]=tensor
                if begin!=end:spans.append((begin,end))
            cursor=0
            for begin,end in sorted(spans):
                if begin!=cursor:raise ValueError('Overlapping or unindexed tensor bytes')
                cursor=end
            if cursor!=payload:raise ValueError('Trailing unindexed tensor bytes')
            if fingerprint(os.fstat(handle.fileno()))!=self.identity:
                raise ValueError('Shard changed during header inspection')
            self.header_bytes=length


@dataclass
class RowData:
    tensor:Tensor
    row_ids:tuple
    raw:bytes


@dataclass
class DecodedRows:
    shape:tuple
    values:object
    dtype:str='F32'
    location:str='host'


class TensorStore:
    def __init__(self,directory,limits=None):
        self.root=Path(directory).resolve();self.limits=limits or Limits()
        self.cache=OrderedDict();self.stats={'headers_opened':0,'header_bytes':0,'payload_bytes':0,
                                           'returned_bytes':0,'bytes_reused':0,'read_calls':0,'evictions':0}
        index_path=self.root/'model.safetensors.index.json'
        with index_path.open('rb') as handle:
            raw=handle.read(self.limits.index_bytes+1)
        if len(raw)>self.limits.index_bytes:raise ValueError('Index exceeds byte budget')
        index=parse_json(raw)
        mapping=index.get('weight_map') if isinstance(index,dict) else None
        if not isinstance(mapping,dict) or not mapping:raise ValueError('Index needs a weight map')
        self.mapping={}
        for name,filename in mapping.items():
            if not isinstance(filename,str) or not filename:raise ValueError('Invalid shard filename')
            relative=Path(filename)
            if relative.is_absolute() or relative.drive or '..' in relative.parts:
                raise ValueError('Shard path must stay within checkpoint')
            path=(self.root/relative).resolve()
            if not path.is_relative_to(self.root):raise ValueError('Shard link leaves checkpoint')
            self.mapping[name]=path

    def _shard(self,name):
        path=self.mapping[name]
        if path in self.cache:
            shard=self.cache.pop(path)
            if fingerprint(path.stat())!=shard.identity:raise ValueError('Checkpoint shard changed')
        else:
            shard=Shard(path,self.limits)
            self.stats['headers_opened']+=1;self.stats['header_bytes']+=shard.header_bytes
        self.cache[path]=shard
        while len(self.cache)>self.limits.cached_headers:
            self.cache.popitem(last=False);self.stats['evictions']+=1
        if name not in shard.tensors:raise ValueError('Index/header tensor disagreement')
        return shard

    def info(self,name):return self._shard(name).tensors[name]

    def read_rows(self,name,row_ids):
        shard=self._shard(name);tensor=shard.tensors[name]
        if not tensor.shape:raise ValueError('Scalar tensor has no row axis')
        # A hostile unbounded iterator is not an admitted input. Check the
        # requested length before copying indices or allocating payload buffers.
        if not isinstance(row_ids,(list,tuple,range)):raise TypeError('Rows need a bounded list, tuple or range')
        row_bytes=math.prod(tensor.shape[1:])*WIDTHS[tensor.dtype]
        if row_bytes*len(row_ids)>self.limits.read_bytes:raise ValueError('Row read exceeds payload budget')
        if len(row_ids)>self.limits.row_count:raise ValueError('Row index list exceeds budget')
        if any(type(i)is not int or not 0<=i<tensor.shape[0] for i in row_ids):
            raise IndexError('Tensor row outside admitted range')
        result=bytearray(row_bytes*len(row_ids))
        with shard.path.open('rb') as handle:
            if fingerprint(os.fstat(handle.fileno()))!=shard.identity:raise ValueError('Shard changed before read')
            view=memoryview(result)
            first_slot={};slot=0
            while slot<len(row_ids):
                index=row_ids[slot]
                if index in first_slot:
                    previous=first_slot[index]
                    view[slot*row_bytes:(slot+1)*row_bytes]=view[previous*row_bytes:(previous+1)*row_bytes]
                    self.stats['bytes_reused']+=row_bytes;slot+=1
                    continue
                stop=slot+1
                while stop<len(row_ids) and row_ids[stop]==row_ids[stop-1]+1 and row_ids[stop] not in first_slot:
                    stop+=1
                count=(stop-slot)*row_bytes
                handle.seek(shard.base+tensor.begin+index*row_bytes)
                if handle.readinto(view[slot*row_bytes:stop*row_bytes])!=count:
                    raise ValueError('Truncated tensor read')
                self.stats['read_calls']+=1;self.stats['payload_bytes']+=count
                for current in range(slot,stop):first_slot[row_ids[current]]=current
                slot=stop
            if fingerprint(os.fstat(handle.fileno()))!=shard.identity:raise ValueError('Shard changed during read')
        self.stats['returned_bytes']+=len(result)
        return RowData(tensor,tuple(row_ids),bytes(result))

    def decode_rows(self,name,row_ids,decoder=None,quantization=None):
        info=self.info(name)
        if len(info.shape)!=2:raise ValueError('This decoded row interface admits matrices only')
        columns=info.shape[1]*(2 if quantization=='fp4-e2m1' else 1)
        if not isinstance(row_ids,(list,tuple,range)):raise TypeError('Rows need a bounded sequence')
        if len(row_ids)>self.limits.row_count:raise ValueError('Row index list exceeds budget')
        if len(row_ids)*columns*4>self.limits.output_bytes:raise ValueError('Decoded output exceeds budget')
        if not len(row_ids):return DecodedRows((0,columns),array('f'))
        if quantization not in (None,'fp4-e2m1'):raise ValueError('Unsupported quantization')
        if quantization=='fp4-e2m1' and info.dtype!='I8':raise ValueError('Packed FP4 requires I8 storage')
        data=self.read_rows(name,row_ids)
        if info.dtype in ('F32','BF16','F16') and quantization is None:
            if info.dtype=='F32':
                values=array('f');values.frombytes(data.raw)
                if values.itemsize!=4:raise RuntimeError('Platform has no 32-bit float array')
                if sys.byteorder!='little':values.byteswap()
            elif info.dtype=='F16':values=array('f',(v[0] for v in struct.iter_unpack('<e',data.raw)))
            else:
                values=array('f',(struct.unpack('<f',struct.pack('<I',v[0]<<16))[0]
                                  for v in struct.iter_unpack('<H',data.raw)))
            return DecodedRows((len(row_ids),columns),values)
        fmt=1 if quantization=='fp4-e2m1' else {'F8_E4M3':0,'F8_E8M0':2}.get(info.dtype)
        if fmt is None:raise ValueError('Storage dtype needs an explicit supported decoder')
        if decoder is None:raise ValueError('An explicit FAIE CUDA decoder is required')
        scale_data=None;scale_name=name[:-len('weight')]+'scale' if name.endswith('weight') else None
        if fmt!=2 and scale_name in self.mapping:
            scale_info=self.info(scale_name)
            if scale_info.dtype!='F8_E8M0' or len(scale_info.shape)!=2:
                raise ValueError('Expected a 2-D E8M0 scale tensor')
            groups=(columns+31)//32
            if scale_info.shape==(info.shape[0],groups):scale_ids=row_ids
            elif fmt==0 and scale_info.shape==((info.shape[0]+31)//32,groups):scale_ids=[i//32 for i in row_ids]
            else:raise ValueError('Scale shape does not match quantized tensor')
            scale_data=self.read_rows(scale_name,scale_ids).raw
        elif fmt==1:raise ValueError('Packed FP4 requires explicit scale tensor')
        return decoder.decode(data.raw,(len(row_ids),columns),fmt,scale_data)


class CudaDecoder:
    def __init__(self,dll=None,device=1):
        self.handles=[]
        cuda=os.environ.get('CUDA_PATH')
        if cuda and hasattr(os,'add_dll_directory'):
            for directory in (Path(cuda)/'bin',Path(cuda)/'bin/x64'):
                if directory.is_dir():self.handles.append(os.add_dll_directory(str(directory)))
        self.library=ctypes.CDLL(str(Path(dll or Path(__file__).with_name('faie_format_decode.dll')).resolve()))
        self.function=self.library.faie_format_decode
        self.function.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,
                                ctypes.c_void_p,ctypes.c_size_t,*[ctypes.c_int]*5]
        self.function.restype=ctypes.c_int;self.device=device

    def decode(self,raw,shape,fmt,scales=None):
        if not isinstance(shape,tuple) or len(shape)!=2 or any(type(v)is not int or v<1 for v in shape):
            raise ValueError('Decoder needs a positive matrix shape')
        if type(fmt)is not int or fmt not in (0,1,2):raise ValueError('Unsupported numeric format')
        count=math.prod(shape)
        if count>4194304:raise ValueError('Decoder output exceeds 16 MiB budget')
        if fmt==1 and shape[1]%2:raise ValueError('Packed FP4 rows need even width')
        if not isinstance(raw,bytes) or len(raw)!=(count//2 if fmt==1 else count):
            raise ValueError('Input byte count does not match matrix')
        if scales is not None:
            if fmt==2 or not isinstance(scales,bytes) or len(scales)!=shape[0]*((shape[1]+31)//32):
                raise ValueError('Scale byte count does not match matrix')
        source=ctypes.create_string_buffer(raw,len(raw))
        scale_buffer=ctypes.create_string_buffer(scales,len(scales)) if scales else None
        output=(ctypes.c_float*count)()
        code=self.function(self.device,source,len(raw),scale_buffer,len(scales) if scales else 0,
                           output,count,*shape,fmt,1 if scales else 0,32 if scales else 0)
        if code:raise RuntimeError('FAIE decoder failed: '+str(code))
        return DecodedRows(shape,output)
