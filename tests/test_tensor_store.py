import importlib.util,json,math,os,struct,sys,tempfile,unittest
from pathlib import Path

installed=Path(__file__).resolve().parents[1]/'engine/ds41/faie_tensor_store.py'
source=Path(os.environ.get('FAIE_TENSOR_STORE_SOURCE',str(installed if installed.exists() else Path(__file__).with_name('faie_tensor_store.py'))))
spec=importlib.util.spec_from_file_location('faie_tensor_store',source)
store=importlib.util.module_from_spec(spec);sys.modules[spec.name]=store;spec.loader.exec_module(store)


def write_shard(path,entries,header=None,payload=None):
    meta={};body=bytearray()
    for name,dtype,shape,raw in entries:
        begin=len(body);body.extend(raw)
        meta[name]={'dtype':dtype,'shape':shape,'data_offsets':[begin,len(body)]}
    raw=json.dumps(meta if header is None else header,separators=(',',':')).encode()
    raw+=b' '*((-len(raw))%8)
    path.write_bytes(struct.pack('<Q',len(raw))+raw+(bytes(body) if payload is None else payload))
    return meta


class Gate(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def checkpoint(self,entries,limits=None):
        write_shard(self.root/'weights.safetensors',entries)
        (self.root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{e[0]:'weights.safetensors' for e in entries}}))
        return store.TensorStore(self.root,limits)
    def matrix(self,limits=None):
        return self.checkpoint([('w.weight','F32',[3,4],struct.pack('<12f',*range(12)))],limits)
    def test_f32_arbitrary_duplicate_row_selection(self):
        s=self.matrix();out=s.decode_rows('w.weight',[2,0,2])
        self.assertEqual(out.shape,(3,4));self.assertEqual(list(out.values),[8,9,10,11,0,1,2,3,8,9,10,11])
        self.assertEqual(s.stats['payload_bytes'],32);self.assertEqual(s.stats['returned_bytes'],48)
        self.assertEqual(s.stats['bytes_reused'],16)
    def test_contiguous_rows_coalesce_and_repeated_rows_reuse(self):
        s=self.matrix();out=s.decode_rows('w.weight',[0,1,2,1])
        self.assertEqual(list(out.values),list(range(12))+[4,5,6,7])
        self.assertEqual(s.stats['read_calls'],1);self.assertEqual(s.stats['payload_bytes'],48)
        self.assertEqual(s.stats['returned_bytes'],64)
    def test_row_count_budget(self):
        s=self.matrix(store.Limits(row_count=2))
        with self.assertRaisesRegex(ValueError,'index list'):s.read_rows('w.weight',[0,0,0])
    def test_bf16_signed_zero_nan_infinity(self):
        raw=struct.pack('<4H',0x3f80,0x8000,0x7fc0,0x7f80)
        s=self.checkpoint([('w','BF16',[1,4],raw)]);v=s.decode_rows('w',[0]).values
        self.assertEqual(v[0],1);self.assertEqual(math.copysign(1,v[1]),-1)
        self.assertTrue(math.isnan(v[2]));self.assertEqual(v[3],math.inf)
    def test_f16_values(self):
        s=self.checkpoint([('w','F16',[1,3],struct.pack('<3e',-2,.5,3))])
        self.assertEqual(list(s.decode_rows('w',[0]).values),[-2,.5,3])
    def test_read_budget_rejects_before_payload_read(self):
        s=self.matrix(store.Limits(read_bytes=15))
        with self.assertRaisesRegex(ValueError,'payload budget'):s.read_rows('w.weight',[0])
        self.assertEqual(s.stats['payload_bytes'],0)
    def test_output_budget_rejects_before_payload_read(self):
        s=self.matrix(store.Limits(output_bytes=15))
        with self.assertRaisesRegex(ValueError,'output exceeds'):s.decode_rows('w.weight',[0])
        self.assertEqual(s.stats['payload_bytes'],0)
    def test_rows_reject_negative_bool_out_of_range_and_iterator(self):
        s=self.matrix()
        for rows in ([-1],[True],[3]):
            with self.assertRaises(IndexError):s.read_rows('w.weight',rows)
        with self.assertRaises(TypeError):s.read_rows('w.weight',iter([0]))
    def test_empty_read(self):
        s=self.matrix();r=s.decode_rows('w.weight',[])
        self.assertEqual(r.shape,(0,4));self.assertEqual(len(r.values),0);self.assertEqual(s.stats['payload_bytes'],0)
    def test_lazy_headers_and_lru(self):
        mapping={}
        for i in range(3):
            name=f'w{i}';filename=f'{i}.safetensors';mapping[name]=filename
            write_shard(self.root/filename,[(name,'F32',[1,1],struct.pack('<f',i))])
        (self.root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':mapping}))
        s=store.TensorStore(self.root,store.Limits(cached_headers=1))
        self.assertEqual(s.stats['headers_opened'],0)
        for name in mapping:s.decode_rows(name,[0])
        self.assertEqual(s.stats['headers_opened'],3);self.assertEqual(len(s.cache),1)
        self.assertEqual(s.stats['evictions'],2)
    def test_index_traversal(self):
        (self.root/'model.safetensors.index.json').write_text('{"weight_map":{"w":"../outside"}}')
        with self.assertRaises(ValueError):store.TensorStore(self.root)
    def test_duplicate_json_key(self):
        (self.root/'model.safetensors.index.json').write_text('{"weight_map":{"w":"a","w":"b"}}')
        with self.assertRaisesRegex(ValueError,'Duplicate'):store.TensorStore(self.root)
    def test_header_length_admission(self):
        (self.root/'weights.safetensors').write_bytes(struct.pack('<Q',2**50)+b'{}')
        with self.assertRaisesRegex(ValueError,'Header length'):store.Shard(self.root/'weights.safetensors',store.Limits())
    def test_invalid_shape_offset_and_overlap(self):
        variants=[{'w':{'dtype':'F32','shape':[-1],'data_offsets':[0,4]}},
                  {'w':{'dtype':'F32','shape':[1],'data_offsets':[0,8]}},
                  {'w':{'dtype':'F32','shape':[1],'data_offsets':[True,4]}},
                  {'a':{'dtype':'F32','shape':[1],'data_offsets':[0,4]},
                   'b':{'dtype':'F32','shape':[1],'data_offsets':[0,4]}},
                  {'w':{'dtype':'F32','shape':[1],'data_offsets':[4,8]}}]
        for meta in variants:
            with self.subTest(meta=meta):
                write_shard(self.root/'bad',[],header=meta,payload=bytes(8))
                with self.assertRaises(ValueError):store.Shard(self.root/'bad',store.Limits())
    def test_changed_shard_rejected(self):
        s=self.matrix();s.read_rows('w.weight',[0]);path=self.root/'weights.safetensors'
        old=path.stat();os.utime(path,ns=(old.st_atime_ns,old.st_mtime_ns+1000000000))
        with self.assertRaisesRegex(ValueError,'changed'):s.read_rows('w.weight',[1])
    def test_index_header_disagreement(self):
        s=self.matrix();s.mapping['absent']=s.mapping['w.weight']
        with self.assertRaisesRegex(ValueError,'disagreement'):s.info('absent')
    def test_plain_integer_is_not_silently_fp4(self):
        s=self.checkpoint([('w.weight','I8',[1,2],bytes([1,2]))])
        with self.assertRaisesRegex(ValueError,'explicit supported'):s.decode_rows('w.weight',[0])
    def test_scale_rows_follow_original_tile_indices(self):
        s=self.checkpoint([('w.weight','F8_E4M3',[35,64],bytes(35*64)),
                           ('w.scale','F8_E8M0',[2,2],bytes([127,128,129,130]))])
        class Capture:
            def decode(self,raw,shape,fmt,scales):return raw,shape,fmt,scales
        raw,shape,fmt,scales=s.decode_rows('w.weight',[32,0,34],Capture())
        self.assertEqual(shape,(3,64));self.assertEqual(scales,bytes([129,130,127,128,129,130]))
    def test_fp4_requires_scales(self):
        s=self.checkpoint([('w.weight','I8',[1,16],bytes(16))])
        with self.assertRaisesRegex(ValueError,'scale tensor'):
            s.decode_rows('w.weight',[0],object(),quantization='fp4-e2m1')
    def test_bad_scale_dtype(self):
        s=self.checkpoint([('w.weight','F8_E4M3',[1,32],bytes(32)),('w.scale','U8',[1,1],b'\x7f')])
        with self.assertRaisesRegex(ValueError,'E8M0'):s.decode_rows('w.weight',[0],object())

if __name__=='__main__':unittest.main(verbosity=2)
