"""Portable FAIE text decoder for dense qwen35 GGUF, using GGUF only for file decoding."""
import torch
import torch.nn.functional as F
from faie2_tok import _reader


class HybridQwen:
    def __init__(self, path, device):
        reader = _reader(path)
        from gguf.quants import dequantize
        if reader.fields["general.architecture"].contents() != "qwen35":
            raise ValueError("Expected dense qwen35")
        self.meta = {k[7:]: v.contents() for k,v in reader.fields.items() if k.startswith("qwen35.")}
        self.config = dict(max_position_embeddings=self.meta["context_length"],
                           eos_token_id=reader.fields["tokenizer.ggml.eos_token_id"].contents())
        self.count = self.meta["block_count"] - self.meta.get("nextn_predict_layers",0)
        self.weights = {}
        device = torch.device(device)
        devices = [device]
        weight_bytes = sum(int(t.n_elements)*2 for t in reader.tensors)
        if device.type == "cuda" and weight_bytes > torch.cuda.mem_get_info(device)[0]*.8:
            devices = [torch.device("cuda",i) for i in range(torch.cuda.device_count())]
            if weight_bytes > sum(torch.cuda.mem_get_info(d)[0] for d in devices)*.8:
                devices.append(torch.device("cpu"))
        self.devices = [devices[min(len(devices)-1,i*len(devices)//self.count)] for i in range(self.count)]
        for t in reader.tensors:
            parts = t.name.split(".")
            dest = devices[0]
            if parts[0]=="blk":
                layer = int(parts[1])
                if layer >= self.count:
                    continue
                dest = self.devices[layer]
            elif parts[0] in ("output_norm","output"):
                dest = devices[-1]
            # Decode a bounded strip to avoid expanding a vocabulary matrix in host RAM.
            shape = tuple(reversed(tuple(map(int,t.shape))))
            dtype = torch.float32 if len(shape)==1 or t.tensor_type.name=="F32" else torch.bfloat16
            value = torch.empty(shape,dtype=dtype,device=dest)
            if len(shape)==1:
                value.copy_(torch.from_numpy(dequantize(t.data,t.tensor_type).copy()))
            else:
                for start in range(0,shape[0],512):
                    strip = dequantize(t.data[start:start+512],t.tensor_type).copy()
                    value[start:start+512].copy_(torch.from_numpy(strip))
            self.weights[t.name] = value

    def norm(self,x,w):
        return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+self.meta["attention.layer_norm_rms_epsilon"])*w).to(x.dtype)

    def recurrent(self,h,p,cache):
        w, m = self.weights,self.meta
        def linear(name):
            return F.linear(h,w[p+name+".weight"]).float()
        qkv = linear("attn_qkv")
        kernel = w[p+"ssm_conv1d.weight"]
        width = kernel.shape[1]-1
        history = cache.get((p,"conv"))
        if history is None:
            history = qkv.new_zeros(width,qkv.shape[1])
        history = torch.cat((history,qkv))
        cache[p,"conv"] = history[-width:].clone()
        convolved = F.silu((history.unfold(0,width+1,1)*kernel).sum(-1))
        d,keys,heads = m["ssm.state_size"],m["ssm.group_count"],m["ssm.time_step_rank"]
        q,k,v = convolved.split([keys*d,keys*d,heads*d],-1)
        size = len(h)
        q = F.normalize(q.reshape(size,keys,d),dim=-1).repeat(1,heads//keys,1)
        k = F.normalize(k.reshape(size,keys,d),dim=-1).repeat(1,heads//keys,1)
        v = v.reshape(size,heads,d)
        decay = (F.softplus(linear("ssm_alpha")+w[p+"ssm_dt.bias"])*w[p+"ssm_a"]).exp()
        beta = linear("ssm_beta").sigmoid()
        state = cache.get((p,"state"))
        if state is None:
            state = v.new_zeros(heads,d,d)
        result=[]
        for t in range(size):
            state.mul_(decay[t,:,None,None])
            residual = (v[t]-torch.bmm(k[t,:,None],state).squeeze(1))*beta[t,:,None]
            state.add_(k[t,:,:,None]*residual[:,None,:])
            result.append(torch.bmm(q[t,:,None],state).squeeze(1)*d**-.5)
        cache[p,"state"] = state
        attended = self.norm(torch.stack(result),w[p+"ssm_norm.weight"])
        out = attended*F.silu(linear("attn_gate").reshape(size,heads,d))
        return F.linear(out.flatten(1).to(h.dtype),w[p+"ssm_out.weight"])

    def attention(self,h,p,cache,offset):
        w,m = self.weights,self.meta
        dim,rot = m["attention.key_length"],m["rope.dimension_count"]
        qg = F.linear(h,w[p+"attn_q.weight"]).view(len(h),-1,2*dim)
        q,gate = qg.chunk(2,-1)
        k,v = [F.linear(h,w[p+"attn_"+s+".weight"]).view(len(h),-1,dim) for s in ("k","v")]
        freq = m["rope.freq_base"] ** (-torch.arange(0,rot,2,device=h.device).float()/rot)
        phase = torch.outer(torch.arange(offset,offset+len(h),device=h.device).float(),freq)[:,None,:]
        def rotate(x,name):
            x = self.norm(x,w[p+"attn_"+name+"_norm.weight"])
            a,b = x[...,:rot].chunk(2,-1)
            cs,sn = phase.cos(),phase.sin()
            return torch.cat((a*cs-b*sn,b*cs+a*sn,x[...,rot:]),-1).to(h.dtype)
        q,k = rotate(q,"q"),rotate(k,"k")
        if offset:
            oldk,oldv = cache[p]
            k,v = torch.cat((oldk,k)),torch.cat((oldv,v))
        cache[p] = k,v
        mask = None
        if offset and len(h)>1:
            mask = torch.arange(len(k),device=h.device)[None,:] <= torch.arange(offset,offset+len(h),device=h.device)[:,None]
        out = F.scaled_dot_product_attention(q.transpose(0,1)[None],k.transpose(0,1)[None],v.transpose(0,1)[None],
                    attn_mask=mask,is_causal=not offset and len(h)>1,enable_gqa=True)[0].transpose(0,1)
        return F.linear((out*gate.sigmoid()).flatten(1),w[p+"attn_output.weight"])

    @torch.inference_mode()
    def forward(self,ids,cache,offset):
        if len(ids)>128:
            for start in range(0,len(ids),128):
                logits=self.forward(ids[start:start+128],cache,offset+start)
            return logits
        w=self.weights
        emb=w["token_embd.weight"]
        x=F.embedding(torch.tensor(ids,device=emb.device),emb)
        for i,dev in enumerate(self.devices):
            p=f"blk.{i}."
            x=x.to(dev)
            h=self.norm(x,w[p+"attn_norm.weight"])
            x=x+(self.attention(h,p,cache,offset) if p+"attn_q.weight" in w else self.recurrent(h,p,cache))
            h=self.norm(x,w[p+"post_attention_norm.weight"])
            x=x+F.linear(F.silu(F.linear(h,w[p+"ffn_gate.weight"]))*F.linear(h,w[p+"ffn_up.weight"]),w[p+"ffn_down.weight"])
        head=w.get("output.weight",emb)
        return F.linear(self.norm(x[-1],w["output_norm.weight"]).to(head.device),head).float()
