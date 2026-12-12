"""Independent, randomly initialized image-conditioned autoregressive Transformer."""
import json
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

CONFIG=dict(width=512,layers=8,heads=8,ff=2048,dropout=.1,max_length=256,image_tokens=197,vision_width=768)

class Tokenizer:
    PAD,BOS,USER,ASSISTANT,END=range(5)
    def __init__(self):
        self.tokens=['<pad>','<bos>','<image>','<answer>','<end>']+sorted(set('0123456789{}":,xy'))
        self.lookup={s:i for i,s in enumerate(self.tokens)}
    def encode(self,xy):return [self.lookup[c] for c in json.dumps(xy,separators=(',',':'))]+[self.END]
    def decode(self,ids):return ''.join(self.tokens[i] for i in ids if i>=5)

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__();self.heads=c['heads'];self.dropout=c['dropout'];self.qkv=nn.Linear(c['width'],3*c['width']);self.out=nn.Linear(c['width'],c['width'])
    def project(self, x):
        batch, length, width = x.shape
        return self.qkv(x).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)

    def attend(self, q, k, v, *, causal):
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).flatten(2))

    def forward(self, x):
        return self.attend(*self.project(x), causal=True)

    def prefill(self, x, extra_tokens):
        q, k, v = self.project(x)
        length = x.shape[1]
        shape = (*k.shape[:-2], length + extra_tokens, k.shape[-1])
        keys, values = k.new_empty(shape), v.new_empty(shape)
        keys[..., :length, :] = k
        values[..., :length, :] = v
        return self.attend(q, k, v, causal=True), (keys, values)

    def decode(self, x, cache, position):
        q, k, v = self.project(x)
        keys, values = cache
        keys[..., position:position + 1, :] = k
        values[..., position:position + 1, :] = v
        # The single query is the newest token and can see the full occupied cache.
        return self.attend(q, keys[..., :position + 1, :], values[..., :position + 1, :], causal=False)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__();self.n1=nn.LayerNorm(c['width']);self.n2=nn.LayerNorm(c['width']);self.attention=Attention(c);self.drop=nn.Dropout(c['dropout']);self.mlp=nn.Sequential(nn.Linear(c['width'],c['ff']),nn.GELU(),nn.Linear(c['ff'],c['width']),nn.Dropout(c['dropout']))
    def residual(self, x, attention):
        x = x + self.drop(attention)
        return x + self.mlp(self.n2(x))

    def forward(self, x):
        return self.residual(x, self.attention(self.n1(x)))

    def prefill(self, x, extra_tokens):
        attention, cache = self.attention.prefill(self.n1(x), extra_tokens)
        return self.residual(x, attention), cache

    def decode(self, x, cache, position):
        return self.residual(x, self.attention.decode(self.n1(x), cache, position))

class ClickTransformer(nn.Module):
    def __init__(self,vocab,config=None):
        super().__init__();self.config=dict(config or CONFIG);c=self.config
        self.embedding=nn.Embedding(vocab,c['width']);self.position=nn.Embedding(c['max_length'],c['width']);self.projector=nn.Sequential(nn.LayerNorm(c['vision_width']),nn.Linear(c['vision_width'],c['width']))
        self.blocks=nn.ModuleList(Block(c) for _ in range(c['layers']));self.norm=nn.LayerNorm(c['width']);self.head=nn.Linear(c['width'],vocab,bias=False)
        self.apply(self.initialize);self.head.weight=self.embedding.weight
    @staticmethod
    def initialize(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None:nn.init.zeros_(m.bias)
    def forward(self,ids,features):
        assert ids.shape[1]<=self.config['max_length']
        x=self.embedding(ids);x[:,2:787]=self.projector(features).to(x.dtype)
        x=x+self.position(torch.arange(ids.shape[1],device=ids.device))[None]
        for block in self.blocks:
            x=checkpoint(block,x,use_reentrant=False) if self.training and torch.is_grad_enabled() else block(x)
        return self.head(self.norm(x))
