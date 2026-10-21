"""Larger lexical atomic blocks with a relative-position attention workspace.

Explicit three-lag token predicates remain unchanged. RoPE affects attention Q/K,
not predicate identity. No token embedding is added to the workspace. A learned
position-independent initial state replaces the old absolute-position table.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from persistent_symbolic.atomic_blocks import AtomicBlockStudy


def rope(x, base=10000.):
    dim = x.shape[-1]
    positions = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    frequency = base ** (-torch.arange(0, dim, 2, device=x.device, dtype=torch.float32)/dim)
    angles = positions[:, None]*frequency[None, :]
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even*cos-odd*sin, even*sin+odd*cos), -1).flatten(-2)


class AtomicRoPE(AtomicBlockStudy):
    def __init__(self, vocab_size=50000, blocks=1536, lexical_inputs=64, width=512,
                 ports=64, hidden=128, top_k=4, rounds=2, router_width=128,
                 context=512, address_seed=41, heads=8, rope_base=10000.):
        if width % heads or (width//heads) % 2:
            raise ValueError('RoPE needs an even head dimension')
        super().__init__(vocab_size, blocks, lexical_inputs, width, ports, hidden,
                         top_k, rounds, router_width, context, address_seed)
        del self.positions
        self.initial_state = nn.Parameter(torch.zeros(width))
        self.heads, self.rope_base = heads, rope_base

    def route(self, local, state, pass_index):
        eligible = (self.lexical_membership[local.clamp_min(0)] & (local >= 0)[..., None]).any(1)
        # Keep router arithmetic FP32 under activation autocast.
        with torch.autocast(device_type=state.device.type, enabled=False):
            query = torch.tanh(self.route_context(torch.cat([self._route_embeddings(local), state.float()], -1)))
            scores = query @ self.route_keys.T / math.sqrt(query.shape[-1])
            if pass_index == 0:
                scores = scores+2.*eligible
            probabilities = scores.softmax(-1)
            values, selected = scores.topk(self.top_k, dim=-1)
            weights = values.softmax(-1)
            # Equivalent load statistic without [positions,top_k,blocks] one-hot.
            load = torch.bincount(selected.flatten(), minlength=self.blocks).float()/selected.numel()
            balance = self.blocks*(probabilities.mean(0)*load.detach()).sum()
        return selected, weights, balance

    def communicate(self, state):
        b,t,w = state.shape
        q,k,v = self.qkv(self.norm(state)).reshape(b,t,3,self.heads,w//self.heads).unbind(2)
        q,k,v = (x.transpose(1,2) for x in (q,k,v))
        attended = F.scaled_dot_product_attention(rope(q,self.rope_base), rope(k,self.rope_base), v, is_causal=True)
        attended = attended.transpose(1,2).contiguous().reshape(b,t,w)
        return state+self.attention_out(attended)

    def forward(self, tokens, rounds=None, communication=True, capture=False):
        b,t = tokens.shape
        passes = self.rounds if rounds is None else rounds
        if not 0 < t <= self.context or type(passes) is not int or not 1 <= passes <= 8:
            raise ValueError('Invalid sequence length/depth')
        local = self.lexical_context(tokens).reshape(-1,3)
        state = self.initial_state[None,None,:].expand(b,t,-1)
        balance = state.new_zeros(())
        traces = []
        for p in range(passes):
            flat = state.reshape(-1,self.width)
            selected,weights,aux = self.route(local,flat,p)
            state = self.execute(local,flat,selected,weights).reshape(b,t,self.width)
            if communication:
                state = self.communicate(state)
            balance = balance+aux
            if capture:
                traces.append(selected.detach())
        self.last_routes = traces if capture else None
        return self.readout(self.norm(state)), balance/passes

