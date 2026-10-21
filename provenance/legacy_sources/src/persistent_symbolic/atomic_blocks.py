"""Sparse atomic language blocks with explicit lexical inputs and a shared latent bus.

This is a neural architecture, not a symbolic reasoner. Only lexical input addresses
are grounded. Workspace coordinates are learned latent features. All arms use the
same causal communication module; sparse arms share the identical expert bank.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class AtomicBlockStudy(nn.Module):
    def __init__(self, vocab_size=5000, blocks=192, lexical_inputs=64, width=128,
                 ports=32, hidden=32, top_k=4, rounds=3, router_width=32,
                 context=128, address_seed=41):
        super().__init__()
        if blocks * lexical_inputs < vocab_size:
            raise ValueError('Lexical address inventory must cover the vocabulary')
        if ports > width or not 1 <= top_k <= blocks:
            raise ValueError('Invalid ports / routing budget')
        self.vocab_size, self.blocks = vocab_size, blocks
        self.width, self.ports, self.top_k = width, ports, top_k
        self.rounds, self.context = rounds, context
        self.arm = 'routed'
        rng = torch.Generator().manual_seed(address_seed)
        # Balanced random lexical memberships, independent of evaluation data.
        ids = torch.cat([torch.randperm(vocab_size, generator=rng)
                         for _ in range(math.ceil(blocks * lexical_inputs / vocab_size))])
        self.register_buffer('token_addresses', ids[:blocks * lexical_inputs].reshape(blocks, lexical_inputs))
        membership = torch.zeros(vocab_size, blocks, dtype=torch.bool)
        membership[self.token_addresses.flatten(), torch.arange(blocks).repeat_interleave(lexical_inputs)] = True
        self.register_buffer('lexical_membership', membership)
        self.register_buffer('read_addresses', torch.stack([torch.randperm(width, generator=rng)[:ports] for _ in range(blocks)]))
        self.register_buffer('write_addresses', torch.stack([torch.randperm(width, generator=rng)[:ports] for _ in range(blocks)]))
        self.route_tokens = nn.Embedding(vocab_size, router_width)
        self.route_context = nn.Linear(3 * router_width + width, router_width)
        self.route_keys = nn.Parameter(torch.randn(blocks, router_width) * .02)
        inputs = 3 * lexical_inputs + ports
        self.up = nn.Parameter(torch.randn(blocks, inputs, hidden) / math.sqrt(inputs))
        self.up_bias = nn.Parameter(torch.zeros(blocks, hidden))
        self.down = nn.Parameter(torch.randn(blocks, hidden, ports) * .02)
        self.down_bias = nn.Parameter(torch.zeros(blocks, ports))
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.positions = nn.Parameter(torch.randn(context, width) * .02)
        self.readout = nn.Linear(width, vocab_size)
        # Match trainable parameters for a standalone dense control, no unused bank.
        sparse_budget = sum(p.numel() for p in self.parameters())
        shared_budget = sum(p.numel() for m in (self.norm, self.qkv, self.attention_out, self.readout) for p in m.parameters()) + self.positions.numel()
        dense_hidden = max(1, round((sparse_budget - shared_budget - vocab_size * router_width - width)
                                   / (3 * router_width + 2 * width + 1)))
        self.dense_hidden = dense_hidden
        self.last_routes = None

    def set_arm(self, arm):
        if arm not in ('routed', 'one_pass', 'fixed', 'dense'):
            raise ValueError(arm)
        self.arm = arm
        if arm == 'dense':
            # Construct only dense-control trainable parameters, preserving shared
            # causal attention/readout initialized before this call.
            rw = self.route_tokens.embedding_dim
            self.dense = nn.Sequential(nn.Linear(3 * rw + self.width, self.dense_hidden),
                                       nn.GELU(), nn.Linear(self.dense_hidden, self.width))
            for name in ('up', 'up_bias', 'down', 'down_bias', 'route_keys'):
                delattr(self, name)
            del self.route_context
        elif arm == 'fixed':
            self.route_context.requires_grad_(False)
            self.route_keys.requires_grad_(False)
            self.route_tokens.requires_grad_(False)
        return self

    @staticmethod
    def lexical_context(tokens):
        padded = F.pad(tokens, (2, 0), value=-1)
        return torch.stack([padded[:, 2 - lag:2 - lag + tokens.shape[1]] for lag in range(3)], -1)

    def _route_embeddings(self, local):
        return (self.route_tokens(local.clamp_min(0)) * (local >= 0).unsqueeze(-1)).flatten(-2)

    def route(self, local, state, pass_index):
        eligible = (self.lexical_membership[local.clamp_min(0)] & (local >= 0)[..., None]).any(1)
        if self.arm == 'fixed':
            # Same lexical-address prior as learned routing, with deterministic
            # hash-based priorities instead of learned scores.
            code = (local.clamp_min(0) * local.new_tensor([1, 31, 997])).sum(-1) + pass_index * 17
            priority = -((torch.arange(self.blocks, device=code.device)[None] - code[:, None]) % self.blocks).float()
            if pass_index == 0:
                priority = priority + eligible * (self.blocks + 1)
            selected = priority.topk(self.top_k, -1).indices
            return selected, state.new_full(selected.shape, 1. / self.top_k), state.new_zeros(())
        query = torch.tanh(self.route_context(torch.cat([self._route_embeddings(local), state], -1)))
        scores = query @ self.route_keys.T / math.sqrt(query.shape[-1])
        if pass_index == 0:
            scores = scores + 2. * eligible
        probabilities = scores.softmax(-1)
        values, selected = scores.topk(self.top_k, dim=-1)
        # Dispatch is hard; gradients train selected mixing weights and an auxiliary
        # load-balancing objective. Unselected expert weights get zero task gradient.
        weights = values.softmax(-1)
        load = F.one_hot(selected, self.blocks).float().mean((0, 1)).detach()
        balance = self.blocks * (probabilities.mean(0) * load).sum()
        return selected, weights, balance

    def execute(self, local, state, selected, weights):
        addresses = self.token_addresses[selected]
        lexical = (local[:, None, :, None] == addresses[:, :, None, :]).to(state.dtype).flatten(-2)
        read = state[:, None, :].expand(-1, self.top_k, -1).gather(-1, self.read_addresses[selected])
        inputs = torch.cat([lexical, read], -1)
        hidden = F.gelu(torch.einsum('nki,nkih->nkh', inputs, self.up[selected]) + self.up_bias[selected])
        values = torch.einsum('nkh,nkho->nko', hidden, self.down[selected]) + self.down_bias[selected]
        update = state.new_zeros(state.shape)
        update.scatter_add_(1, self.write_addresses[selected].flatten(1), (values * weights[..., None]).flatten(1))
        return state + update

    def communicate(self, state):
        x = self.norm(state)
        q, k, v = self.qkv(x).chunk(3, -1)
        attended = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], is_causal=True)[:, 0]
        return state + self.attention_out(attended)

    def forward(self, tokens, rounds=None, communication=True, capture=False):
        b, t = tokens.shape
        if t > self.context:
            raise ValueError('Sequence exceeds configured context')
        local = self.lexical_context(tokens).reshape(-1, 3)
        state = self.positions[:t][None].expand(b, -1, -1)
        passes = (1 if self.arm == 'one_pass' else self.rounds) if rounds is None else rounds
        balance = state.new_zeros(())
        traces = []
        for p in range(passes):
            flat = state.reshape(-1, self.width)
            if self.arm == 'dense':
                flat = flat + self.dense(torch.cat([self._route_embeddings(local), flat], -1))
            else:
                selected, weights, aux = self.route(local, flat, p)
                flat = self.execute(local, flat, selected, weights)
                balance = balance + aux
                if capture:
                    traces.append(selected.detach())
            state = flat.reshape(b, t, self.width)
            if communication:
                state = self.communicate(state)
        self.last_routes = traces if capture else None
        return self.readout(self.norm(state)), balance / max(passes, 1)
