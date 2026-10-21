"""Muon/AdamW with independent, correctly oriented expert-bank matrices.

Uses the unchanged upstream muon_update, vendored with MIT license/provenance.
Bank tensors are [block,input,output]; Muon sees each [output,input] matrix.
Chunking limits optimizer temporary memory without merging independent blocks.
Routing, lexical embeddings, readout, initial state and biases use AdamW.
"""
import torch
from .muon_reference import muon_update


class BatchedMuon(torch.optim.Optimizer):
    def __init__(self, groups, lr=.02, momentum=.95, weight_decay=.01, chunk_size=32):
        super().__init__(groups, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                     chunk_size=chunk_size, transpose=False))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError('Closure not supported')
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                buffer = state['momentum_buffer']
                if p.ndim == 3:
                    for start in range(0,len(p),group['chunk_size']):
                        end = start+group['chunk_size']
                        gradient, momentum = p.grad[start:end], buffer[start:end]
                        if group['transpose']:
                            gradient,momentum = gradient.mT,momentum.mT
                        update = muon_update(gradient,momentum,beta=group['momentum'],ns_steps=5)
                        if group['transpose']:
                            update = update.mT
                        p[start:end].mul_(1-group['lr']*group['weight_decay'])
                        p[start:end].add_(update.to(p.dtype),alpha=-group['lr'])
                elif p.ndim == 2 and not group['transpose']:
                    update = muon_update(p.grad,buffer,beta=group['momentum'],ns_steps=5)
                    p.mul_(1-group['lr']*group['weight_decay'])
                    p.add_(update.to(p.dtype),alpha=-group['lr'])
                else:
                    raise ValueError('Unsupported Muon matrix shape')


class MuonAdam:
    def __init__(self, model, muon_lr=.02, adam_lr=.0003, weight_decay=.01):
        named = dict(model.named_parameters())
        bank_names = ['up','down']
        matrix_names = ['qkv.weight','attention_out.weight']
        muon_names = bank_names+matrix_names
        adam_names = [name for name in named if name not in muon_names]
        assert len(muon_names)+len(adam_names) == len(named)
        self.muon = BatchedMuon([
            dict(params=[named[n] for n in bank_names], transpose=True),
            dict(params=[named[n] for n in matrix_names], transpose=False),
        ], lr=muon_lr, weight_decay=weight_decay)
        self.adam = torch.optim.AdamW([named[n] for n in adam_names], lr=adam_lr,
            betas=(.9,.95), eps=1e-8, weight_decay=weight_decay, foreach=False)
        self.group_names = dict(muon=muon_names, adam=adam_names)
        self.param_groups = self.muon.param_groups+self.adam.param_groups
        for group in self.muon.param_groups:
            group['initial_lr'] = muon_lr
        for group in self.adam.param_groups:
            group['initial_lr'] = adam_lr

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def set_multiplier(self, multiplier):
        for group in self.param_groups:
            group['lr'] = group['initial_lr']*multiplier

    def step(self):
        self.muon.step()
        self.adam.step()

    def state_dict(self):
        return dict(muon=self.muon.state_dict(), adam=self.adam.state_dict(), group_names=self.group_names)

    def load_state_dict(self, state):
        if state['group_names'] != self.group_names:
            raise ValueError('Optimizer grouping changed')
        self.muon.load_state_dict(state['muon'])
        self.adam.load_state_dict(state['adam'])
        self.param_groups = self.muon.param_groups+self.adam.param_groups
