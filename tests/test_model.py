"""RoPE causality, independent Muon matrices, full-shape CUDA and lossless data."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.trainers import BpeTrainer

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments'),str(ROOT/'tests')]
from gravemind.model import Gravemind as AtomicRoPE,rope
from gravemind.optim import BatchedMuon,MuonAdam
from gravemind.optim.muon_reference import muon_update
import prepare_data as data
import run_gravemind as runner


def tiny():
    return AtomicRoPE(vocab_size=32,blocks=12,lexical_inputs=8,width=16,ports=4,
        hidden=8,top_k=2,rounds=2,router_width=8,context=16,heads=2)


class FakeCorpus:
    def sample(self,rng):
        return torch.tensor([rng.randrange(4,32) for _ in range(17)])


def fixture(root):
    root.mkdir()
    tokenizer=Tokenizer(BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer=ByteLevel(add_prefix_space=False)
    tokenizer.decoder=ByteDecoder()
    text='A small test with literal [EOS], unicode café and many words to merge together.'
    tokenizer.train_from_iterator([text]*30,BpeTrainer(vocab_size=300,initial_alphabet=ByteLevel.alphabet(),
        special_tokens=['[PAD]','[UNK]','[BOS]','[EOS]'],show_progress=False))
    tokenizer.save(str(root/'tokenizer.json'))
    for domain in ('edu','web','books'):
        directory=root/domain
        directory.mkdir()
        for split in ('train','validation','test'):
            original=text if split=='train' else text+' Reserved '+split
            ids=[2]+tokenizer.encode(original).ids+[3]
            np.asarray(ids,dtype=np.uint16).tofile(directory/(split+'.bin'))
            np.save(directory/(split+'_index.npy'),np.array([[0,len(ids)]]))
            (directory/(split+'_documents.jsonl')).write_text(json.dumps(dict(offset=0,tokens=len(ids),
                source_sha256=hashlib.sha256(original.encode()).hexdigest()))+'\n',encoding='utf-8')
        data.write(directory/'dataset.json',dict(dataset='unit',splits={s:dict(documents=1) for s in ('train','validation','test')}))
    return tokenizer


class BigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False

    def test_rope_norm_and_relative_rotation(self):
        torch.manual_seed(3)
        q,k=torch.randn(2,2,8,8),torch.randn(2,2,8,8)
        qr,kr=rope(q),rope(k)
        torch.testing.assert_close(q.norm(dim=-1),qr.norm(dim=-1))
        shifted_q=rope(F.pad(q,(0,0,5,0)))[:,:,5:]
        shifted_k=rope(F.pad(k,(0,0,5,0)))[:,:,5:]
        torch.testing.assert_close(qr@kr.mT,shifted_q@shifted_k.mT,rtol=1e-5,atol=2e-6)

    def test_model_causal_and_lexically_covered(self):
        model=tiny()
        self.assertNotIn('positions',dict(model.named_parameters()))
        self.assertTrue(bool(model.lexical_membership.any(-1).all()))
        tokens=torch.randint(4,32,(2,16))
        for depth in (1,2,4):
            before=model(tokens,rounds=depth)[0]
            altered=tokens.clone()
            altered[:,8:]=(altered[:,8:]+1)%32
            after=model(altered,rounds=depth)[0]
            torch.testing.assert_close(before[:,:8],after[:,:8],rtol=0,atol=0)
        with self.assertRaises(ValueError):
            AtomicRoPE(vocab_size=32,blocks=12,lexical_inputs=8,width=15,heads=3)

    def test_muon_banks_match_independent_upstream_matrices(self):
        torch.manual_seed(4)
        p=torch.nn.Parameter(torch.randn(4,8,6))
        expected=p.detach().clone()
        momentum=torch.zeros_like(p)
        optimizer=BatchedMuon([dict(params=[p],transpose=True)],lr=.02,weight_decay=.01,chunk_size=2)
        for _ in range(3):
            gradient=torch.randn_like(p)
            gradient[3].zero_()
            p.grad=gradient.clone()
            optimizer.step()
            for i in range(4):
                update=muon_update(gradient[i].mT.clone(),momentum[i].mT,beta=.95,ns_steps=5).mT
                expected[i].mul_(1-.02*.01).add_(update.float(),alpha=-.02)
            torch.testing.assert_close(p,expected,rtol=0,atol=0)

    def test_no_cross_block_update_and_parameter_partition(self):
        p=torch.nn.Parameter(torch.randn(3,8,4))
        original=p.detach().clone()
        p.grad=torch.zeros_like(p)
        p.grad[0].fill_(1)
        optimizer=BatchedMuon([dict(params=[p],transpose=True)],weight_decay=0.)
        optimizer.step()
        torch.testing.assert_close(p[1:],original[1:],rtol=0,atol=0)
        model=tiny()
        opt=MuonAdam(model)
        muon=opt.group_names['muon']
        self.assertEqual(set(muon),{'up','down','qkv.weight','attention_out.weight'})
        self.assertIn('up_bias',opt.group_names['adam'])
        self.assertIn('route_keys',opt.group_names['adam'])
        self.assertIn('readout.weight',opt.group_names['adam'])
        self.assertIn('route_tokens.weight',opt.group_names['adam'])
        self.assertEqual(len({id(p) for g in opt.param_groups for p in g['params']}),len(list(model.parameters())))

    def resume(self,device,precision):
        torch.manual_seed(8)
        model=tiny().to(device)
        optimizer=MuonAdam(model)
        rng=random.Random(11)
        config=dict(device=device,precision=precision,context=16,microbatch=2,accumulation=2,rounds=2,balance_weight=.01)
        first=runner.train_update(model,optimizer,[FakeCorpus()],[1.],rng,config,'00'*32)
        state=copy.deepcopy(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),data_rng=rng.getstate(),architecture=runner.architecture_contract(model),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else []))
        expected=runner.train_update(model,optimizer,[FakeCorpus()],[1.],rng,config,first['stream_sha256'])
        other=tiny().to(device)
        other_opt=MuonAdam(other)
        other_rng=random.Random(99)
        runner.restore(state,other,other_opt,other_rng)
        actual=runner.train_update(other,other_opt,[FakeCorpus()],[1.],other_rng,config,first['stream_sha256'])
        self.assertEqual(expected['nll'],actual['nll'])
        self.assertEqual(expected['stream_sha256'],actual['stream_sha256'])
        self.assertEqual(rng.getstate(),other_rng.getstate())
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,other.state_dict()[key],rtol=0,atol=0)
        for key in ('muon','adam'):
            a=optimizer.state_dict()[key]['state']
            b=other_opt.state_dict()[key]['state']
            for i in a:
                for name in a[i]:
                    torch.testing.assert_close(a[i][name],b[i][name],rtol=0,atol=0)
        other.rope_base=20000.
        with self.assertRaises(ValueError):
            runner.restore(state,other,other_opt,other_rng)

    def test_exact_cpu_resume(self):
        self.resume('cpu','fp32')

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_exact_bf16_cuda_resume(self):
        self.resume('cuda','bf16')

    def test_lossless_split_preserving_data_and_train_only_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=fixture(root/'source')
            fit_a=root/'fit_a'
            fit_b=root/'fit_b'
            fit_a.mkdir()
            fit_b.mkdir()
            a=data.fit(root/'source',fit_a,vocabulary=300,budgets=dict(edu=10000,web=10000,books=10000))
            # Holdout mutation cannot affect tokenizer fitting.
            path=root/'source/edu/validation.bin'
            path.write_bytes(b'unreadable holdout')
            b=data.fit(root/'source',fit_b,vocabulary=300,budgets=dict(edu=10000,web=10000,books=10000))
            self.assertEqual(a.to_str(),b.to_str())
            destination=root/'encoded'
            manifest=data.reencode(root/'source/books',destination,old,a,data.sha(fit_a/'tokenizer.json'))
            for split in ('train','validation','test'):
                before=list(data.texts(root/'source/books',split,old))
                after=list(data.texts(destination,split,a))
                self.assertEqual(before,after)
                self.assertEqual(manifest['splits'][split]['documents'],1)
            fit_record=json.loads((fit_a/'tokenizer_fit.json').read_text())
            self.assertTrue(fit_record['train_only'])

    def test_runner_final_only_checkpoint_and_resumable_metadata(self):
        class TestCorpus(FakeCorpus):
            def __init__(self,*args):
                pass
            def evaluation(self,limit):
                return torch.arange(4,21).repeat(2,1)
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            tok=fixture(root/'source')
            output=root/'output'
            output.mkdir()
            data.write(output/'approved_manifest.json',dict(unit=True))
            config=dict(device='cpu',precision='fp32',context=16,microbatch=1,accumulation=1,rounds=2,
                checkpoint_seconds=1800,budget_seconds=.3,warmup_steps=1,lr_floor=.1,
                tokenizer=str(root/'source/tokenizer.json'),tokenizer_sha256=data.sha(root/'source/tokenizer.json'),
                corpora=[dict(name='test',path=str(root/'source/books'),sha256='unit',weight=1.)],
                seed=7,data_seed=11,muon_lr=.02,adam_lr=.0003,weight_decay=.01,
                eval_windows=2,telemetry_seconds=30,eval_seconds=300,log_seconds=30,
                sample_seconds=1800,sample_prompts=[],sample_tokens=8,balance_weight=.01,keep_awake=False,resume=None)
            constructor=lambda:AtomicRoPE(vocab_size=tok.get_vocab_size(),blocks=40,lexical_inputs=8,
                width=16,ports=4,hidden=8,router_width=8,top_k=2,context=16,heads=2)
            with patch.object(runner,'Corpus',TestCorpus),patch.object(runner,'verify_dataset',return_value=dict(tokenizer_sha256=config['tokenizer_sha256'])):
                runner.run(constructor,output,config)
            results=json.loads((output/'results.json').read_text())
            self.assertEqual(results['status'],'complete')
            self.assertGreater(results['progress']['step'],0)
            self.assertEqual(len(list(output.glob('*.pt'))),1)
            self.assertEqual(len((output/'checkpoint_history.jsonl').read_text().splitlines()),1)
            state=torch.load(output/'last.pt',weights_only=False)
            self.assertEqual(state['manifest_sha256'],data.sha(output/'approved_manifest.json'))
            self.assertEqual(set(state['optimizer']),{'muon','adam','group_names'})
            self.assertEqual(state['training_contract']['checkpoint_seconds'],1800)
            with self.assertRaises(ValueError):
                runner.run(constructor,output,dict(config,checkpoint_seconds=120))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_production_bf16_forward_backward_and_muon_step(self):
        torch.manual_seed(7)
        model=AtomicRoPE().cuda()
        self.assertEqual(sum(p.numel() for p in model.parameters()),96621008)
        self.assertTrue(bool(model.lexical_membership.any(-1).all()))
        optimizer=MuonAdam(model)
        tokens=torch.randint(4,50000,(1,512),device='cuda')
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,balance=model(tokens,capture=True)
            loss=F.cross_entropy(logits.float().flatten(0,1),tokens.flatten())+.01*balance
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        self.assertEqual(len(model.last_routes),2)
        record=dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),parameters=96621008,
                    shape=[1,512],passes=2,finite_loss=float(loss.detach()),grad_norm=float(norm),
                    full_muon_adam_step=True,precision='BF16 activations, FP32 parameters/router/state')
        (ROOT/'results').mkdir(exist_ok=True)
        data.write(ROOT/'results/atomic_big_full_shape_unit_check.json',record)
        del model,optimizer,logits,loss
        torch.cuda.empty_cache()


if __name__=='__main__':
    unittest.main()
