"""Source-gated, eight-hour fresh RoPE/BPE/Muon atomic model run.

One two-pass model; half-hour rolling saves, no accumulating best checkpoints.
BF16 activations with FP32 parameters, router and optimizer state. No baseline.
"""
from contextlib import nullcontext
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from gravemind.optim import MuonAdam
from gravemind.io import sha,write
from gravemind.data import Corpus,verify_dataset
from gravemind.io import atomic_save
from gravemind.telemetry import Telemetry
from gravemind.artifacts import resolve_artifact

ROOT = Path(__file__).resolve().parents[1]


def tensor_digest(model):
    digest=hashlib.sha256()
    for key,value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def architecture_contract(model):
    layout=hashlib.sha256()
    for value in (model.token_addresses,model.read_addresses,model.write_addresses):
        layout.update(value.detach().cpu().numpy().tobytes())
    return dict(vocab_size=model.vocab_size,blocks=model.blocks,width=model.width,
        ports=model.ports,top_k=model.top_k,rounds=model.rounds,context=model.context,
        heads=model.heads,rope_base=model.rope_base,layout_sha256=layout.hexdigest(),
        parameter_shapes={key:list(value.shape) for key,value in model.named_parameters()})


def autocast(device, precision):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.startswith('cuda') and precision=='bf16' else nullcontext()


def multiplier(config, step, seconds):
    warmup = min(1.,step/config['warmup_steps'])
    progress = min(1.,max(0.,seconds/config['budget_seconds']))
    return warmup*(config['lr_floor']+(1-config['lr_floor'])*.5*(1+math.cos(math.pi*progress)))


def train_update(model,optimizer,corpora,weights,rng,config,stream_digest):
    model.train()
    optimizer.zero_grad()
    device = config['device']
    losses,balances = [],[]
    counts = [0]*len(corpora)
    route_counts = torch.zeros((config['rounds'],model.blocks),dtype=torch.long)
    for _ in range(config['accumulation']):
        domains = rng.choices(range(len(corpora)),weights=weights,k=config['microbatch'])
        batch = torch.stack([corpora[i].sample(rng) for i in domains])
        stream_digest = hashlib.sha256(bytes.fromhex(stream_digest)+batch.numpy().tobytes()).hexdigest()
        batch = batch.to(device)
        with autocast(device,config['precision']):
            logits,balance = model(batch[:,:-1],rounds=config['rounds'],capture=True)
            ce = F.cross_entropy(logits.float().flatten(0,1),batch[:,1:].flatten())
            loss = (ce+config['balance_weight']*balance)/config['accumulation']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite big-model loss')
        loss.backward()
        losses.append(float(ce.detach()))
        balances.append(float(balance.detach()))
        for domain in domains:
            counts[domain] += config['context']
        for p,ids in enumerate(model.last_routes):
            route_counts[p] += torch.bincount(ids.flatten().cpu(),minlength=model.blocks)
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    optimizer.step()
    return dict(nll=float(np.mean(losses)),balance=float(np.mean(balances)),grad_norm=norm,
        domain_tokens=counts,route_counts=route_counts,stream_sha256=stream_digest)


@torch.no_grad()
def assess(model,rows,config,depth,byte_lengths):
    model.eval()
    total = count = source_bytes = 0
    for start in range(0,len(rows),config['microbatch']):
        batch = rows[start:start+config['microbatch']].to(config['device'])
        with autocast(config['device'],config['precision']):
            logits,_ = model(batch[:,:-1],rounds=depth)
        total += float(F.cross_entropy(logits.float().flatten(0,1),batch[:,1:].flatten(),reduction='sum'))
        count += batch[:,1:].numel()
        source_bytes += int(byte_lengths[batch[:,1:].cpu()].sum())
    return dict(nll=total/count,perplexity=math.exp(total/count),tokens=count,
        source_bytes_excluding_specials=source_bytes,bits_per_byte=total/(math.log(2)*source_bytes) if source_bytes else None)


@torch.no_grad()
def generate(model,tokenizer,config):
    model.eval()
    outputs=[]
    for j,prompt in enumerate(config['sample_prompts']):
        for mode in ('greedy','sampled'):
            generator=torch.Generator(device=config['device']).manual_seed(20261021+j)
            ids=[2]+tokenizer.encode(prompt,add_special_tokens=False).ids
            generated=[]
            for _ in range(config['sample_tokens']):
                with autocast(config['device'],config['precision']):
                    logits,_=model(torch.tensor([ids[-model.context:]],device=config['device']),rounds=config['rounds'])
                scores=logits[0,-1].float().clone()
                scores[[0,1,2]]=-torch.inf
                if mode=='greedy':
                    token=int(scores.argmax())
                else:
                    values,indices=(scores/.8).topk(min(40,len(scores)))
                    token=int(indices[torch.multinomial(values.softmax(0),1,generator=generator)])
                ids.append(token)
                generated.append(token)
                if token==3:
                    break
            outputs.append(dict(prompt=prompt,mode=mode,continuation=tokenizer.decode(generated),eos=ids[-1]==3))
    return outputs


def restore(checkpoint,model,optimizer,rng):
    if checkpoint['architecture']!=architecture_contract(model):
        raise ValueError('Resume architecture differs, including RoPE or address layout')
    model.load_state_dict(checkpoint['model'],strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    rng.setstate(checkpoint['data_rng'])
    torch.set_rng_state(checkpoint['torch_rng'].cpu())
    if next(model.parameters()).is_cuda:
        torch.cuda.set_rng_state_all([x.cpu() for x in checkpoint['cuda_rng']])


def run(constructor,output_dir,config):
    if config['checkpoint_seconds']!=1800 or config['rounds']!=2:
        raise ValueError('Expected half-hour checkpoints and two passes')
    output=Path(output_dir)
    manifest_hash=sha(output/'approved_manifest.json')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=config['device']
    cuda=device.startswith('cuda')
    if cuda and config['precision']=='bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 unsupported')
    if sha(resolve_artifact(config['tokenizer']))!=config['tokenizer_sha256']:
        raise ValueError('Tokenizer changed')
    tokenizer=Tokenizer.from_file(str(resolve_artifact(config['tokenizer'])))
    if json.loads(tokenizer.to_str())['model']['type']!='BPE':
        raise ValueError('Expected BPE')
    byte_lengths=torch.tensor([0 if i<4 else len(tokenizer.id_to_token(i)) for i in range(tokenizer.get_vocab_size())])
    train,validation,weights=[],{},[]
    telemetry=None
    awake=False
    try:
        for entry in config['corpora']:
            directory=resolve_artifact(entry['path'])
            manifest=verify_dataset(directory,entry['sha256'])
            if manifest['tokenizer_sha256']!=config['tokenizer_sha256']:
                raise ValueError('Corpus tokenizer changed')
            train.append(Corpus(directory,'train',config['context']))
            val=Corpus(directory,'validation',config['context'])
            validation[entry['name']]=val.evaluation(config['eval_windows'])
            val.close()
            weights.append(entry['weight'])
        torch.manual_seed(config['seed'])
        model=constructor().to(device)
        if model.context!=config['context'] or model.vocab_size!=tokenizer.get_vocab_size():
            raise ValueError('Model/corpus configuration differs')
        optimizer=MuonAdam(model,muon_lr=config['muon_lr'],adam_lr=config['adam_lr'],weight_decay=config['weight_decay'])
        rng=random.Random(config['data_seed'])
        contract={k:v for k,v in config.items() if k!='resume'}
        progress=dict(step=0,targets=0,active_seconds=0.,train_seconds=0.,best_validation_nll=None,
            domain_tokens=[0]*len(train),route_counts=[[0]*model.blocks for _ in range(2)],stream_sha256='00'*32)
        if config.get('resume'):
            parent_path=resolve_artifact(config['resume']['path'])
            if sha(parent_path)!=config['resume']['sha256']:
                raise ValueError('Resume identity changed')
            parent=torch.load(parent_path,map_location=device,weights_only=False)
            if parent['training_contract']!=contract:
                raise ValueError('Resume contract changed')
            restore(parent,model,optimizer,rng)
            progress=parent['progress']
            del parent
        write(output/'environment.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(0) if cuda else 'cpu',precision=config['precision'],
            parameters_precision='float32',parameter_count=sum(p.numel() for p in model.parameters()),
            optimizer_groups=optimizer.group_names,fresh=not bool(config.get('resume')),
            initial_state_sha256=tensor_digest(model)))
        write(output/'block_addresses.json',dict(blocks=[dict(block=i,token_ids=model.token_addresses[i].tolist(),
            reads=model.read_addresses[i].tolist(),writes=model.write_addresses[i].tolist()) for i in range(model.blocks)],
            workspace_semantics='Latent; no established concept meanings'))
        telemetry=Telemetry(output/'gpu_telemetry.jsonl',config['telemetry_seconds'],cuda)
        telemetry.start()
        if os.name=='nt' and config.get('keep_awake'):
            if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
                raise OSError('Keep awake failed')
            awake=True
        prior=progress['active_seconds']
        started=time.monotonic()
        last_save=last_eval=last_log=last_sample=prior
        latest=None
        recent=[]
        status='complete'
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        def elapsed():
            return prior+time.monotonic()-started
        def validate(depth=2):
            domains={name:assess(model,rows,config,depth,byte_lengths) for name,rows in validation.items()}
            return dict(step=progress['step'],rounds=depth,
                weighted_nll=sum(e['weight']*domains[e['name']]['nll'] for e in config['corpora'])/sum(weights),domains=domains)
        def save():
            progress['active_seconds']=elapsed()
            atomic_save(dict(big_schema=1,model=model.state_dict(),optimizer=optimizer.state_dict(),
                data_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if cuda else [],
                progress=progress.copy(),training_contract=contract,architecture=architecture_contract(model),
                manifest_sha256=manifest_hash,validation=latest),output/'last.pt')
            with (output/'checkpoint_history.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(step=progress['step'],seconds=progress['active_seconds'],sha256=sha(output/'last.pt')))+'\n')
        def log(event,**extra):
            record=dict(event=event,step=progress['step'],targets=progress['targets'],seconds=elapsed(),
                train_seconds=progress['train_seconds'],validation=latest,best_nll=progress['best_validation_nll'],
                domain_tokens=progress['domain_tokens'],manifest_sha256=manifest_hash,**extra)
            write(output/'status.json',record)
            with (output/'history.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        latest=validate()
        if progress['best_validation_nll'] is None:
            progress['best_validation_nll']=latest['weighted_nll']
        log('initial')
        while elapsed()<config['budget_seconds']:
            progress['step']+=1
            scale=multiplier(config,progress['step'],elapsed())
            optimizer.set_multiplier(scale)
            tick=time.monotonic()
            row=train_update(model,optimizer,train,weights,rng,config,progress['stream_sha256'])
            if cuda:
                torch.cuda.synchronize()
            progress['train_seconds']+=time.monotonic()-tick
            progress['targets']+=config['context']*config['microbatch']*config['accumulation']
            progress['domain_tokens']=[a+b for a,b in zip(progress['domain_tokens'],row['domain_tokens'])]
            progress['route_counts']=(torch.tensor(progress['route_counts'])+row['route_counts']).tolist()
            progress['stream_sha256']=row['stream_sha256']
            recent.append(row['nll'])
            now=elapsed()
            if now-last_eval>=config['eval_seconds']:
                latest=validate()
                progress['best_validation_nll']=min(progress['best_validation_nll'],latest['weighted_nll'])
                with (output/'validation.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(latest)+'\n')
                last_eval=elapsed()
            if now-last_save>=1800:
                save()
                last_save=elapsed()
            if now-last_sample>=config['sample_seconds']:
                with (output/'samples.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(step=progress['step'],samples=generate(model,tokenizer,config)))+'\n')
                last_sample=elapsed()
            if now-last_log>=config['log_seconds']:
                log('progress',training_nll=float(np.mean(recent)),balance=row['balance'],grad_norm=row['grad_norm'],
                    muon_lr=optimizer.muon.param_groups[0]['lr'],adam_lr=optimizer.adam.param_groups[0]['lr'],
                    train_targets_per_second=progress['targets']/max(1e-9,progress['train_seconds']),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None)
                recent=[]
                last_log=elapsed()
            if progress['step']%10==0 and (output/'control.json').exists() and json.loads((output/'control.json').read_text()).get('stop'):
                status='paused'
                break
        latest=validate()
        progress['best_validation_nll']=min(progress['best_validation_nll'],latest['weighted_nll'])
        save()
        rollouts={str(d):validate(d) for d in (1,2,4)}
        write(output/'samples.json',generate(model,tokenizer,config))
        assert sum(progress['domain_tokens'])==progress['targets']
        assert np.sum(progress['route_counts'])==progress['targets']*2*model.top_k
        write(output/'results.json',dict(status=status,progress=progress,validation=latest,final_rollouts=rollouts,
            manifest_sha256=manifest_hash,parameter_count=sum(p.numel() for p in model.parameters()),
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
            checkpoint_sha256=sha(output/'last.pt'),held_out_test_evaluated=False,baseline_included=False,
            comparison='Raw NLL is not comparable with 5000-token vocabulary results.'))
        log('complete' if status=='complete' else 'paused')
    except BaseException as error:
        write(output/'failure.json',dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        if telemetry:
            telemetry.close()
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        for corpus in train:
            corpus.close()


if __name__ == '__main__':
    from source_consistency import require_registered_runner
    require_registered_runner(__file__)
