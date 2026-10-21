"""Wall-budgeted fresh training or resume of the single-pass atomic model.

The architecture is unchanged. run() is called only by the source gate. No direct
training command is provided. New runner/configuration require their own source pin.
"""
import hashlib
import ctypes
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import tokenizers
from tokenizers import Tokenizer
from torch.nn import functional as F
from run_atomic_blocks import sha, write, evaluate, samples

ROOT = Path(__file__).resolve().parents[1]


class Corpus:
    def __init__(self, directory, split, context):
        self.directory, self.context = Path(directory), context
        manifest = json.loads((self.directory/'dataset.json').read_text())
        if manifest.get('format') == 'uint16_flat_index':
            self.flat=np.memmap(self.directory/(split+'.bin'),dtype=np.uint16,mode='r')
            self.indices=np.load(self.directory/(split+'_index.npy'))
        else:
            with np.load(self.directory/(split+'.npz')) as data:
                self.flat=data['tokens'].copy()
                offsets=data['offsets']
                self.indices=np.stack([offsets[:-1],np.diff(offsets)],1)
        counts=np.maximum(0,self.indices[:,1]-context)
        self.cumulative=np.cumsum(counts)
        self.total_windows=int(self.cumulative[-1])
        if self.total_windows<=0:
            raise ValueError('Corpus has no eligible within-document windows')

    def sample(self,rng):
        rank=rng.randrange(self.total_windows)
        doc=int(np.searchsorted(self.cumulative,rank,side='right'))
        previous=int(self.cumulative[doc-1]) if doc else 0
        start=int(self.indices[doc,0])+rank-previous
        return torch.from_numpy(np.asarray(self.flat[start:start+self.context+1],dtype=np.int64).copy())

    def evaluation(self,limit):
        counts=self.indices[:,1]//(self.context+1)
        cumulative=np.cumsum(counts)
        total=int(cumulative[-1])
        if total<=0:
            raise ValueError('No disjoint evaluation windows')
        rows=[]
        for rank in np.linspace(0,total-1,min(limit,total),dtype=np.int64):
            doc=int(np.searchsorted(cumulative,rank,side='right'))
            previous=int(cumulative[doc-1]) if doc else 0
            start=int(self.indices[doc,0])+(int(rank)-previous)*(self.context+1)
            rows.append(torch.from_numpy(np.asarray(self.flat[start:start+self.context+1],dtype=np.int64).copy()))
        return torch.stack(rows)

    def close(self):
        if isinstance(self.flat,np.memmap):
            self.flat._mmap.close()


def verify_dataset(directory,digest):
    directory=Path(directory)
    if sha(directory/'dataset.json')!=digest:
        raise ValueError(f'Dataset manifest changed: {directory}')
    manifest=json.loads((directory/'dataset.json').read_text())
    for name,expected in manifest['files'].items():
        if sha(directory/name)!=expected:
            raise ValueError(f'Dataset file changed: {directory/name}')
    return manifest


def atomic_save(value,path):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as stream:
        torch.save(value,stream)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def learning_rate(config,step,active_seconds):
    warmup=min(1.,step/max(1,config['warmup_steps']))
    progress=min(1.,max(0.,active_seconds/config['budget_seconds']))
    return config['lr']*warmup*(config['lr_floor']+(1-config['lr_floor'])*.5*(1+math.cos(math.pi*progress)))


def train_update(model,optimizer,corpora,weights,rng,config,lr):
    model.train(); optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr']=lr
    loss_sum=balance_sum=0.
    domain_tokens=[0]*len(corpora)
    route_counts=torch.zeros(model.blocks,dtype=torch.long)
    device=next(model.parameters()).device
    for _ in range(config['accumulation']):
        selected=rng.choices(range(len(corpora)),weights=weights,k=config['microbatch'])
        batch=torch.stack([corpora[i].sample(rng) for i in selected]).to(device)
        logits,balance=model(batch[:,:-1],capture=True)
        ce=F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
        loss=(ce+config['balance_weight']*balance)/config['accumulation']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite continuation loss')
        loss.backward()
        loss_sum+=float(ce.detach())/config['accumulation']
        balance_sum+=float(balance.detach())/config['accumulation']
        for i in selected:
            domain_tokens[i]+=config['context']
        for routes in model.last_routes or []:
            route_counts+=torch.bincount(routes.flatten().cpu(),minlength=model.blocks)
    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    optimizer.step()
    return dict(train_nll=loss_sum,balance=balance_sum,grad_norm=norm,domain_tokens=domain_tokens,route_counts=route_counts)


def snapshot(model,optimizer,rng,progress,config,manifest_sha256,validation=None):
    return dict(continuation_schema=1,model=model.state_dict(),optimizer=optimizer.state_dict(),
        arm='one_pass',progress=progress.copy(),config=config,manifest_sha256=manifest_sha256,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
        data_rng=rng.getstate(),validation=validation)


def restore(checkpoint,model,optimizer,rng,restore_rng=True):
    if checkpoint.get('arm')!='one_pass':
        raise ValueError('Only learned single-pass checkpoints are allowed')
    model.load_state_dict(checkpoint['model'],strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    if restore_rng:
        rng.setstate(checkpoint['data_rng'])
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if next(model.parameters()).is_cuda and checkpoint.get('cuda_rng'):
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng']])


class Telemetry:
    def __init__(self,path,interval,enabled=True):
        self.path,self.interval,self.enabled=Path(path),interval,enabled
        self.stop_event=threading.Event()
        self.thread=None

    def start(self):
        if self.enabled:
            self.thread=threading.Thread(target=self.collect,daemon=True)
            self.thread.start()

    def collect(self):
        while not self.stop_event.is_set():
            row=dict(unix_seconds=time.time())
            try:
                result=subprocess.run(['nvidia-smi','--id=0','--query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu',
                    '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip())
                fields=[v.strip() for v in result.stdout.strip().split(',')]
                row.update(timestamp=fields[0],device=fields[1],utilization_percent=float(fields[2]),
                           memory_used_mib=float(fields[3]),memory_total_mib=float(fields[4]),
                           power_watts=float(fields[5]),temperature_celsius=float(fields[6]))
            except Exception as error:
                row['error']=str(error)
            with self.path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row)+'\n')
            self.stop_event.wait(self.interval)

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=12)


def run(constructor,output_dir,config):
    output=Path(output_dir)
    manifest_hash=sha(output/'approved_manifest.json')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=config['device']
    training=[]; validation={}; weights=[]
    datasets={}
    for entry in config['corpora']:
        directory=ROOT/entry['path']
        datasets[entry['name']]=verify_dataset(directory,entry['sha256'])
        training.append(Corpus(directory,'train',config['context']))
        validation[entry['name']]=Corpus(directory,'validation',config['context']).evaluation(config['eval_windows'])
        weights.append(entry['weight'])
    expected_tokenizer=config['tokenizer_sha256']
    if sha(ROOT/config['tokenizer'])!=expected_tokenizer:
        raise ValueError('Frozen tokenizer changed')
    for name,manifest in datasets.items():
        actual=manifest.get('tokenizer_sha256',manifest['files'].get('tokenizer.json'))
        if actual!=expected_tokenizer:
            raise ValueError(f'Tokenizer mismatch for {name}')
    parent=None
    selected_best_path=None
    if config.get('initial_checkpoint'):
        parent_path=ROOT/config['initial_checkpoint']
        if sha(parent_path)!=config['initial_checkpoint_sha256']:
            raise ValueError('Initial checkpoint changed')
        parent=torch.load(parent_path,map_location=device,weights_only=False)
        if parent['manifest_sha256']!=config['initial_manifest_sha256']:
            raise ValueError('Initial checkpoint source identity mismatch')
    torch.manual_seed(config['seed'])
    if device.startswith('cuda'):
        torch.cuda.manual_seed_all(config['seed'])
    model=constructor().set_arm('one_pass').to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=0.)
    rng=random.Random(config['data_seed'])
    if parent is not None:
        restore(parent,model,optimizer,rng,restore_rng=parent.get('continuation_schema')==1)
    if parent is not None and parent.get('continuation_schema')==1:
        progress=parent['progress'].copy()
        for key in ('context','microbatch','accumulation','balance_weight','corpora','lr','lr_floor','warmup_steps','budget_seconds'):
            if parent['config'][key]!=config[key]:
                raise ValueError(f'Exact resume configuration changed: {key}')
        selection=parent.get('selection_best')
        if not selection or sha(selection['path'])!=selection['sha256']:
            raise ValueError('Resume requires the unchanged validation-best checkpoint accompanying last.pt')
        shutil.copyfile(selection['path'],output/'best.pt')
        selected_best_path=Path(selection['path'])
    else:
        progress=dict(step=0,additional_tokens=0,parent_tokens=parent['tokens'] if parent else 0,parent_step=parent['step'] if parent else 0,
            active_seconds=0.,best_validation=None,domain_tokens=[0]*len(training),
            route_counts=[0]*model.blocks,next_sample_seconds=config['sample_seconds'],next_milestone_seconds=3600.)
    del parent
    tokenizer=Tokenizer.from_file(str(ROOT/config['tokenizer']))
    # For byte-level BPE each vocabulary character encodes one source byte.
    # Boundary/special tokens contribute zero bytes, including literal occurrences
    # of reserved spellings. This accounting is recorded separately from token NLL.
    special={'[PAD]','[UNK]','[BOS]','[EOS]'}
    byte_lengths=torch.tensor([0 if tokenizer.id_to_token(i) in special else len(tokenizer.id_to_token(i))
                               for i in range(tokenizer.get_vocab_size())],dtype=torch.long)
    write(output/'block_addresses.json',dict(workspace_semantics='Latent; only lexical input addresses are explicit',
        blocks=[dict(block=i,token_ids=ids,tokens=[tokenizer.id_to_token(j) for j in ids],
            reads=model.read_addresses[i].tolist(),writes=model.write_addresses[i].tolist())
            for i,ids in enumerate(model.token_addresses.tolist())]))
    write(output/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,
        tokenizers=tokenizers.__version__,device=torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu',
        cuda=torch.version.cuda,precision='float32',deterministic_algorithms=True))
    write(output/'lineage.json',dict(parent_checkpoint=config.get('initial_checkpoint'),
        parent_checkpoint_sha256=config.get('initial_checkpoint_sha256'),parent_manifest_sha256=config.get('initial_manifest_sha256'),
        manifest_sha256=manifest_hash,optimizer_restored=bool(config.get('initial_checkpoint')),original_trajectory_resume=False if progress['step']==0 else True,
        frozen_model_source_sha256=config['model_source_sha256'],corpora=config['corpora']))
    if sha(ROOT/'src/persistent_symbolic/atomic_blocks.py')!=config['model_source_sha256']:
        raise ValueError('Model implementation differs from declared unchanged model')
    telemetry=Telemetry(output/'gpu_telemetry.jsonl',config['telemetry_seconds'],device.startswith('cuda'))
    keep_awake=False
    if os.name=='nt' and config.get('keep_awake',False):
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise OSError('Could not hold the system awake for the timed run')
        keep_awake=True
    telemetry.start()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    elapsed_before=progress['active_seconds']
    started=time.monotonic()
    last_log=last_save=last_eval=0.
    recent=[]
    status='complete'
    last_validation=None
    def elapsed():
        return elapsed_before+time.monotonic()-started
    def save(path='last.pt'):
        nonlocal selected_best_path
        progress['active_seconds']=elapsed()
        state=snapshot(model,optimizer,rng,progress,config,manifest_hash,last_validation)
        if selected_best_path is not None:
            state['selection_best']=dict(path=str(selected_best_path.resolve()),sha256=sha(selected_best_path))
        if path=='best.pt':
            # Immutable selection checkpoints keep older last.pt files resumable
            # even if a newer best is saved just before an interruption.
            selected_best_path=output/f'best_step_{progress["step"]:09d}.pt'
            atomic_save(state,selected_best_path)
            temporary=output/'best.pt.tmp'
            shutil.copyfile(selected_best_path,temporary)
            temporary.replace(output/'best.pt')
        else:
            atomic_save(state,output/path)
    def assess():
        metrics={name:score(rows) for name,rows in validation.items()}
        weighted=sum(e['weight']*metrics[e['name']]['nll'] for e in config['corpora'])/sum(weights)
        return dict(step=progress['step'],weighted_nll=weighted,domains=metrics)
    def score(rows):
        metrics=evaluate(model,rows,config['microbatch'],device)
        byte_count=int(byte_lengths[rows[:,1:]].sum())
        metrics['source_bytes_excluding_specials']=byte_count
        metrics['bits_per_byte']=metrics['nll']*metrics['tokens']/(math.log(2)*byte_count) if byte_count else None
        return metrics
    def log(row):
        with (output/'history.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row)+'\n')
        write(output/'status.json',row)
        print(json.dumps(row),flush=True)
    try:
        last_validation=assess()
        if progress['best_validation'] is None:
            progress['best_validation']=last_validation['weighted_nll']
            save('best.pt')
        save()
        log(dict(event='initial',step=progress['step'],active_seconds=elapsed(),validation=last_validation,
                 total_tokens=progress['parent_tokens']+progress['additional_tokens'],manifest_sha256=manifest_hash))
        while elapsed()<config['budget_seconds'] and progress['step']<config['max_steps']:
            lr=learning_rate(config,progress['step']+1,elapsed())
            row=train_update(model,optimizer,training,weights,rng,config,lr)
            progress['step']+=1
            progress['additional_tokens']+=sum(row['domain_tokens'])
            progress['domain_tokens']=[a+b for a,b in zip(progress['domain_tokens'],row['domain_tokens'])]
            progress['route_counts']=(torch.tensor(progress['route_counts'])+row.pop('route_counts')).tolist()
            recent.append(row)
            now=elapsed()
            if now-last_eval>=config['eval_seconds']:
                last_validation=assess(); last_eval=now
                if last_validation['weighted_nll']<progress['best_validation']:
                    progress['best_validation']=last_validation['weighted_nll']; save('best.pt')
            if now-last_log>=config['log_seconds']:
                record=dict(event='progress',step=progress['step'],additional_tokens=progress['additional_tokens'],
                    total_tokens=progress['parent_tokens']+progress['additional_tokens'],active_seconds=elapsed(),
                    training_nll=float(np.mean([r['train_nll'] for r in recent])),
                    balance=float(np.mean([r['balance'] for r in recent])),grad_norm=row['grad_norm'],lr=lr,
                    targets_per_second=progress['additional_tokens']/max(elapsed(),1e-9),validation=last_validation,
                    best_validation_nll=progress['best_validation'],domain_tokens=progress['domain_tokens'],
                    peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None,
                    manifest_sha256=manifest_hash)
                log(record); recent.clear(); last_log=now
            if now-last_save>=config['checkpoint_seconds']:
                save(); last_save=now
            if now>=progress['next_sample_seconds']:
                generated=samples(model,tokenizer,device)
                write(output/f'samples_step_{progress["step"]:09d}.json',dict(step=progress['step'],
                    total_tokens=progress['parent_tokens']+progress['additional_tokens'],samples=generated))
                progress['next_sample_seconds']+=config['sample_seconds']
            if now>=progress['next_milestone_seconds']:
                hour=int(progress['next_milestone_seconds']//3600)
                save(f'milestone_{hour:02d}h.pt'); progress['next_milestone_seconds']+=3600
            if progress['step']%100==0 and (output/'control.json').exists():
                if json.loads((output/'control.json').read_text()).get('stop'):
                    status='paused'; break
        last_validation=assess()
        if last_validation['weighted_nll']<progress['best_validation']:
            progress['best_validation']=last_validation['weighted_nll']; save('best.pt')
        save()
        result=dict(status=status,progress=progress,validation=last_validation,manifest_sha256=manifest_hash)
        if status=='complete':
            selected=torch.load(output/'best.pt',map_location=device,weights_only=False)
            model.load_state_dict(selected['model'])
            result['selected_checkpoint_step']=selected['progress']['step']
            result['test']={}
            for e in config['corpora']:
                corpus=Corpus(ROOT/e['path'],'test',config['context'])
                try:
                    result['test'][e['name']]=score(corpus.evaluation(config['test_windows']))
                finally:
                    corpus.close()
            result['samples']=samples(model,tokenizer,device)
        write(output/'results.json',result)
        log(dict(event=status,step=progress['step'],additional_tokens=progress['additional_tokens'],
            total_tokens=progress['parent_tokens']+progress['additional_tokens'],active_seconds=progress['active_seconds'],
            validation=last_validation,manifest_sha256=manifest_hash))
    except KeyboardInterrupt:
        save(); write(output/'interrupted.json',dict(status='paused',progress=progress))
        raise
    except BaseException as error:
        write(output/'failure.json',dict(error=f'{type(error).__name__}: {error}',step=progress['step'],
            active_seconds=elapsed(),last_checkpoint=str(output/'last.pt')))
        raise
    finally:
        telemetry.close()
        if keep_awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        telemetry_path=output/'gpu_telemetry.jsonl'
        if telemetry_path.exists():
            readings=[r for r in (json.loads(line) for line in telemetry_path.read_text().splitlines()) if 'power_watts' in r]
            if readings:
                seconds=readings[-1]['unix_seconds']-readings[0]['unix_seconds']
                joules=sum((b['unix_seconds']-a['unix_seconds'])*(a['power_watts']+b['power_watts'])/2
                           for a,b in zip(readings[:-1],readings[1:]))
                write(output/'gpu_telemetry_summary.json',dict(samples=len(readings),covered_seconds=seconds,
                    sampled_board_energy_wh=joules/3600,peak_sampled_memory_mib=max(r['memory_used_mib'] for r in readings),
                    mean_sampled_utilization_percent=float(np.mean([r['utilization_percent'] for r in readings])),
                    scope='Trapezoidal integration of sampled whole-GPU power; includes other GPU activity; not process-isolated energy'))
        for corpus in training:
            corpus.close()
