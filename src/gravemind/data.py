"""Within-document corpus sampling and dataset identity verification."""
import json
from pathlib import Path
import numpy as np
import torch
from .io import sha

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
