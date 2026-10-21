"""Train-only 50k BPE and lossless re-encoding of the frozen expanded corpus.

Preparation only: never instantiate/train a neural model. Original datasets and
split assignments remain immutable. All source documents are decoded with their
old tokenizer and checked by recorded source hash where available.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('RAYON_NUM_THREADS', '4')
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteDecoder
from tokenizers.trainers import BpeTrainer
from gravemind.artifacts import resolve_artifact

ROOT = Path(__file__).resolve().parents[1]
BASE = resolve_artifact('data/atomic_expanded_5k_v1')
OUT = ROOT/'data/atomic_broad_50k_v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def texts(directory, split, tokenizer, selected=None, batch_size=64):
    directory = Path(directory)
    flat = np.memmap(directory/(split+'.bin'), dtype=np.uint16, mode='r')
    indices = np.load(directory/(split+'_index.npy'))
    record_file = directory/(split+'_documents.jsonl')
    records = record_file.open(encoding='utf-8') if record_file.exists() else None
    chosen = set(map(int, selected)) if selected is not None else None
    pending = []
    try:
        for i, (offset, count) in enumerate(indices):
            record = json.loads(next(records)) if records else None
            if chosen is not None and i not in chosen:
                continue
            offset, count = int(offset), int(count)
            assert int(flat[offset]) == 2 and int(flat[offset+count-1]) == 3
            pending.append((i, offset, count, record))
            if len(pending) == batch_size:
                decoded = tokenizer.decode_batch([flat[a+1:a+n-1].tolist() for _,a,n,_ in pending], skip_special_tokens=False)
                for (i, a, n, record), text in zip(pending, decoded):
                    digest = hashlib.sha256(text.encode()).hexdigest()
                    if record:
                        assert record['offset'] == a and record['tokens'] == n
                        assert digest == record.get('source_sha256', record.get('sha256'))
                    yield i, text, digest
                pending = []
        if pending:
            decoded = tokenizer.decode_batch([flat[a+1:a+n-1].tolist() for _,a,n,_ in pending], skip_special_tokens=False)
            for (i,a,n,record), text in zip(pending, decoded):
                digest = hashlib.sha256(text.encode()).hexdigest()
                if record:
                    assert record['offset'] == a and record['tokens'] == n
                    assert digest == record.get('source_sha256', record.get('sha256'))
                yield i, text, digest
    finally:
        flat._mmap.close()
        if records:
            records.close()


def fit(base, out, vocabulary=50000, budgets=None):
    budgets = budgets or dict(edu=120_000_000, web=60_000_000, books=20_000_000)
    old = Tokenizer.from_file(str(base/'tokenizer.json'))
    fit_records = []
    def iterator():
        for domain, budget in budgets.items():
            indices = np.load(base/domain/'train_index.npy')
            selected = np.linspace(0, len(indices)-1, min(30000, len(indices)), dtype=int)
            count = docs = 0
            for _, text, digest in texts(base/domain, 'train', old, selected):
                if count >= budget:
                    break
                sample = text[:min(30000, budget-count)]
                count += len(sample)
                docs += 1
                yield sample
            fit_records.append(dict(domain=domain, characters=count, documents=docs, split='train'))
    tokenizer = Tokenizer(BPE(unk_token='[UNK]'))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteDecoder()
    tokenizer.train_from_iterator(iterator(), BpeTrainer(vocab_size=vocabulary, min_frequency=2,
        initial_alphabet=ByteLevel.alphabet(), special_tokens=['[PAD]', '[UNK]', '[BOS]', '[EOS]'], show_progress=False))
    assert tokenizer.get_vocab_size() == vocabulary
    assert vocabulary <= 65536
    tokenizer.save(str(out/'tokenizer.json'))
    write(out/'tokenizer_fit.json', dict(train_only=True, vocabulary=vocabulary, sources=fit_records,
        tokenizer_sha256=sha(out/'tokenizer.json'), parent_tokenizer_sha256=sha(base/'tokenizer.json')))
    return tokenizer


def reencode(source, destination, old, tokenizer, tokenizer_sha, progress=lambda **x:None):
    destination.mkdir()
    parent = json.loads((source/'dataset.json').read_text(encoding='utf-8'))
    splits = {}
    for split in ('train', 'validation', 'test'):
        indices = []
        offset = byte_count = 0
        pending = []
        with (destination/(split+'.bin')).open('xb') as binary, (destination/(split+'_documents.jsonl')).open('x', encoding='utf-8') as records:
            def flush():
                nonlocal offset, byte_count
                encodings = tokenizer.encode_batch([v[1] for v in pending], add_special_tokens=False)
                decoded = tokenizer.decode_batch([e.ids for e in encodings], skip_special_tokens=False)
                for (i,text,digest), encoding, roundtrip in zip(pending, encodings, decoded):
                    assert roundtrip == text, 'New tokenizer does not preserve source text'
                    ids = [2]+encoding.ids+[3]
                    assert max(ids) < 65536
                    np.asarray(ids, dtype=np.uint16).tofile(binary)
                    indices.append((offset, len(ids)))
                    records.write(json.dumps(dict(source_sha256=digest, source_document_index=i,
                        offset=offset, tokens=len(ids), source_bytes=len(text.encode())))+'\n')
                    offset += len(ids)
                    byte_count += len(text.encode())
            for row in texts(source, split, old):
                pending.append(row)
                if len(pending) == 64:
                    flush()
                    pending = []
                    if len(indices) % 8192 == 0:
                        progress(split=split, documents=len(indices), tokens=offset)
            if pending:
                flush()
        np.save(destination/(split+'_index.npy'), np.asarray(indices, dtype=np.int64))
        assert len(indices) == parent['splits'][split]['documents']
        splits[split] = dict(documents=len(indices), tokens=offset, source_bytes=byte_count)
        progress(split=split, documents=len(indices), tokens=offset, complete=True)
    manifest = dict(schema=1, format='uint16_flat_index', vocabulary=tokenizer.get_vocab_size(),
        tokenizer_sha256=tokenizer_sha, parent_dataset_sha256=sha(source/'dataset.json'),
        dataset=parent['dataset'], splits=splits,
        files={p.name:sha(p) for p in destination.iterdir() if p.is_file()},
        protocol='Original document order and train/validation/test split preserved; lossless re-encoding; no new text.')
    write(destination/'dataset.json', manifest)
    return manifest


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    def progress(**values):
        record = dict(seconds=time.monotonic()-started, **values)
        write(OUT/'status.json', record)
        print(json.dumps(record), flush=True)
    try:
        for domain in ('edu', 'web', 'books'):
            manifest = json.loads((BASE/domain/'dataset.json').read_text(encoding='utf-8'))
            for name, digest in manifest['files'].items():
                assert sha(BASE/domain/name) == digest
        progress(phase='fitting_tokenizer')
        tokenizer = fit(BASE, OUT)
        tokenizer_sha = sha(OUT/'tokenizer.json')
        progress(phase='tokenizer_ready', tokenizer_sha256=tokenizer_sha)
        old = Tokenizer.from_file(str(BASE/'tokenizer.json'))
        components = {}
        for domain in ('books', 'edu', 'web'):
            reencode(BASE/domain, OUT/domain, old, tokenizer, tokenizer_sha,
                     progress=lambda domain=domain, **v:progress(phase='reencoding', domain=domain, **v))
            components[domain] = sha(OUT/domain/'dataset.json')
        write(OUT/'manifest.json', dict(vocabulary=50000, tokenizer_sha256=tokenizer_sha,
            components=components, preparer_sha256=sha(__file__), seconds=time.monotonic()-started))
        progress(phase='complete', components=components)
    except BaseException as error:
        progress(phase='failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
