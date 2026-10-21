"""Read the registered run without importing code from the legacy repository."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from gravemind.artifacts import resolve_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run')
    args = parser.parse_args()
    directory = resolve_run(args.run)
    record = dict(directory=str(directory), status=json.loads((directory/'status.json').read_text(encoding='utf-8')))
    receipt = directory/'source_receipt.json'
    if receipt.exists():
        source = json.loads(receipt.read_text(encoding='utf-8'))
        record['source_receipt_status'] = source['status']
        record['manifest_sha256'] = source['manifest_sha256']
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
