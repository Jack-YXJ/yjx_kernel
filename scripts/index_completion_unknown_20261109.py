"""Retain request fingerprints for the interrupted completion attempts."""
import json
from pathlib import Path

ROOT = Path('/data/weiruiyang2024/yjx_kernel')
OUT = ROOT / 'results/completion_20261109'


def main():
    setup = json.loads((OUT / 'retries/setup.json').read_text(encoding='utf-8'))
    rows = []
    for item in setup['preserved_interrupted_attempts']:
        ledger = json.loads(Path(item['budget']).read_text(encoding='utf-8'))
        for receipt in ledger['receipts']:
            if receipt.get('usage') is None:
                rows.append({'run_id': item['run_id'], **{key: receipt.get(key) for key in
                             ('id', 'request_sha256', 'started_at', 'finished_at', 'failure')}})
    payload = {'scope': 'Unknown remote receipts retained unchanged; hashes permit local evidence matching.',
               'unknown_requests': rows}
    target = OUT / 'unknown-request-index.json'
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'unknown_requests': len(rows)}))


if __name__ == '__main__':
    main()
