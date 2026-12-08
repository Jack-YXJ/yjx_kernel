"""Write a checksum manifest for the isolated completion bundle."""
import hashlib
from pathlib import Path

ROOT = Path('/data/weiruiyang2024/yjx_kernel/results/completion_20261109').resolve()


def main():
    rows = []
    for path in sorted(ROOT.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink in completion bundle: ' + str(path))
        if not path.is_file() or path == ROOT / 'SHA256SUMS' or path.name.endswith('.tmp'):
            continue
        with path.open('rb') as stream:
            value = hashlib.file_digest(stream, 'sha256').hexdigest()
        relative = path.relative_to(ROOT).as_posix()
        if '\n' in relative or '\r' in relative:
            raise ValueError('Unsupported filename')
        rows.append(value + '  ' + relative)
    temporary = ROOT / 'SHA256SUMS.tmp'
    temporary.write_text('\n'.join(rows) + '\n', encoding='utf-8', newline='\n')
    temporary.replace(ROOT / 'SHA256SUMS')
    print('Checksummed files:', len(rows))


if __name__ == '__main__':
    main()
