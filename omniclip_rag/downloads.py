"""Downloads of pinned, public assets only. No user tokens go to mirrors."""
import json
import hashlib
import http.client
import os
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

from .model_files import REPOS

EMBED = 'BAAI/bge-m3'
RANK = 'BAAI/bge-reranker-v2-m3'
ORT_RANK = 'onnx-community/bge-reranker-v2-m3-ONNX'


def selected_files(repo, runtime):
    files = REPOS[repo][1]
    if repo == ORT_RANK:
        names = ('onnx/model.onnx', 'onnx/model.onnx_data') if runtime == 'onnx-fp32' else ('onnx/model_fp16.onnx',)
        return {name: files[name] for name in (*names, 'tokenizer.json')}
    if repo != EMBED:
        return files
    if runtime == 'onnx':
        return {k: v for k, v in files.items() if k in ('config.json', 'modules.json', 'onnx/model.onnx', 'onnx/model.onnx_data',
                                                               'onnx/tokenizer.json', 'onnx/Constant_7_attr__value')}
    return {k: v for k, v in files.items() if not k.startswith('onnx/')}


def model_urls(repo, name, source):
    rev = REPOS[repo][0]
    primary = f'https://huggingface.co/{repo}/resolve/{rev}/{name}'
    # Same publisher, alternative revision URL. The pinned hash still applies.
    official = [primary, f'https://huggingface.co/{repo}/resolve/main/{name}']
    if source != 'mirror':
        return official
    return [
        f'https://modelscope.cn/models/{repo}/resolve/master/{name}',
        f'https://hf-mirror.com/{repo}/resolve/main/{name}',
        f'https://hf-mirror.net/{repo}/resolve/main/{name}',
        *official,
    ]


def missing(repo, runtime, folder):
    for name, (size, digest) in selected_files(repo, runtime).items():
        dest = folder / name
        # Preserve existing snapshots, including locally sanitized JSON.
        if dest.is_file():
            if name.endswith('.json') and not name.endswith('tokenizer.json'):
                try:
                    if isinstance(json.loads(dest.read_text(encoding='utf-8')), (list, dict)):
                        continue
                except (ValueError, UnicodeError):
                    pass
            elif dest.stat().st_size == size:
                continue
        if name == 'pytorch_model.bin' and (folder / 'model.safetensors').is_file():
            continue
        yield name, size, digest


def fetch_verified(urls, destination, size, digest, log=None):
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    git = digest.startswith('git:')
    errors = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        part = Path(staging) / 'download'
        for url in urls:
            host = url.split('/')[2]
            if log:
                log(f'{dest.name} · {host}')
            try:
                h = hashlib.sha1(f'blob {size}\0'.encode()) if git else hashlib.sha256()
                total = 0
                last = time.monotonic()
                with urlopen(url, timeout=30) as response, part.open('wb') as stream:
                    if not response.geturl().startswith('https://'):
                        raise ValueError('HTTPS required')
                    length = response.headers.get('Content-Length')
                    if length and int(length) != size:
                        raise ValueError('Wrong content length')
                    while block := response.read(1024 * 1024):
                        total += len(block)
                        if total > size:
                            raise ValueError('Oversized response')
                        stream.write(block)
                        h.update(block)
                        if log and time.monotonic() - last > 3:
                            log(f'{dest.name} · {total * 100 // size}%')
                            last = time.monotonic()
                if total != size or h.hexdigest() != digest.removeprefix('git:'):
                    raise ValueError('Size or checksum mismatch')
            except (ValueError, OSError, http.client.HTTPException) as exc:
                if isinstance(exc, (PermissionError, FileNotFoundError)) or getattr(exc, 'errno', None) == 28:
                    raise
                errors.append(f'{host}: {exc}')
                if log:
                    log(errors[-1])
                continue
            os.replace(part, dest)
            return
    raise RuntimeError(f'{dest.name}: ' + ' / '.join(errors))


def download_model(repo, runtime, folder, source, log=None):
    # Publish the largest weight last so interrupted fresh installs stay incomplete.
    for name, size, digest in sorted(missing(repo, runtime, folder), key=lambda item: item[1]):
        fetch_verified(model_urls(repo, name, source), folder / name, size, digest, log)
    return str(folder)
