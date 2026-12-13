"""Isolated BGE-M3 inference. Do not load two ORT distributions in the GUI."""
import ctypes
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import weakref
import zipfile

from .runtime_layout import runtime_component_live_roots
from .runtime_support import bundled_python_executable

WHEEL = 'https://files.pythonhosted.org/packages/60/53/2bd2696fac19cf8ca55496a0bcfe431f3aff9579eabbb0e231dc238acf6f/onnxruntime_directml-1.24.4-cp313-cp313-win_amd64.whl'
SHA256 = '2f1031cb2281e5b27cca9efe0b9399317c7286e4d226f7a79d4ab79bbd94d19e'


def display_adapters():
    if sys.platform != 'win32':
        return ()
    class Display(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('name', ctypes.c_wchar * 32),
                    ('description', ctypes.c_wchar * 128), ('flags', ctypes.c_uint32),
                    ('device_id', ctypes.c_wchar * 128), ('key', ctypes.c_wchar * 128)]

    adapters = []
    for index in range(64):
        item = Display()
        item.size = ctypes.sizeof(item)
        if not ctypes.windll.user32.EnumDisplayDevicesW(None, index, ctypes.byref(item), 0):
            break
        if (item.flags & 1 or item.device_id.upper().startswith("PCI")) and not item.flags & 8 and item.description not in adapters:
            adapters.append(item.description)
    return tuple(adapters)


def supported(config):
    return config.vector_runtime == 'onnx' and config.vector_model.lower() == 'baai/bge-m3'


def complete(model):
    files = ('model.onnx', 'model.onnx_data', 'Constant_7_attr__value', 'tokenizer.json')
    return all(p.is_file() and p.stat().st_size for p in (model / 'onnx' / name for name in files))


def package(paths):
    return paths.shared_root / 'onnx-directml' / SHA256


def signature(model):
    return str([(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted((model / 'onnx').iterdir()) if p.is_file()])


def verified_adapter(shared_root):
    try:
        base = shared_root / 'onnx-directml' / SHA256
        if (base / 'verified').is_file():
            _, name, size = json.loads((base / 'adapter.json').read_text(encoding='utf8'))
            return str(name), int(size)
    except (OSError, TypeError, ValueError):
        pass
    return '', 0


def verified(paths, model):
    try:
        return (package(paths) / 'verified').read_text() == signature(model)
    except OSError:
        return False


def device_for(config, paths, model):
    if config.vector_device == 'directml':
        if not verified(paths, model):
            raise RuntimeError('DirectML verification required. 配置 → 索引与性能 → 安装 / 验证显卡加速，或选择 Auto。')
        return 'directml'
    if config.vector_device == 'cuda':
        raise ValueError('ONNX requires Auto or CPU. Use torch for CUDA.')
    return 'directml' if config.vector_device == 'auto' and verified(paths, model) else 'cpu'


TOKEN_URL = 'https://files.pythonhosted.org/packages/65/71/0670843133a43d43070abeb1949abfdef12a86d490bea9cd9e18e37c5ff7/tokenizers-0.22.2-cp39-abi3-win_amd64.whl'
TOKEN_SHA = 'c9ea31edff2968b44a88f97d784c2f16dc0729b8b143ed004699ebca91f05c48'


def tokenizer_root(runtime):
    for root in (*runtime_component_live_roots(runtime, 'semantic-core'), runtime.parent / 'onnx-tools' / TOKEN_SHA):
        if (root / 'tokenizers' / '__init__.py').is_file():
            return root
    return None


def prepare_tokenizer(runtime, source):
    if tokenizer_root(runtime) is None:
        _wheel(runtime.parent / 'onnx-tools' / TOKEN_SHA, TOKEN_URL, 2747786, TOKEN_SHA, source)


def install(paths, source='official'):
    _wheel(package(paths), WHEEL, 25112253, SHA256, source)


def _wheel(target, url, size, digest, source):
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        archive = Path(tmp) / 'provider.whl'
        from .downloads import fetch_verified
        from urllib.parse import urlsplit
        path = urlsplit(url).path
        mirrors = ['https://mirrors.cloud.tencent.com/pypi', 'https://mirrors.aliyun.com/pypi',
                   'https://mirrors.ustc.edu.cn/pypi']
        urls = [root + path for root in mirrors] if source == 'mirror' else []
        fetch_verified(urls + [url, url.replace("files.pythonhosted.org", "pypi.org")], archive, size, digest)
        payload = Path(tmp) / 'provider'
        with zipfile.ZipFile(archive) as z:
            z.extractall(payload)
        try:
            payload.rename(target)
        except FileExistsError:
            if not target.is_dir():
                raise


# Bundled Python receives only component paths, never model code.
_WORKER = r"""
import sys, json, os
def hardware(budget_index=None):
    # DXGI adapter order matches DirectML device_id. Run in isolated worker.
    import ctypes as c
    from uuid import UUID
    ptr = c.c_void_p
    class Desc(c.Structure):
        _fields_ = [('name', c.c_wchar*128), ('vendor', c.c_uint), ('device', c.c_uint),
                    ('subsystem', c.c_uint), ('revision', c.c_uint), ('dedicated', c.c_size_t),
                    ('system', c.c_size_t), ('shared', c.c_size_t), ('luid', c.c_uint64)]

    def method(obj, index, *args):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        return c.WINFUNCTYPE(c.c_long, ptr, *args)(table[index])

    factory = ptr()
    guid = c.create_string_buffer(UUID('7b7166ec-21c7-44ae-b21a-c9ae321ae369').bytes_le)
    if c.WinDLL('dxgi.dll').CreateDXGIFactory(guid, c.byref(factory)):
        return []
    result = []
    try:
        for index in range(32):
            adapter = ptr()
            if method(factory, 7, c.c_uint, c.POINTER(ptr))(factory, index, c.byref(adapter)):
                break
            try:
                desc = Desc()
                if not method(adapter, 8, c.POINTER(Desc))(adapter, c.byref(desc)) and desc.vendor != 0x1414:
                    if index == budget_index:
                        # IDXGIAdapter3::QueryVideoMemoryInfo reports this worker's
                        # budget, not OS-wide free VRAM. UMA has no non-local pool.
                        guid3 = c.create_string_buffer(UUID('645967a4-1392-4310-a798-8053ce3e93fd').bytes_le)
                        obj = ptr()
                        if method(adapter, 0, ptr, c.POINTER(ptr))(adapter, guid3, c.byref(obj)):
                            return None
                        try:
                            query = method(obj, 14, c.c_uint, c.c_uint, ptr)
                            info = (c.c_uint64 * 4)()
                            if query(obj, 0, 1, info) or not info[0]:
                                return None
                            if not query(obj, 0, 0, info) and info[0]:
                                return max(0, info[0] - info[1])
                            return None
                        finally:
                            method(obj, 2)(obj)
                    result.append((index, desc.name, desc.dedicated))
            finally:
                method(adapter, 2)(adapter)
    finally:
        method(factory, 2)(factory)
    return result if budget_index is None else None

def reply(data):
    print(json.dumps(data, allow_nan=False), flush=True)

def main():
    roots, folder, dml, profile, rank, fp32 = json.loads(sys.stdin.buffer.readline())
    sys.path[:0] = roots
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    opt = ort.SessionOptions()
    if rank and dml:
        import tempfile
        trace = tempfile.TemporaryDirectory()
        profile = trace.name
    if rank and not fp32 and not dml:
        # ORT inserts conflicting Cast nodes for this FP16 graph on CPU.
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opt.log_severity_level = 3
    opt.intra_op_num_threads = min(4, os.cpu_count() or 1)
    providers = ['CPUExecutionProvider']
    if dml:
        try:
            adapters = hardware()
        except (OSError, ValueError, AttributeError):
            adapters = []
        index, name, dedicated = max(adapters, key=lambda a:a[2], default=(0, 'DXGI 0', 0))
        if profile and not rank:
            with open(os.path.join(profile, 'adapter.json'), 'w', encoding='utf8') as f:
                json.dump([index, name, dedicated], f)
        providers.insert(0, ('DmlExecutionProvider', {'device_id': str(index)}))
        opt.enable_mem_pattern = False
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.enable_profiling = bool(profile)
        if profile:
            opt.profile_file_prefix = os.path.join(profile, 'verify')
    session = ort.InferenceSession(os.path.join(folder, 'model_fp16.onnx' if rank and not fp32 else 'model.onnx'), sess_options=opt, providers=providers)
    session.disable_fallback()  # Recovery belongs to Auto, never to a fixed GPU session.
    if session.get_providers()[0] != ('DmlExecutionProvider' if dml else 'CPUExecutionProvider'):
        raise RuntimeError('DirectML provider unavailable')
    session.disable_fallback()
    tokenizer = Tokenizer.from_file(os.path.join(folder, '../tokenizer.json' if rank else 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=8192)
    tokenizer.enable_padding(pad_id=1, pad_token='<pad>')
    import time
    next_sample = 0
    headroom = None
    for line in sys.stdin.buffer:
        items = json.loads(line)
        tokens = tokenizer.encode_batch(list(map(tuple, items)) if rank else items)
        feed = {key:np.asarray([getattr(t, attr) for t in tokens],dtype=np.int64)
                for key,attr in [('input_ids','ids'),('attention_mask','attention_mask')]}
        y = session.run(None if rank else ['sentence_embedding'], feed)[0]
        if rank:
            y = y.reshape(-1)
            if len(y) != len(tokens) or not np.isfinite(y).all():
                raise ValueError('Invalid reranker logits')
        else:
            if y.shape != (len(tokens),1024) or not np.isfinite(y).all():
                raise ValueError('Invalid BGE-M3 output')
            norms = np.linalg.norm(y,axis=1,keepdims=True)
            if (norms < 1e-8).any():
                raise ValueError('Empty embedding')
            y = y/norms
        if dml and profile:
            with open(session.end_profiling(),encoding='utf8') as f:
                if not any(e.get('args',{}).get('provider')=='DmlExecutionProvider' for e in json.load(f)):
                    raise RuntimeError('No DirectML kernels detected')
            profile = False
            if rank:
                trace.cleanup()
        if dml and time.monotonic() >= next_sample:
            try:
                headroom = hardware(index)
            except (OSError, ValueError, AttributeError):
                headroom = None
            next_sample = time.monotonic() + 1
        reply({'values': y.tolist(), 'headroom': headroom})
try:
    main()
except Exception as exc:
    reply({'error':str(exc)[:600]})
"""


def stop(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    proc.stdin.close()
    proc.stdout.close()


class OnnxEncoder:
    max_seq_length = 8192

    def __init__(self, paths, model, device, *, probe_dir=None, rank=False, fp32=False):
        self.fp32 = fp32
        self.rank = rank
        self.paths, self.model, self.device = paths, model, device
        self.probe_dir = probe_dir
        self.fixed_gpu = False
        self.lock = threading.Lock()
        self.proc = None
        self.fallback = False
        self.gpu_headroom = None

    def close(self):
        if self.proc is not None:
            self.cleanup()
            self.proc = None

    def _start(self):
        if not self.rank and not complete(self.model):
            raise RuntimeError('Incomplete BAAI/bge-m3 ONNX model')
        dml = self.device == 'directml'
        roots = [package(self.paths)] if dml else []
        runtime = Path(os.getenv('CAELUNE_RUNTIME_ROOT') or os.getenv('OMNICLIP_RUNTIME_ROOT')
                       or self.paths.shared_root / 'runtime')
        tokenizer = tokenizer_root(runtime)
        if tokenizer is None:
            raise RuntimeError('Install ONNX tokenizers first')
        roots.extend(runtime_component_live_roots(runtime, 'vector-store'))
        roots.append(tokenizer)
        python = bundled_python_executable() if getattr(sys, 'frozen', False) else sys.executable
        self.proc = subprocess.Popen(
            [str(python), '-I', '-S', '-u', '-c', _WORKER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.cleanup = weakref.finalize(self, stop, self.proc)
        self._send([list(map(str, dict.fromkeys(roots))), str(self.model / 'onnx'), dml, self.probe_dir, self.rank, self.fp32])

    def _send(self, value):
        self.proc.stdin.write(json.dumps(value).encode() + b'\n')
        self.proc.stdin.flush()

    def _batch(self, texts):
        if self.proc is None:
            self._start()
        timer = threading.Timer(180, self.proc.kill)
        timer.daemon = True
        timer.start()
        try:
            self._send(texts)
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError('ONNX worker stopped or timed out')
            result = json.loads(line)
            if 'error' in result:
                raise RuntimeError(result['error'])
            self.gpu_headroom = result['headroom']
            return result['values']
        finally:
            timer.cancel()

    score_space = "logit"

    def predict(self, pairs, **kwargs):
        return self.encode(pairs, **kwargs)

    def encode(self, texts, *, batch_size=16, **kwargs):
        with self.lock:
            output = []
            # Limit padding and quadratic attention memory for long passages.
            longest = max((sum(map(len, item)) if self.rank else len(item) for item in texts), default=0)
            mixed = longest > 512 and not self.rank and not self.probe_dir
            limit = 4
            if longest > 512:
                # Pair short neighbours conservatively on DirectML. Never batch long passages.
                limit = {'cpu': 4, 'directml': 2}.get(self.device, 1) if mixed else 1
            size = min(limit, max(1, batch_size))
            from .resource_pacing import MemoryPacer
            pacer = MemoryPacer()
            while len(output) < len(texts):
                count = size if self.probe_dir else pacer.check(size, self.gpu_headroom)
                if mixed and count > 1:
                    # Keep input order and isolate long passages. Limit padding among short neighbours.
                    first = len(texts[len(output)])
                    stop = len(output) + count
                    count = 1
                    if first <= 128:
                        for item in texts[len(output)+1:stop]:
                            if len(item) > 128 or abs(len(item) - first) > 32:
                                break
                            count += 1
                batch = texts[len(output):len(output)+count]
                try:
                    values = self._batch(batch)
                    if len(values) != len(batch):
                        raise ValueError('Incomplete ONNX batch')
                    output.extend(values)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.close()
                    if not self.probe_dir and len(batch) > 1 and any(
                            text in str(exc).lower() for text in ('out of memory', 'failed to allocate', '0x8007000e')):
                        size = max(1, len(batch) // 2)
                        continue
                    if self.device != 'directml' or self.probe_dir or self.fixed_gpu:
                        raise
                    logging.getLogger(__name__).warning('DirectML failed, retrying on CPU', exc_info=True)
                    self.device = 'cpu'
                    self.fallback = True
                    self.gpu_headroom = None
                    size = 1
            if self.probe_dir or self.rank:
                return output
            from .vector_index import _runtime_import_environment
            with _runtime_import_environment(component_id='vector-store'):
                import numpy as np
                return np.asarray(output, dtype=np.float32)


def verify(paths, model, source='official'):
    if not complete(model):
        raise ValueError('Download the complete BAAI/bge-m3 model first')
    install(paths, source)
    marker = package(paths) / 'verified'
    marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        outputs = []
        for device in ('cpu', 'directml'):
            encoder = OnnxEncoder(paths, model, device, probe_dir=folder)
            try:
                outputs.append(encoder.encode(['城市树木', 'How do trees cool the air?']))
            finally:
                encoder.close()
        if not all(sum(x*y for x,y in zip(a,b)) > 0.999 for a,b in zip(*outputs)):
            raise RuntimeError('DirectML output differs from ONNX CPU')
        adapter = Path(folder) / 'adapter.json'
        marker.with_name('adapter.json').write_bytes(adapter.read_bytes())
    marker.write_text(signature(model))
