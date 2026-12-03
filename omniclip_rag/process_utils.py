from __future__ import annotations

from contextlib import ExitStack
import os
import subprocess
import tempfile
from typing import Any


def hidden_subprocess_kwargs() -> dict[str, Any]:
    if os.name != 'nt':
        return {}
    return {
        'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000),
    }


def _decode_stream(data: bytes, *, text_mode: bool) -> bytes | str:
    if not text_mode:
        return data
    return data.decode('utf-8', errors='replace')


def run_hidden(*popenargs: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    options = hidden_subprocess_kwargs()
    options.update(kwargs)

    input_data = options.pop('input', None)
    capture_output = options.pop('capture_output', False)
    text_mode = bool(options.pop('text', False))
    timeout = options.pop('timeout', None)
    check = bool(options.pop('check', False))

    with ExitStack() as stack:
        stdin_file = None
        if input_data is not None and 'stdin' not in options:
            stdin_file = stack.enter_context(tempfile.TemporaryFile(mode='w+b'))
            payload = input_data.encode('utf-8') if isinstance(input_data, str) else bytes(input_data)
            stdin_file.write(payload)
            stdin_file.flush()
            stdin_file.seek(0)
            options['stdin'] = stdin_file

        stdout_file = None
        stderr_file = None
        if capture_output:
            # Why: avoid process.communicate() on Windows + Python 3.13 + PySide6
            # daemon threads (which can trigger COM RPC_E_WRONG_THREAD crashes),
            # while temporary files avoid pipe-buffer deadlocks and keep timeout
            # enforcement reliable even if a child hangs without closing stdio.
            if 'stdout' not in options:
                stdout_file = stack.enter_context(tempfile.TemporaryFile(mode='w+b'))
                options['stdout'] = stdout_file
            if 'stderr' not in options:
                stderr_file = stack.enter_context(tempfile.TemporaryFile(mode='w+b'))
                options['stderr'] = stderr_file

        with subprocess.Popen(*popenargs, **options) as process:
            try:
                retcode = process.wait(timeout)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                if stdout_file is not None:
                    stdout_file.flush()
                    stdout_file.seek(0)
                    exc.stdout = _decode_stream(stdout_file.read(), text_mode=text_mode)
                if stderr_file is not None:
                    stderr_file.flush()
                    stderr_file.seek(0)
                    exc.stderr = _decode_stream(stderr_file.read(), text_mode=text_mode)
                raise
            except Exception:
                process.kill()
                process.wait()
                raise

        stdout_data: bytes | str | None = None
        stderr_data: bytes | str | None = None
        if stdout_file is not None:
            stdout_file.flush()
            stdout_file.seek(0)
            stdout_data = _decode_stream(stdout_file.read(), text_mode=text_mode)
        if stderr_file is not None:
            stderr_file.flush()
            stderr_file.seek(0)
            stderr_data = _decode_stream(stderr_file.read(), text_mode=text_mode)

    if check and retcode:
        raise subprocess.CalledProcessError(
            retcode, process.args, output=stdout_data, stderr=stderr_data
        )

    return subprocess.CompletedProcess(
        process.args, retcode, stdout_data, stderr_data
    )
