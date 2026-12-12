"""Transient memory limits. Never persist a reduced batch size in preferences."""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
import time

from .startup_prewarm import read_memory_status

GIB = 1024**3
_PROGRESS = ContextVar("resource_progress", default=None)


@contextmanager
def progress_scope(callback):
    token = _PROGRESS.set(callback)
    try:
        yield
    finally:
        _PROGRESS.reset(token)


def notice_text(data, english):
    if data.get("resource_state") == "recovered":
        return "Resources recovered. Resuming gradually." if english else "资源已恢复，正在逐步提速。"
    parts = []
    for key, cn, en in (("ram", "可用内存", "RAM"), ("gpu", "显存余量", "GPU headroom"),
                        ("commit", "系统提交余量", "Commit headroom")):
        value = data.get(key)
        if value is not None and value < GIB:
            parts.append(f"{en if english else cn} {value/GIB:.2f} GiB")
    waiting = data.get("resource_state") == "waiting"
    if waiting:
        seconds = data.get("wait_seconds", 0)
        msg = (f"Waiting for memory ({seconds}s). Rechecking automatically." if english else
               f"资源不足，已等待 {seconds} 秒。正在自动复查，可关闭其他程序释放内存。")
    else:
        msg = ("Low resources. Processing smaller batches may take longer." if english else
               "资源较少，已限制计算批次，处理可能需要更长时间。")
    return " · ".join([*parts, msg])


class MemoryPacer:
    def __init__(self, notify=None):
        self.notify = notify or _PROGRESS.get()
        self.state = ""
        self.limit = None
        self.next_growth = 0.0
        self.last_notice = 0.0
        self.notice = {}

    def check(self, maximum, gpu=None, *, sleep=time.sleep, timeout=12, after_gpu_oom=False):
        start = time.monotonic()
        while True:
            memory = read_memory_status()
            ram = memory.available_physical_bytes if memory else None
            commit = memory.commit_headroom_bytes if memory else None
            free = gpu() if callable(gpu) else gpu
            now = time.monotonic()
            # GPU pressure alone should not preempt driver-managed shared memory.
            critical = memory is not None and (ram < GIB // 2 or commit < GIB // 2)
            if after_gpu_oom and free is not None and free < GIB:
                critical = True
            low = any(x is not None and x < GIB for x in (ram, commit, free))
            if low:
                self.limit = 1
                self.next_growth = now + 4
            elif self.limit is not None and now >= self.next_growth:
                self.limit *= 2
                self.next_growth = now + 2
                if self.limit >= maximum:
                    self.limit = None
            state = "waiting" if critical else "limited" if low else ""
            if state != self.state or (critical and now - self.last_notice >= 5):
                self.state = state
                self.last_notice = now
                self.notice = dict(resource_state=state or "recovered", ram=ram, commit=commit,
                                   gpu=free, wait_seconds=int(now - start))
                if self.notify:
                    self.notify(self.notice)
                logging.getLogger(__name__).info("%s", notice_text(self.notice, True))
            if not critical:
                return min(maximum, self.limit or maximum)
            if timeout is not None and now - start >= timeout:
                raise MemoryError("Insufficient physical memory or Windows commit headroom after waiting")
            sleep(1)
