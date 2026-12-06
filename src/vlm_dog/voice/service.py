"""在 Isaac 主进程外部运行 ASR，并异步读取转写结果。"""

import json
import queue
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class VoiceTranscript:
    text: str
    source: str = "unknown"
    elapsed_s: float | None = None


def parse_voice_line(line: str) -> VoiceTranscript | None:
    """解析 ASR worker 输出的 JSON 行；非转写事件返回 None。"""
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or payload.get("event") != "transcript":
        return None
    text = str(payload.get("text", "")).strip()
    if not text:
        return None
    elapsed = payload.get("elapsed_s")
    return VoiceTranscript(
        text=text,
        source=str(payload.get("source", "unknown")),
        elapsed_s=float(elapsed) if elapsed is not None else None,
    )


class VoiceCommandService:
    """启动 ASR 子进程，并把转写文本放入线程安全队列。"""

    def __init__(
        self,
        command: Sequence[str],
        env: dict | None = None,
        log: Callable[[str], None] = print,
    ):
        self.command = [str(value) for value in command]
        self.env = env
        self.log = log
        self._queue: queue.Queue[VoiceTranscript] = queue.Queue()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.ready = threading.Event()

    def start(self):
        if self._process is not None:
            return
        self._process = subprocess.Popen(
            self.command,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._thread.start()

    def _read_stdout(self):
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            if self._stop.is_set():
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                self.log(f"[语音/ASR] {raw}")
                continue
            event = payload.get("event") if isinstance(payload, dict) else None
            if event == "ready":
                self.ready.set()
                self.log(
                    f"[语音/ASR] 就绪 model={payload.get('model')} "
                    f"source={payload.get('source')}"
                )
                continue
            if event == "error":
                self.log(f"[语音/ASR错误] {payload.get('message', raw)}")
                continue
            transcript = parse_voice_line(raw)
            if transcript is not None:
                self._queue.put(transcript)
        self.ready.set()

    def poll(self) -> list[VoiceTranscript]:
        items = []
        while True:
            try:
                items.append(self._queue.get_nowait())
            except queue.Empty:
                return items

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def close(self):
        self._stop.set()
        if self._process is None:
            return
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2.0)
        self._process = None
        self._thread = None
