"""在主进程外运行 Piper TTS，并异步发送语音回复。"""

import json
import subprocess
import threading
import time
from collections import deque
from difflib import SequenceMatcher
from typing import Callable, Sequence


def normalize_echo_text(text: str) -> str:
    """去掉标点和空白，保留中英文数字，用于机器人自听文本匹配。"""
    return "".join(character for character in str(text).casefold() if character.isalnum())


class TtsService:
    """管理常驻 TTS 子进程；导航主循环只做非阻塞文本投递。"""

    def __init__(
        self,
        command: Sequence[str],
        env: dict | None = None,
        log: Callable[[str], None] = print,
        max_pending: int = 4,
        echo_cooldown_s: float = 2.0,
        echo_memory_s: float = 15.0,
        echo_similarity: float = 0.72,
        echo_min_chars: int = 6,
    ):
        if max_pending < 1:
            raise ValueError("max_pending 必须至少为 1")
        if echo_cooldown_s < 0.0:
            raise ValueError("echo_cooldown_s 不能小于 0")
        if echo_memory_s < 0.0:
            raise ValueError("echo_memory_s 不能小于 0")
        if not 0.0 <= echo_similarity <= 1.0:
            raise ValueError("echo_similarity 必须在 [0, 1] 内")
        if echo_min_chars < 1:
            raise ValueError("echo_min_chars 必须至少为 1")
        self.command = [str(value) for value in command]
        self.env = env
        self.log = log
        self.max_pending = int(max_pending)
        self.echo_cooldown_s = float(echo_cooldown_s)
        self.echo_memory_s = float(echo_memory_s)
        self.echo_similarity = float(echo_similarity)
        self.echo_min_chars = int(echo_min_chars)
        self.ready = threading.Event()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._request_id = 0
        self._outstanding: set[int] = set()
        self._speaking = False
        self._last_finished_at = 0.0
        self._recent_replies: deque[tuple[str, float]] = deque(maxlen=8)

    def start(self):
        if self._process is not None:
            return
        self._process = subprocess.Popen(
            self.command,
            env=self.env,
            stdin=subprocess.PIPE,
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
            raw = line.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                self.log(f"[TTS] {raw}")
                continue
            event = payload.get("event") if isinstance(payload, dict) else None
            request_id = payload.get("id") if isinstance(payload, dict) else None
            if event == "ready":
                self.ready.set()
                self.log(
                    f"[语音/TTS] 就绪 model={payload.get('model')} "
                    f"加载={float(payload.get('load_elapsed_s', 0.0)):.2f}s"
                )
            elif event == "speech_started":
                with self._state_lock:
                    self._speaking = True
                self.log(
                    f"[语音/TTS] 播报 {payload.get('text')!r} "
                    f"合成={float(payload.get('synthesis_elapsed_s', 0.0)):.2f}s"
                )
            elif event == "speech_finished":
                normalized_reply = normalize_echo_text(payload.get("text", ""))
                with self._state_lock:
                    self._speaking = False
                    self._last_finished_at = time.monotonic()
                    if normalized_reply:
                        self._recent_replies.append(
                            (normalized_reply, self._last_finished_at)
                        )
                    if request_id is not None:
                        self._outstanding.discard(int(request_id))
            elif event == "error":
                with self._state_lock:
                    if request_id is not None:
                        self._outstanding.discard(int(request_id))
                    self._speaking = False
                self.log(f"[语音/TTS错误] {payload.get('message', raw)}")
        self.ready.set()

    def say(self, text: str) -> bool:
        """非阻塞投递一句回复；队列满时丢弃，避免播报积压。"""
        value = " ".join(str(text).split())
        if not value:
            return False
        with self._write_lock:
            if self._process is None or self._process.stdin is None:
                return False
            if self._process.poll() is not None:
                return False
            with self._state_lock:
                if len(self._outstanding) >= self.max_pending:
                    self.log(f"[语音/TTS] 队列已满，丢弃回复: {value!r}")
                    return False
                self._request_id += 1
                request_id = self._request_id
                self._outstanding.add(request_id)
            request = {"id": request_id, "text": value}
            try:
                self._process.stdin.write(
                    json.dumps(request, ensure_ascii=False) + "\n"
                )
                self._process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                with self._state_lock:
                    self._outstanding.discard(request_id)
                self.log(f"[语音/TTS错误] 无法投递回复: {error}")
                return False
        return True

    def should_ignore_transcript(self, text: str) -> bool:
        """识别播报窗口、冷却时间和延迟返回的机器人自听文本。"""
        normalized = normalize_echo_text(text)
        now = time.monotonic()
        with self._state_lock:
            busy = self.is_alive() and (self._speaking or bool(self._outstanding))
            cooldown = now - self._last_finished_at < self.echo_cooldown_s
            recent_replies = tuple(self._recent_replies)
        if busy or cooldown:
            return True
        if len(normalized) < self.echo_min_chars:
            return False
        for spoken, finished_at in reversed(recent_replies):
            if now - finished_at > self.echo_memory_s:
                continue
            if normalized in spoken or spoken in normalized:
                return True
            similarity = SequenceMatcher(None, normalized, spoken).ratio()
            if similarity >= self.echo_similarity:
                return True
        return False

    def is_alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def wait_until_idle(self, timeout_s: float = 5.0) -> bool:
        """等待当前队列中的回复播放完成，避免退出时截断语音。"""
        if timeout_s <= 0.0:
            raise ValueError("timeout_s 必须大于 0")
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            with self._state_lock:
                busy = self._speaking or bool(self._outstanding)
            if not busy:
                return True
            time.sleep(0.05)
        return False

    def close(self):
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
