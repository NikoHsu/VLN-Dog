#!/usr/bin/env python3
"""faster-whisper 语音识别工作进程。

支持三种输入：
- microphone: 用 arecord 录音，能量阈值检测一句话后转写；
- text: 从 stdin 读取文本，便于无麦克风环境下验证导航链路；
- audio-file: 转写一个 WAV 文件后退出。

所有事件以 JSON 行输出到 stdout，供 Isaac 主进程异步读取。
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="本地 ASR worker")
    parser.add_argument("--config", type=Path, default=Path("config/voice.yaml"))
    parser.add_argument(
        "--source",
        choices=("microphone", "text", "replay"),
        default="microphone",
    )
    parser.add_argument("--audio-file", type=Path, default=None)
    return parser.parse_args()


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config["voice"]


class FasterWhisperASR:
    def __init__(self, config):
        from faster_whisper import WhisperModel

        asr = config["asr"]
        started = time.time()
        self.model = WhisperModel(
            asr.get("model", "base"),
            device=asr.get("device", "cpu"),
            compute_type=asr.get("compute_type", "int8"),
            cpu_threads=int(asr.get("cpu_threads", 4)),
        )
        self.language = asr.get("language", "zh")
        self.beam_size = int(asr.get("beam_size", 1))
        self.vad_filter = bool(asr.get("vad_filter", True))
        self.initial_prompt = asr.get("initial_prompt")
        self.load_elapsed_s = time.time() - started

    def transcribe(self, audio_path):
        started = time.time()
        segments, _ = self.model.transcribe(
            str(audio_path),
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
        )
        text = "".join(segment.text for segment in segments).strip()
        return text, time.time() - started


def write_wav(path, chunks, sample_rate, channels):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(sample_rate)
        file.writeframes(b"".join(chunks))


def record_utterance(config, temp_path):
    audio = config["audio"]
    sample_rate = int(audio.get("sample_rate", 16000))
    channels = int(audio.get("channels", 1))
    chunk_seconds = 0.05
    chunk_bytes = int(sample_rate * channels * 2 * chunk_seconds)
    threshold = float(audio.get("energy_threshold", 500))
    start_chunks_needed = int(audio.get("start_chunks", 2))
    end_silence_s = float(audio.get("end_silence_s", 0.8))
    min_speech_s = float(audio.get("min_speech_s", 0.35))
    max_utterance_s = float(audio.get("max_utterance_s", 8.0))
    pre_roll_chunks = int(float(audio.get("pre_roll_s", 0.25)) / chunk_seconds)
    device = audio.get("device")

    command = [
        "arecord",
        "-q",
        "-f",
        "S16_LE",
        "-r",
        str(sample_rate),
        "-c",
        str(channels),
        "-t",
        "raw",
    ]
    if device:
        command.extend(["-D", str(device)])
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    pre_roll = deque(maxlen=max(1, pre_roll_chunks))
    recorded = []
    speech_chunks = 0
    silence_chunks = 0
    start_count = 0
    recording = False
    started_at = None
    try:
        while True:
            data = process.stdout.read(chunk_bytes)
            if not data:
                break
            samples = np.frombuffer(data, dtype=np.int16)
            rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0
            if not recording:
                pre_roll.append(data)
                if rms >= threshold:
                    start_count += 1
                    if start_count >= start_chunks_needed:
                        recording = True
                        started_at = time.monotonic()
                        recorded.extend(pre_roll)
                        speech_chunks = len(recorded)
                else:
                    start_count = 0
                continue

            recorded.append(data)
            if rms >= threshold:
                speech_chunks += 1
                silence_chunks = 0
            else:
                silence_chunks += 1
            elapsed = time.monotonic() - started_at
            if speech_chunks * chunk_seconds < min_speech_s and elapsed > 1.5:
                recording = False
                recorded = []
                pre_roll.clear()
                start_count = 0
                continue
            if silence_chunks * chunk_seconds >= end_silence_s or elapsed >= max_utterance_s:
                break
    finally:
        process.terminate()
        try:
            process.wait(timeout=2.0)
        except Exception:
            process.kill()

    if not recorded:
        return None
    write_wav(temp_path, recorded, sample_rate, channels)
    return temp_path


def microphone_loop(asr, config):
    with tempfile.TemporaryDirectory(prefix="vlm_dog_asr_") as temp_dir:
        while True:
            wav_path = Path(temp_dir) / "utterance.wav"
            if record_utterance(config, wav_path) is None:
                continue
            text, elapsed = asr.transcribe(wav_path)
            if text:
                emit(
                    {
                        "event": "transcript",
                        "text": text,
                        "source": "microphone",
                        "elapsed_s": elapsed,
                    }
                )


def main():
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    config = load_config(args.config)
    asr = FasterWhisperASR(config)
    emit(
        {
            "event": "ready",
            "model": config["asr"].get("model", "base"),
            "source": "audio-file" if args.audio_file else args.source,
            "load_elapsed_s": asr.load_elapsed_s,
        }
    )

    if args.audio_file is not None:
        text, elapsed = asr.transcribe(args.audio_file)
        emit(
            {
                "event": "transcript",
                "text": text,
                "source": "audio-file",
                "elapsed_s": elapsed,
            }
        )
        return

    if args.source == "text":
        for line in sys.stdin:
            text = line.strip()
            if text:
                emit(
                    {
                        "event": "transcript",
                        "text": text,
                        "source": "text",
                        "elapsed_s": 0.0,
                    }
                )
        return

    try:
        microphone_loop(asr, config)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        emit({"event": "error", "message": str(error)})
        raise


if __name__ == "__main__":
    main()
