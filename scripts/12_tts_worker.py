#!/usr/bin/env python3
"""常驻 Piper 中文 TTS 工作进程。

主程序通过 stdin 逐行发送 JSON 请求，worker 只输出 JSON 事件。Piper 模型
只在启动时加载一次；每句话合成到临时 WAV 后通过 PulseAudio/ALSA 播放。
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="本地 Piper TTS worker")
    parser.add_argument("--config", type=Path, default=Path("config/voice.yaml"))
    return parser.parse_args()


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_tts_config(path):
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)["voice"]["tts"]
    model_path = Path(config["model_path"]).expanduser().resolve()
    config_path = Path(config["config_path"]).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Piper 模型不存在: {model_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Piper 配置不存在: {config_path}")
    return config, model_path, config_path


def playback_command(config, wav_path):
    backend = str(config.get("playback_backend", "pulse")).lower()
    if backend == "pulse":
        return ["paplay", str(wav_path)]
    if backend == "alsa":
        command = ["aplay", "-q"]
        device = config.get("playback_device")
        if device:
            command.extend(["-D", str(device)])
        return command + [str(wav_path)]
    if backend == "none":
        return []
    raise ValueError(f"不支持的 TTS 播放后端: {backend}")


def main():
    args = parse_args()
    config, model_path, config_path = load_tts_config(args.config)

    from piper import PiperVoice, SynthesisConfig

    load_started = time.monotonic()
    voice = PiperVoice.load(model_path, config_path=config_path)
    synthesis_config = SynthesisConfig(
        length_scale=float(config.get("length_scale", 1.0)),
        volume=float(config.get("volume", 1.0)),
    )
    emit(
        {
            "event": "ready",
            "model": model_path.name,
            "load_elapsed_s": time.monotonic() - load_started,
        }
    )

    with tempfile.TemporaryDirectory(prefix="vlm_dog_tts_") as temp_dir:
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                request = json.loads(raw)
            except json.JSONDecodeError as error:
                emit({"event": "error", "message": f"请求 JSON 无效: {error}"})
                continue

            request_id = request.get("id")
            text = " ".join(str(request.get("text", "")).split())
            if not text:
                emit(
                    {
                        "event": "error",
                        "id": request_id,
                        "message": "TTS 文本为空",
                    }
                )
                continue
            text = text[:240]
            wav_path = Path(temp_dir) / f"reply_{request_id}.wav"
            synthesis_started = time.monotonic()
            try:
                with wave.open(str(wav_path), "wb") as wav_file:
                    voice.synthesize_wav(
                        text,
                        wav_file,
                        syn_config=synthesis_config,
                    )
                synthesis_elapsed = time.monotonic() - synthesis_started
                emit(
                    {
                        "event": "speech_started",
                        "id": request_id,
                        "text": text,
                        "synthesis_elapsed_s": synthesis_elapsed,
                    }
                )
                command = playback_command(config, wav_path)
                if command:
                    subprocess.run(command, check=True)
                emit(
                    {
                        "event": "speech_finished",
                        "id": request_id,
                        "text": text,
                    }
                )
            except Exception as error:
                emit(
                    {
                        "event": "error",
                        "id": request_id,
                        "message": str(error),
                    }
                )


if __name__ == "__main__":
    main()
