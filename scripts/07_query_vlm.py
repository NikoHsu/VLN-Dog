#!/usr/bin/env python3
"""在 conda VLM 环境中批量查询扫描图像。

运行:
    conda activate vlm_env
    python scripts/07_query_vlm.py \
        --image output/stage7/scan/scan_00.png --instruction "去红色箱子旁边"
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def parse_args():
    parser = argparse.ArgumentParser(description="批量 VLM 图像查询")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/vlm.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from vlm_dog.perception import VLMInterface

    vlm = VLMInterface(str(args.config))
    print(f"[VLM] 模型={vlm.model_name}")
    load_start = time.time()
    vlm.load_model(device=args.device)
    print(f"[VLM] 加载耗时={time.time() - load_start:.1f}s")

    if args.interactive:
        print(json.dumps({"event": "ready", "model": vlm.model_name}), flush=True)
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            request = json.loads(text)
            image_path = Path(request["image"])
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            query_start = time.time()
            result = vlm.query([rgb], request.get("instruction", args.instruction))
            print(
                json.dumps(
                    {
                        "id": request.get("id"),
                        "result": result,
                        "elapsed_s": time.time() - query_start,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        vlm.unload()
        return

    if not args.image or args.output is None:
        raise SystemExit("非交互模式必须提供 --image 和 --output")
    results = []
    for image_path in args.image:
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        query_start = time.time()
        result = vlm.query([rgb], args.instruction)
        result["image"] = str(image_path)
        result["elapsed_s"] = time.time() - query_start
        results.append(result)
        print(
            f"[VLM] {image_path.name}: target={result.get('target_object')}, "
            f"bbox={result.get('target_bbox')}, action={result.get('action')}, "
            f"耗时={result['elapsed_s']:.1f}s"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as file:
        json.dump({"instruction": args.instruction, "results": results}, file, indent=2, ensure_ascii=False)
    print(f"[VLM] 输出={args.output}")

    vlm.unload()
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()
