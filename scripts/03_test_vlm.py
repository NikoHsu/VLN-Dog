#!/usr/bin/env python3
"""阶段 3: VLM 推理测试

下载并加载 Qwen2.5-VL-7B，用测试图像验证场景理解能力。
首次运行会自动下载模型 (~15 GB)，请确保网络通畅。
"""

import sys
import numpy as np


def main():
    print("=" * 50)
    print("阶段 3: VLM 推理测试")
    print("=" * 50)

    # 检查 NVIDIA GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"GPU: {gpu_name} ({vram_gb:.1f} GB)")
        else:
            print("[✗] 未检测到 CUDA GPU，VLM 推理需要 GPU。")
            sys.exit(1)
    except ImportError:
        print("[✗] PyTorch 未安装。请先安装依赖: pip install torch")
        sys.exit(1)

    # 加载 VLM
    from vlm_dog.perception import VLMInterface

    vlm = VLMInterface("config/vlm.yaml")
    print(f"模型: {vlm.model_name}")

    try:
        vlm.load_model(device="cuda:0")
    except Exception as e:
        print(f"[✗] 模型加载失败: {e}")
        print("\n可能原因:")
        print("  1. 未安装 transformers: pip install transformers accelerate")
        print("  2. 显存不足（需要 ~8 GB VRAM with 4-bit）")
        print("  3. 网络问题，无法下载模型")
        print("\n备选: 使用更小的 VLM 模型，修改 config/vlm.yaml 的 model_name:")
        print("  - Qwen/Qwen2.5-VL-3B-Instruct (~6 GB VRAM)")
        print("  - 或跳过 VLM 测试，直接进入导航集成")
        sys.exit(1)

    # 测试推理：用空白图像 + 简单指令
    print("\n[TEST] 测试 VLM 推理...")
    dummy_image = np.zeros((336, 336, 3), dtype=np.uint8)
    dummy_image[:, :100] = [255, 0, 0]  # 左侧红色块（模拟障碍物）

    result = vlm.query(
        images=[dummy_image],
        instruction="向前走到蓝色区域"
    )

    print(f"\nVLM 输出:")
    print(f"  target_object:   {result.get('target_object')}")
    print(f"  target_direction: {result.get('target_direction')}")
    print(f"  target_distance:  {result.get('target_distance')}")
    print(f"  obstacles:        {result.get('obstacles')}")
    print(f"  action:           {result.get('action')}")
    print(f"  reasoning:        {result.get('reasoning', '')[:100]}")

    # 释放显存
    vlm.unload()
    print("\n✅ VLM 测试完成。模型已卸载。")


if __name__ == "__main__":
    main()
