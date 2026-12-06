#!/usr/bin/env python3
"""模块 4：目标定位验证（v2 — VLM 只管语义，方向由几何计算）

读取场景图片 + 深度图 → VLM 语义识别 → 深度图定位 → 3D 坐标 + 方向。
在 conda vlm_env 中运行。

运行:
    conda activate vlm_env
    HF_ENDPOINT=https://hf-mirror.com python scripts/04_target_localization.py --instruction "去红色箱子旁边"
"""

import argparse, os, sys, numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--instruction", default="去红色箱子旁边")
args = parser.parse_args()

print("=" * 56)
print("模块 4：目标定位验证（几何方向）")
print(f"指令: {args.instruction}")
print("=" * 56)

STAGE4 = "/home/k/vlm-dog/output/stage4"
rgb_path = f"{STAGE4}/scene_rgb.png"
depth_path = f"{STAGE4}/scene_depth.npy"

if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
    print(f"[错误] 找不到场景图片。请先运行: ./isaaclab.sh -p scripts/04_scene_with_targets.py --enable_cameras")
    sys.exit(1)

from PIL import Image as PILImage
rgb = np.array(PILImage.open(rgb_path))
depth = np.load(depth_path)
print(f"\nRGB:  {rgb.shape}  Depth: {depth.shape} [{depth.min():.3f}, {depth.max():.3f}]")

# 相机内参
CAM_W, CAM_H = 640, 480
fx = fy = CAM_W * 24.0 / 20.955
cx, cy = CAM_W / 2, CAM_H / 2

# VLM——只管语义
from vlm_dog.perception import VLMInterface
vlm = VLMInterface("config/vlm.yaml")
print(f"\nVLM: {vlm.model_name}")
vlm.load_model()

result = vlm.query(images=[rgb], instruction=args.instruction)
print(f"\nVLM 语义输出:")
for k, v in result.items():
    print(f"  {k:20s}: {v}")

# ---- 目标定位：几何计算方向 ----
from vlm_dog.utils.geometry import locate_target_from_depth, pixel_to_direction

# ROI = 全图中心区域（VLM 给了目标位置描述后可以缩小，但通用方案用全图）
roi_x = range(0, CAM_W)
roi_y = range(CAM_H // 3, 2 * CAM_H // 3)

loc = locate_target_from_depth(depth, roi_x, roi_y, fx, fy, cx, cy)

print(f"\n--- 目标定位结果（几何方向） ---")
if loc["pixel"]:
    geo_direction = pixel_to_direction(loc["pixel"][0], CAM_W)
    print(f"  像素坐标:   {loc['pixel']}")
    print(f"  Camera 3D:  ({loc['camera_3d'][0]:.3f}, {loc['camera_3d'][1]:.3f}, {loc['camera_3d'][2]:.3f})")
    print(f"  深度:       {loc['depth']:.3f} m  (中位: {loc['depth_median']:.3f} m)")
    print(f"  方向(几何): {geo_direction}")
else:
    print("  ⚠️  无有效深度数据")

# 对比 VLM 输出的位置描述
if result.get("target_position"):
    print(f"\n  VLM 位置描述:  {result['target_position']}")
print(f"  VLM 建议动作:  {result.get('action')}")
print(f"  VLM 推理:      {result.get('reasoning')}")

# 已知真实位置
print(f"\n  真实目标位置:")
for name, pos in [("红色",(2.5,0.5,0.5)),("蓝色",(2.5,-0.5,0.5)),("绿色",(3.0,0,0.3))]:
    print(f"    {name}: {pos}")

vlm.unload()
print("\n✅ 模块 4 完成。方向由像素几何计算，VLM 只负责语义。")
