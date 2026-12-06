#!/usr/bin/env python3
"""深度图可视化工具。

用法:
    python scripts/visualize_depth.py <depth.npy> [--max 10] [--save out.png] [--rgb rgb.png]

示例:
    python scripts/visualize_depth.py output/stage4/scene_depth.npy --rgb output/stage4/scene_rgb.png
    python scripts/visualize_depth.py output/stage5/hospital_depth.npy --max 15 --save /tmp/depth.png
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="可视化 npy 深度图")
    parser.add_argument("npy", help="深度图 .npy 文件路径")
    parser.add_argument("--max", type=float, default=None, dest="max_depth",
                        help="显示深度上限(m)，超过的被裁剪")
    parser.add_argument("--save", default=None, help="保存为 PNG 路径")
    parser.add_argument("--rgb", default=None, help="可选: 对应 RGB 图，并排显示")
    args = parser.parse_args()

    depth = np.load(args.npy)
    print(f"深度图: {depth.shape} {depth.dtype}")

    d = depth.astype(np.float64)
    finite = np.isfinite(d)
    valid = d[finite & (d > 0)]
    print(f"有效深度: [{valid.min():.2f}, {valid.max():.2f}] m  中位 {np.median(valid):.2f} m")

    cap = args.max_depth if args.max_depth else np.percentile(valid, 99)
    d_vis = np.clip(d, 0, cap)
    d_vis[~finite] = cap

    import matplotlib.pyplot as plt

    if args.rgb:
        from PIL import Image
        rgb = np.array(Image.open(args.rgb))
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(rgb)
        axes[0].set_title("RGB")
        axes[0].axis("off")
        ax = axes[1]
    else:
        fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(d_vis, cmap="turbo", vmin=0, vmax=cap)
    ax.set_title(f"Depth cap={cap:.1f}m")
    ax.axis("off")
    fig.colorbar(im, ax=ax, label="distance (m)")

    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"已保存: {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
