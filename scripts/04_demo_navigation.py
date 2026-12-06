#!/usr/bin/env python3
"""阶段 4: 完整导航 Demo（模块 6-7）

串联 VLM 感知 → 导航规划 → 运动控制的完整闭环。
在 Isaac Sim 中让 Go2 根据自然语言指令走到目标位置。

运行方式:
    cd /home/k/IsaacLab
    ./isaaclab.sh -p /home/k/vlm-dog/scripts/04_demo_navigation.py --指令 "去红色箱子旁边"

注意: 需要在 Isaac Sim 内核中运行。
"""

import argparse
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser(description="VLM 机器狗导航 Demo")
    parser.add_argument(
        "--指令", "--instruction",
        type=str,
        default="向前走到房间尽头",
        help="自然语言导航指令",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="最大控制步数",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无头模式（无需 GUI）",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("阶段 4: VLM 机器狗导航 Demo")
    print(f"指令: {getattr(args, '指令')}")
    print("=" * 60)

    # 检查是否在 Isaac Sim 环境中
    try:
        from isaaclab.app import AppLauncher
        IN_SIM = True
    except ImportError:
        IN_SIM = False

    if not IN_SIM:
        print("\n[INFO] 当前不在 Isaac Sim 环境中。")
        print("\n请在 Isaac Lab 内核中运行本脚本:")
        print("  cd /home/k/IsaacLab")
        print(f"  ./isaaclab.sh -p /home/k/vlm-dog/scripts/04_demo_navigation.py --指令 \"{getattr(args, '指令')}\"")
        print()
        print("如果没有 Isaac Lab 环境，可以先做纯 Python 导航模拟测试:")
        print("  python /home/k/vlm-dog/scripts/04_demo_navigation.py --mock")
        sys.exit(0)

    # === Isaac Sim 内运行 ===
    app_launcher = AppLauncher(headless=args.headless)
    sim_app = app_launcher.app

    import torch
    import isaaclab.sim as sim_utils

    # 初始化 pipeline
    from vlm_dog.pipeline import VLMDogPipeline

    pipeline = VLMDogPipeline()

    # TODO: 创建 Isaac Lab 环境和 Go2 场景后绑定
    # env = ...
    # pipeline.setup(env)

    # TODO: 加载 VLM 模型
    # pipeline.vlm.load_model()

    print(f"\n[Demo] 开始导航: {getattr(args, '指令')}")
    print("[Demo] 按 Ctrl+C 停止。")

    try:
        while sim_app.is_running():
            sim_app.update()
            # TODO: 每帧调用 pipeline 的步进逻辑
            # success = pipeline.run(args.指令, args.max_steps)
    except KeyboardInterrupt:
        print("\n[Demo] 用户中断。")

    sim_app.close()


if __name__ == "__main__":
    main()
