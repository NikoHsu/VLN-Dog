#!/usr/bin/env python3
"""阶段 1: 环境综合检查。

检查项分两类：
  A. 静态检查 — 目录/文件存在、pip 包安装状态
  B. 运行时检查 — 核心模块 import、GPU/CUDA 可用性

运行时模块（isaaclab_assets, isaaclab_tasks）依赖 pxr/USD，
需 Isaac Sim AppLauncher 启动后才可 import，此处只检查文件存在性。
"""

import os
import subprocess
import sys
from pathlib import Path


ISAACLAB_DIR = Path("/home/k/IsaacLab")
ISAAC_SIM_DIR = ISAACLAB_DIR / "_isaac_sim"
SOURCE_DIR = ISAACLAB_DIR / "source"

CORE_PACKAGES = ["isaaclab", "isaaclab_rl"]
RUNTIME_PACKAGES = ["isaaclab_assets", "isaaclab_tasks"]


def check(label: str, passed: bool, detail: str = ""):
    mark = "✓" if passed else "✗"
    line = f"[{mark}] {label}"
    if detail:
        line += f"\n      {detail}"
    print(line)
    return passed


def main():
    print("=" * 56)
    print("阶段 1: VLM-Dog 环境综合检查")
    print("=" * 56)
    results = []

    # ==========================================
    # A. 静态检查
    # ==========================================
    print("\n── A. 文件和目录检查 ──")

    r = check("Isaac Lab 源码目录", SOURCE_DIR.is_dir(), str(SOURCE_DIR))
    results.append(r)

    is_link = ISAAC_SIM_DIR.is_symlink()
    target = os.readlink(ISAAC_SIM_DIR) if is_link else "缺失"
    r = check("_isaac_sim 符号链接", is_link and ISAAC_SIM_DIR.is_dir(), f"→ {target}")
    results.append(r)

    python_sh = ISAAC_SIM_DIR / "python.sh"
    r = check("Isaac Sim python.sh", python_sh.is_file(), str(python_sh))
    results.append(r)

    for pkg in CORE_PACKAGES + RUNTIME_PACKAGES:
        d = SOURCE_DIR / pkg
        r = check(f"{pkg}/ 源码目录", d.is_dir(), str(d))
        results.append(r)

    # pip 安装状态（检查 Isaac Sim Python）
    try:
        rv = subprocess.run(
            [str(python_sh), "-m", "pip", "list"],
            capture_output=True, text=True, timeout=15,
        )
        pip_list = rv.stdout
    except Exception:
        pip_list = ""

    for pkg in CORE_PACKAGES + RUNTIME_PACKAGES:
        installed = pkg in pip_list
        ver = ""
        if installed:
            for line in pip_list.split("\n"):
                if line.startswith(pkg):
                    parts = line.split()
                    ver = parts[-1] if len(parts) > 1 else ""
                    break
        hint = "" if installed else f" → 执行: bash _isaac_sim/python.sh -m pip install -e source/{pkg}"
        r = check(f"{pkg} pip 已安装", installed, f"v{ver}{hint}")
        results.append(r)

    cfg_dir = Path("/home/k/vlm-dog/config")
    for fname in ["robot.yaml", "vlm.yaml", "navigation.yaml"]:
        fp = cfg_dir / fname
        r = check(f"config/{fname}", fp.is_file(), str(fp))
        results.append(r)

    # ==========================================
    # B. 运行时检查
    # ==========================================
    print("\n── B. 运行时检查 ──")

    # 检查 conda 环境
    conda_env = os.environ.get("CONDA_DEFAULT_ENV", "")
    if conda_env:
        print(f"  ℹ  Conda 环境: {conda_env}")
    else:
        print("  ⚠  未检测到 conda 环境，运行时检查可能失败。")
        print("      请先: conda activate vlm_env")

    py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    r = check("Python 版本", sys.version_info[:2] == (3, 11), py)
    results.append(r)

    for pkg in CORE_PACKAGES:
        try:
            mod = __import__(pkg)
            path = getattr(mod, "__file__", "?")
            r = check(f"import {pkg}", True, path)
        except ImportError as e:
            hint = ""
            if not conda_env:
                hint = " (是否已 conda activate vlm_env?)"
            r = check(f"import {pkg}", False, str(e) + hint)
        results.append(r)

    print("\n  ℹ  isaaclab_assets / isaaclab_tasks 依赖 pxr（Isaac Sim 内核）")
    print("    需在 AppLauncher 启动后方可 import。当前只检查文件存在。")
    for pkg in RUNTIME_PACKAGES:
        init = SOURCE_DIR / pkg / pkg / "__init__.py"
        r = check(f"{pkg} 文件就绪 (import 需仿真环境)", init.is_file(), str(init))
        results.append(r)

    try:
        import torch
        ok = torch.cuda.is_available()
        detail = ""
        if ok:
            gpu = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            detail = f"{gpu} ({vram:.1f} GB)"
        else:
            detail = "CUDA 不可用"
        r = check("GPU / CUDA", ok, detail)
    except ImportError:
        r = check("GPU / CUDA", False, "PyTorch 未安装")
    results.append(r)

    # ==========================================
    # 总结
    # ==========================================
    print()
    passed = sum(results)
    total = len(results)
    print("─" * 56)
    if passed == total:
        print(f"  ✅ 全部 {total} 项通过 — VLM-Dog 环境就绪！")
    else:
        print(f"  ⚠️  {total - passed}/{total} 项未通过，按提示修复。")

    print()
    print("  下一步 — 阶段 2 传感器测试:")
    print("    cd /home/k/IsaacLab && conda deactivate")
    print("    ./isaaclab.sh -p /home/k/vlm-dog/scripts/02_test_sensors.py")
    print()
    print("  ℹ  ./isaaclab.sh 前需 conda deactivate（见 README 坑2）")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
