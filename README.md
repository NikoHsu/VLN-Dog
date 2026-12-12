# VLN-Dog: VLM 驱动的四足机器狗导航

基于 NVIDIA Isaac Lab、Unitree Go2 和 Qwen2.5-VL 的室内视觉语言导航原型。

<https://www.bilibili.com/video/BV15V1xzbExH>

![VLM Demo](assets/vlm-demo.gif)

项目学习与代码阅读指南：[PROJECT_STUDY_GUIDE.md](PROJECT_STUDY_GUIDE.md)

项目把自然语言指令转换为目标位置，再通过 A*、DWA 和 locomotion policy
驱动机器狗完成导航：

```text
自然语言指令
→ VLM 场景理解
→ RGB-D 目标定位
→ A* 全局规划
→ DWA 局部控制
→ Go2 / Spot locomotion policy
```

## 基础能力

- Qwen2.5-VL 图像理解与结构化输出；
- 多视角 RGB-D 扫描；
- bbox、颜色 mask 和深度主簇定位；
- 相机坐标到世界坐标转换；
- 医院 USD 几何生成 occupancy grid；
- A* 全局规划和 DWA 局部避障；
- Go2 / Spot 预训练策略推理；
- 固定场景指标、轨迹和可视化；
- 多目标任务与语音入口。

## 硬件与运行环境

项目在以下环境中完成主要验证：

- NVIDIA GeForce RTX 4090 Laptop，16 GB 显存；
- Ubuntu 22.04；
- Isaac Sim 5.1；
- Isaac Lab；
- Python 3.11；
- Qwen2.5-VL-7B，4-bit 推理。

项目使用两个 Python 环境：

| 用途 | Python |
|---|---|
| Isaac Sim、Isaac Lab、PhysX、USD、导航主程序 | Isaac Sim 内置 Python |
| VLM、单元测试、ASR、离线工具 | conda `vlm_env` |

## 项目结构

```text
.
├── assets/                  # 医院 USD 和几何资源
├── checkpoints/             # Go2 / Spot 策略权重
├── config/                  # 导航、VLM、机器人和任务配置
├── scripts/                 # 分阶段运行入口
├── src/vlm_dog/             # 感知、导航、控制、任务和语音模块
├── tests/                   # 单元测试
├── output/stage5/           # 地图和元数据
├── PROJECT_STUDY_GUIDE.md   # 基础学习指南
└── LICENSE                  # MIT 许可证
```

## 环境准备

```bash
conda create -n vlm_env python=3.11 -y
conda activate vlm_env
pip install -e .
```

Isaac Lab 相关包需要安装到 Isaac Sim 内置 Python 中：

```bash
cd /path/to/IsaacLab
bash _isaac_sim/python.sh -m pip install -e source/isaaclab
bash _isaac_sim/python.sh -m pip install -e source/isaaclab_assets
bash _isaac_sim/python.sh -m pip install -e source/isaaclab_tasks
bash _isaac_sim/python.sh -m pip install -e source/isaaclab_rl
```

配置 Isaac Sim 路径：

```bash
ln -s /path/to/isaac-sim /path/to/IsaacLab/_isaac_sim
```

## 快速验证

单元测试只覆盖 CPU 代码，不启动 Isaac Sim，不加载 CUDA、VLM 权重或语音模型。
要求的 Python 版本为 3.10–3.11。

首次运行安装轻量测试依赖：

```bash
python3 -m pip install -r requirements-test.txt
```

在已激活的项目环境中执行：

```bash
python -m unittest discover -s tests -v
```

测试依赖只有 `numpy`、`scipy` 和 `PyYAML`，`unittest` 使用 Python 标准库。
依赖准备好后，完整测试通常在 30 秒内结束；当前完整测试执行约 0.25 秒，
包含 Python 启动的总命令时间约 3 秒。

测试按功能拆分：

| 模块 | 测试数 | 覆盖内容 |
|---|---:|---|
| 感知定位 | 16 | bbox、深度主簇、相机变换、停靠点 |
| 导航规划 | 16 | A*、DWA、恢复与停滞检测 |
| 任务系统 | 24 | 目的地解析、任务加载、重试和跳段 |
| 机器人配置 | 3 | Go2 / Spot profile 校验 |
| 语音通信 | 10 | ASR 队列、转写解析和 TTS 回声抑制 |
| 离线评测 | 4 | 回归门槛和场景真值 |

这些测试运行成本很低，不需要合并或删除。

检查环境：

```bash
/path/to/isaac-sim/python.sh scripts/01_test_isaaclab.py
```

验证 RGB-D 相机：

```bash
cd /path/to/IsaacLab
CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
  ./isaaclab.sh -p /path/to/project/scripts/02_test_sensors.py \
  --enable_cameras
```

单独验证 VLM：

```bash
conda activate vlm_env
python scripts/03_test_vlm.py
```

## 基础导航

在 Isaac Lab 环境中运行医院地图 A* + DWA：

```bash
cd /path/to/IsaacLab
CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
  ./isaaclab.sh -p /path/to/project/scripts/05_navigation_closed_loop.py \
  --headless
```

验证预训练 locomotion policy：

```bash
cd /path/to/IsaacLab
CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
  ./isaaclab.sh -p /path/to/project/scripts/06_test_locomotion_policy.py \
  --headless
```

运行 VLM 端到端导航：

```bash
cd /path/to/IsaacLab
CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm \
  ./isaaclab.sh -p /path/to/project/scripts/07_end_to_end_navigation.py \
  --headless --enable_cameras \
  --instruction "去红色箱子旁边" \
  --target 7.0 1.5 0.45 --target-color red
```

输出默认写入 `output/`：

- `end_to_end_metrics.json`：定位、终点、碰撞和直立度；
- `end_to_end_trajectory.npz`：全局路径和机器人轨迹；
- `end_to_end_navigation.png`：路径可视化；
- `scan/`：RGB、深度和相机参数。

## 外部资源

以下内容体积较大，按需准备：

- Qwen2.5-VL 模型权重；
- `assets/Materials/` 医院原厂材质；
- `models/` 本地语音模型。

没有医院材质仍可运行程序，但 RGB 场景和视觉识别效果会受到影响。

## 完整导航启动

以下命令对应已测试环境中的 `/home/k/vlm-dog`。如果项目目录不同，只替换命令中的项目路径。

### VLM 视觉导航

```bash
cd /home/k/IsaacLab
DISPLAY=:1 CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm PYTHONUNBUFFERED=1 \
./isaaclab.sh -p /home/k/vlm-dog/scripts/07_end_to_end_navigation.py \
  --robot spot --enable_cameras \
  --voice-vlm --voice-source microphone --voice-reply \
  --max-control-steps 8000 \
  --output-dir /home/k/vlm-dog/output/stage7/final_vlm
```

启动后会先加载 Qwen，约十几秒；等语音提示后说目的地，例如：

```text
去自动售货机
去上楼楼梯
去走廊尽头的门
结束导航
```

### 语义地图导航

```bash
cd /home/k/IsaacLab
DISPLAY=:1 CONDA_PREFIX= CONDA_DEFAULT_ENV= TERM=xterm PYTHONUNBUFFERED=1 \
./isaaclab.sh -p /home/k/vlm-dog/scripts/07_end_to_end_navigation.py \
  --robot spot --enable_cameras \
  --voice-semantic --voice-source microphone --voice-reply \
  --max-control-steps 8000 \
  --output-dir /home/k/vlm-dog/output/stage7/final_semantic
```

语义模式不加载 Qwen，启动更快，适合固定地点：

```text
去护士站
去第三个病房
去下楼楼梯
去自动售货机
结束导航
```

没有麦克风时，把 `--voice-source microphone` 改成 `--voice-source text`，
直接在终端输入目的地。

没有显示器时，在 `isaaclab.sh` 的脚本参数中加入 `--headless`，同时保留
`--enable_cameras`。

两种模式不要同时使用：`--voice-semantic` 是完整语义地图模式，
`--voice-vlm` 是完整视觉模式。旧参数 `--voice-only` 仍兼容，但推荐使用
`--voice-semantic`。

说“结束导航”会停车、等待语音播报结束，保存 `end_to_end_metrics.json`、
`end_to_end_trajectory.npz` 和 `end_to_end_navigation.png`，然后自动退出。

## 常见环境问题

- 坑 1：`_isaac_sim` 符号链接缺失
- 坑 2：conda 环境导致 `isaaclab.sh` 选错 Python
- 坑 3：`pxr` 只在仿真启动后才可用
- 坑 4：Isaac Lab 的包要装到 Isaac Sim Python 中
- 坑 5：NVIDIA 590 驱动 + Optimus 笔记本导致计算引擎初始化失败
- 坑 6：Hugging Face 国内网络不可达
- 坑 7：Qwen2.5-VL 类名下划线
- 坑 8：Isaac Sim 5.1 `pxr` API 变更
- 坑 9：4-bit VLM 偶尔反转左右方向
- 坑 10：医院 USD 是远程引用壳
- 坑 11：USD instance/prototype 导致地图漏掉障碍
- 坑 12：DWA 路径末尾前瞻导致斜穿墙或零速度
- 坑 13：相机世界位姿返回 0/NaN
- 坑 14：缺少医院 Materials 导致 RGB 偏红
- 坑 15：VLM bbox 坐标格式不统一
- 坑 16：VLM 子进程继承 Isaac PYTHONPATH 后 CUDA OOM
- 坑 17：残留 Isaac/Kit 进程占用显存
- 坑 18：沙箱中 `nvidia-smi` 无法连接驱动
- 坑 19：16 GB 显存同时运行 Isaac 和 7B VLM 余量很小
- 坑 20：深度反投影落在目标表面而不是中心
- 坑 21：headless 扫描相机位姿滞后
- 坑 22：深度先命中不可见遮挡几何
- 坑 23：GUI 等待期间机器狗塌腿
- 坑 24：自动导航速度慢且 RL 行走姿态偏低
- 坑 25：医院 UV 损坏和材质目录缺失
- 坑 26：跟随相机绑定到 Go2 base
- 坑 27：更换 Go2 checkpoint 无法解决低姿态
- 坑 28：指令颜色与场景目标颜色不一致
- 坑 29：移动目标箱制造无效成功
- 坑 30：仿真导航墙钟耗时远高于速度指令预期
- 坑 31：家具材质被程序材质覆盖
- 坑 32：恢复家具表面需要 Props 和 Materials
- 坑 33：无颜色目标使用深度分位会包含背景
- 坑 34：导航停滞时没有中途恢复
- 坑 35：恢复展示站姿时水平漂移
- 坑 36：返航倒车和原地转向问题
- 坑 37：每个物理子步重复刷新 Kit/RTX
- 坑 38：语音 VLM 延迟加载与最后一步失败
- 坑 39：TTS 抢占 ALSA 和麦克风自听
- 坑 40：VLM 把普通病床识别成目标病房

如需环境配置、硬件适配或故障排查资料，欢迎通过微信或视频号联系
`agi_niko`。

## 当前边界

- 当前是仿真环境中的第一阶段原型；
- 位置主要来自仿真状态，尚未接入真实状态估计；
- 地图是固定先验地图；
- DWA 尚未使用实时深度 costmap；
- 目标定位依赖颜色先验；
- 尚未接入动态障碍在线重规划和真实机器人 sim-to-real。

## 许可证

本项目代码采用 [MIT License](LICENSE)。

Isaac Sim、Isaac Lab、Qwen 模型、医院场景资源和第三方模型权重仍受各自
许可证约束，不在本项目 MIT 许可证的授权范围内。

## 部署与咨询

- 项目部署与环境配置
- GPU 硬件适配与 VLM 档位选择
- 完整报错库与故障定位
- 答疑讨论群与一对一问题定位

微信：`agi_niko`（咨询＋V）
