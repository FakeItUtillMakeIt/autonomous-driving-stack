# RealityView V7 离线重建与在线显示

[进入 V7.1 高分辨率、多时刻与运动实例对照实验](quality_v71.md)

Git 标签 `reality-v6-baseline` 保留原版 V6。默认回放继续使用 V6。V7 离线实验只处理显示层，感知、占用、规划和控制不读取离线高斯、标注或合成图像。

## 准备连续输入

从仓库根目录执行，需要已编译的 full 版 `build/driving_app`、原有 V6 TensorRT 模型、完整 nuScenes mini 的 samples、sweeps 和标注。命令使用新的输出目录，避免覆盖已有回放。

```bash
python tools/nuscenes/prepare_continuous.py --root ~/dataset/nuscenes --scene scene-0103
scene=data/replay/continuous/scene-0103
python tools/visualization/validate_views.py "$scene" output/capture-0103.json
```

以 100 ms 为目标间隔选择真实激光扫描，激光容差 30 ms。每路相机取距扫描最近、偏差至多 60 ms 的独立曝光。缺失或重复的观测会跳过，保留时间缺口。投影包含曝光位姿补偿。离线专用的 `offline_boxes.json` 使用首帧雷达世界坐标，按实例对关键帧位置、尺寸、展开后的航向角插值。只屏蔽平面位置跨度达到 0.5 m 的车辆与行人，标注缺失、近裁剪面及形变目标仍可能留下残影。

`bin_source.replay_clock` 指向时间清单，和非零 `replay_hz` 互斥。按采集间隔调度，落后超过 100 ms 时重新对齐墙钟，传感器时间戳保持原值。支持帧号从 0 开始且连续、相邻间隔最多 5 秒的文件序列。

## 在线回放与视图切换

```bash
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --temporal-covariance --interactive --out output/live-0103
```

在交互窗口按 V 切换实景与结构化视图。虚拟视图按估计地平面和同帧语义占用着色，显示自车、目标框、预测和路径。加 `--virtual` 可以直接输出虚拟视图。无窗口测速时去掉 `--interactive`，检查 run.log 中的 FreeView、ReplayLatency、EncodeLatency。

`--temporal-covariance` 启用可选的跨帧平面拟合。对已验证的同体素静态观测，统一法线方向，按支持次数融合并用法向残差更新高斯厚度。中心保持当前帧位置。该步骤只读取当前和历史观测，不加载离线检查点。实时显示目标为 30 Hz，建图目标为 10 Hz。

## 离线拟合与对照

需要 Python 3.10+、NumPy、OpenCV、SciPy、CUDA 版 PyTorch、Ninja、CUDA 编译工具和 gsplat 1.5.3。可在已有 PyTorch 环境创建隔离环境。首次导入可能需要几分钟编译 CUDA 扩展。

```bash
python -m venv --system-site-packages output/scene-env
source output/scene-env/bin/activate
python -m pip install gsplat==1.5.3 scipy ninja
export MAX_JOBS=3
python tools/reconstruction/benchmark.py "$scene" output/reconstruction-0103
```

本机 RTX 5060 使用 PyTorch 2.11 cu128 和 CUDA 12.6 编译器，运行前设置 `TORCH_CUDA_ARCH_LIST=9.0+PTX` 让驱动 JIT 编译。使用原生支持显卡架构的工具链时可省略此设置。

- `fit/scene.pt` 保存高斯参数和原始采集时刻。`fit/scene.ply` 是带一阶球谐、旋转、对数尺度和透明度参数的 3DGS PLY，建议使用高斯查看器。
- `fit/metrics.json` 比较同一离线模型初始化和训练后的留出效果。每十组留出一整组相机与扫描，初始化、增密和训练均不使用这些图像或点云。离线重建允许使用其他时刻的未来观测。
- `follow/view.mp4` 和 `side/view.mp4` 为原生 720p 基准。方位角为 180° 和 110°。对应的 `*-fused/view.mp4` 复用相同机位、时间戳与在线车辆层。每输入一组编码一帧，固定 10 FPS，缺帧处视频时长会压缩。
- `*-layers` 包含 gsplat 渲染的 BGRA PNG、毫米光轴深度 TIFF 和逐帧镜头 JSON。动态跟踪框内保留在线图像。静态区域用高置信度高斯填补空洞，深度相符时只对低频色差做有界修正。机位不同必须重新渲染图层。固定视角合成包含磁盘读写，不能用来测实时吞吐。
- `*-fused.json` 记录共同光流掩膜的灰度误差和路侧梯度。它们会受压缩、纹理和遮挡影响。若有同场景 NuRec 结果，传入 `--nurec DIR`。目录下需要 follow 和 side 两个子目录，各含 `view.mp4` 和 `cameras/0.json` 等实际渲染元数据。会核对帧数、相机、时间戳和分辨率。此入口只比较已有渲染，未集成 NuRec SDK。

只训练或复用现有模型可执行以下命令。

```bash
python tools/reconstruction/scene.py fit "$scene" output/fit-0103 --steps 3000 --budget 240000
python tools/reconstruction/benchmark.py "$scene" output/paired-0103 --model output/fit-0103/scene.pt
```

拟合对点云按体素采样，使用近邻平面法线初始化各向异性高斯。通过可微 RGB 和期望深度渲染，联合优化中心、方向、尺度、透明度和一阶球谐颜色。激光锚点约束法向漂移，训练中段沿切平面分裂高梯度高斯并裁掉低透明度高斯。天空、未观测背面和动态目标不在静态模型的可靠覆盖范围内。

## scene-0103 单次实测

180 组输入，采集跨度 19.40 秒，约 9.23 Hz。激光间隔中位数 100.09 ms，15 个间隔超过 150 ms。相机最大时间差 57.17 ms，未复用图像。训练 972 个视图，留出 108 个视图，3,000 步后得到 262,022 个高斯。

| 留出指标 | 初始化 | 优化后 |
|---|---:|---:|
| 激光有效像素 RGB PSNR | 17.97 dB | 21.71 dB |
| 透明度大于 0.7 的覆盖率 | 98.80% | 99.63% |
| 各自已覆盖区域深度 MAE | 1.67 m | 0.84 m |

PSNR 只统计 400×225 留出相机中 340,781 个未被运动框遮挡且有激光深度的像素。两次深度 MAE 覆盖集合略有不同。跟车和侧视缺少真实虚拟相机参考，采用配对诊断。

| V7 合成相对 V6 | 跟车 | 侧视 |
|---|---:|---:|
| 平均每帧参与补色的像素 | 62,672 | 86,437 |
| 路侧梯度变化 | +1.67% | +1.44% |
| 光流补偿灰度 MAE 变化 | +0.33% | +0.80% |

光流误差略有上升，边缘梯度也可能包含接缝。V7 仍为可选实验。在线回放单独开启跨帧平面拟合，180 组均有输出，建图 9.18 Hz、显示 25.71 Hz、错过 85 个显示周期，分发到首次写出 P95 为 285.77 ms，包含编码。未达到稳定 30 Hz，未测实车端到端延迟。
