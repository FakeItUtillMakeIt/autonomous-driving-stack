# RealityView V7.3 实时高斯渲染增强

V7.3 复用 [V7.2 导出的 RVGS 场景](native_v72.md)，沿用 C++ 和 CUDA 渲染。当前需要对应路段的离线重建模型、录制时的标注实例位姿、位姿文件、同步六相机和激光数据。渲染时运行原有在线感知、深度估计和规划。场景模型无需重训，未使用扩散模型。未经重建的新场景仍使用原有在线管线。

## 运行

以下示例在仓库根目录执行，要求已经准备好 `full` 构建和 `scene-0103` 的连续数据。模型路径可替换为同一录制序列的其他 RVGS 文件。回放工具要求输出目录尚不存在。

```bash
cmake --build build --target driving_app -j4
scene=data/replay/continuous/scene-0103
model=output/v72/scene.rvgs
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --gaussian-scene "$model" --gaussian-refine --out output/v73/demo

# 也可以复用上一步生成的绝对路径配置，直接打开 C++ 交互窗口
(cd build && ./driving_app --config ../output/v73/demo/run.json --interactive)
```

首次运行也可直接在 Python 命令后加 `--interactive`。左键旋转，滚轮缩放，`F` 跟车，`T` 俯视，`V` 切换占用视图，`Esc` 退出。去掉 `--gaussian-refine` 并换用新输出目录即可复测 V7.2。

## 渲染和调度

- **路面细节**。沿用激光拟合的路面和六相机深度筛选，保留最多 36 帧的路面观测。CUDA 将显示射线变换到路面纹理空间，按双线性权重采样有效观测。相对深度差达到 5.5%、高斯覆盖不足或运动实例贡献过大时保留原画面。只更新显示颜色，保留高斯深度、透射率和感知输入。
- **运动实例**。世界背景保持固定。显示时刻落在两次采集之间时，按采集时间插值同一实例的平移和朝向。两端任一不可见、间隔超过 250 ms 或朝向突变时沿用选中帧。短暂缺帧时可使用录制模型中下一帧的实例位姿，最长跟随 85 ms 的相机外推。这个能力限于回放，不能用于预测实车运动。
- **实时调度**。开启 `view3d_gaussian_refine` 需要 `distant` 背景和 `view3d_gaussian_scene`。实时预设保留 4 帧，显示时钟延迟设为 190 ms，为插值留出时间。自车与场景并行绘制。`--fast` 同时启用 `native_context_only`，跳过未用于当前画面的在线高斯生成、实例纹理拟合和纹理图集更新。保留深度、相机投影、路面和自车光照。需要在线高斯地图导出时关闭该选项。

设计参考 [DriveStudio 的静态背景和运动实例组织](https://github.com/ziyc/drivestudio#readme)及 [DriveRender RealityView 逐时刻生成投影的流程](https://github.com/XUjiayi777/DriveRender/blob/main/realityview/streaming/reconstruction.py)。本项目利用现有传感器深度和可见性做颜色融合，两者均无需安装。

## 同场景验证

本机 RTX 5060，1280×720，`scene-0103`，638,083 个高斯。按采集时钟播放 180 次观测，输入平均 9.23 Hz。录制数据包含在线感知、规划和视频编码。以下为同一构建的实测，机器负载会影响结果。

| 录制模式 | 输出帧数 | 显示 Hz | 错过显示周期 | 首次写出均值 / P95 |
|---|---:|---:|---:|---:|
| V7.2 | 565 | 29.01 | 20 | 152.77 / 205.52 ms |
| V7.3 第一次 | 585 | 30.00 | 0 | 164.30 / 173.01 ms |
| V7.3 第二次 | 585 | 30.02 | 0 | 166.53 / 175.14 ms |

首次写出统计每份观测从分发到首次写入视频的时间。增加显示缓冲提高了均值，降低了本次测试的 P95。这个指标不代表规划耗时。另一次虚拟桌面交互测试处理了全部 180 帧，显示 29.70 Hz。

已有 V7.2 的 `follow` 和 `side` 逐帧视频及相机导出时，可使用下面的命令对齐机位、时间戳和模型路径，再生成左右对照视频与两份指标。左侧 V7.2，右侧 V7.3。逐帧对照固定 10 FPS，不包含显示帧间的运动插值。

```bash
python tools/reconstruction/compare_native.py "$scene" output/v72/final "$model" \
  output/v73/compare --refine
```

第 80 帧可观察右侧公交车道文字和侧视双黄线。跟车和侧视的光流补偿灰度 MAE 分别降低 2.96% 和 6.19%，路侧 Sobel 梯度也分别下降 4.22% 和 2.03%。平滑会影响这两项指标，无法据此断言所有区域都更清晰。远景接缝、建筑立面模糊、局部路面缺口和历史纹理偏移仍可能出现。
