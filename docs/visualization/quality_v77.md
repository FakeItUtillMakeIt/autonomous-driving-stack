# RealityView V7.4 至 V7.7

四个阶段在 [V7.3](refined_v73.md) 上逐级叠加。实时运行的是 C++/CUDA 绘制、六相机观测融合、感知和规划。它们使用同一段录制数据的 [RVGS 场景](native_v72.md)、位姿和实例轨迹。首次进入陌生路段时，仍需先重建场景才能使用这套显示模式。增强结果只送往可视化，不改变占用、跟踪或规划输入。

| 阶段 | 增加的处理 | 使用的模型 |
|---|---|---|
| 74 | 用高斯深度将建筑和路侧表面投回六相机。检查相机深度、投影视角、图像边缘和颜色差异，按置信度融合。保留 V7.3 的路面处理 | 原始 RVGS |
| 75 | 按实例独立优化车辆高斯。把插值后的车辆表面变换回采集位姿，在交通目标区域取纹理。多个实例混合的边缘保留原色 | 推荐使用车辆拟合后的 RVGS |
| 76 | 天空按方向采样，远景按地面距离补偿视差，检查近处遮挡并在相机边缘渐变融合。利用重叠区域的静态三维点估计各相机亮度增益 | 同上 |
| 77 | 按投影面积剔除微弱贡献，补偿亚像素高斯滤波带来的面积变化。在深度连续的邻域增强细节，限制颜色改变量。训练时可选车辆增密 | 同上 |

## 运行和切换

在仓库根目录执行。使用 full 构建、连续回放数据和 [V7.1 训练环境](quality_v71.md)。拟合读取 `offline_boxes.json`、`poses.csv`、相机图像及标定、激光点云和 RVGS 实例表。模型时间戳与采集时间戳必须匹配。每次拟合和回放均使用新的输出目录。

```bash
cmake --build build --target driving_app -j4
scene=data/replay/continuous/scene-0103
base=output/v72/scene.rvgs
python tools/reconstruction/refine_actors.py "$scene" "$base" output/v77/actors
model=output/v77/actors/vehicles.rvgs

python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --gaussian-scene "$model" --gaussian-quality 77 --out output/v77/demo

# 复用生成的配置打开交互窗口
(cd build && ./driving_app --config ../output/v77/demo/run.json --interactive)
```

可在回放命令中直接添加 `--interactive`。左键旋转，滚轮缩放，`F` 跟车，`T` 俯视，`V` 切换占用视图，`Esc` 退出。只想试用显示增强时，可以跳过车辆拟合并传入原始 RVGS。回放不会自动训练。

在 JSON 的 `map_vis.params` 中设置整数 `view3d_gaussian_quality` 为 73 至 77，要求 CUDA 高斯渲染、`view3d_gaussian_scene` 和 `distant` 背景。仅使用原有 `--gaussian-refine` 等价于 73。移除质量等级并关闭 `view3d_gaussian_refine` 可回到 V7.2。其他配置默认行为不变。

## 车辆拟合与验证

按框长宽至少 2.4 m 和 1.15 m 筛选车辆候选，依赖录制的实例编号。每个相机中至少有 6 个可见激光回波才纳入拟合或评估。使用 800×450 图像，裁切车辆区域并渲染包含遮挡物的场景，只更新目标实例参数。默认拟合 3 轮，每 10 帧留出一帧，同相机重复出现的留出图像也从拟合中排除。

在 `scene-0103` 上共使用 877 个训练和 99 个留出实例视图，覆盖 12 个训练实例，更新 38,285 个高斯。指标取自留出视图的 10,908 个车辆激光投影点。留出仅针对本次车辆拟合，基础场景可能已使用这些照片。指标不衡量整幅自由视角视频的保真度。

| 模型 | 颜色 PSNR ↑ | 深度 MAE ↓ | 新增高斯 |
|---|---:|---:|---:|
| 原始 RVGS | 17.89 dB | 35.12 cm | 0 |
| 车辆独立拟合 | 18.47 dB | 34.82 cm | 0 |
| 车辆独立拟合并增密 | 18.45 dB | 34.87 cm | 7,654 |

`refine_actors.py` 生成 `vehicles.rvgs` 和 `metrics.json`。添加 `--densify` 可在第一轮后按空间梯度和尺度分裂车辆高斯，每个实例最多增加 20%。本序列的两个指标均未进一步改善，默认关闭增密。

## 回放实测

RTX 5060，1280×720，180 帧观测，输入按原始时间戳播放，平均约 9.23 Hz。每次录制包含感知、规划和视频编码。取自 [V7.3](refined_v73.md) 的基线与本轮使用同一录制序列。首次写出是从输入分发到该观测首次写入视频的延迟，包含插值所需的显示缓冲，与规划耗时分别统计。

| 阶段 | 显示 Hz | 输出帧 | 错过显示周期 | 首次写出均值 / P95 |
|---|---:|---:|---:|---:|
| 73 | 30.00 | 585 | 0 | 164.30 / 173.01 ms |
| 74 | 30.02 | 585 | 0 | 169.57 / 178.44 ms |
| 75 | 30.02 | 585 | 0 | 170.35 / 178.84 ms |
| 76 首次 | 29.73 | 579 | 6 | 172.08 / 185.34 ms |
| 76 复测 | 30.02 | 585 | 0 | 169.73 / 177.46 ms |
| 77 | 30.02 | 585 | 0 | 170.36 / 179.47 ms |

V7.6 首次回放的第 17 帧原生渲染耗时 71.22 ms，只有 179 份观测出现独立的首次写出记录。复测恢复到 180 份。V7.7 的另一次 C++ 虚拟桌面交互测试处理完 180 帧，显示 29.81 Hz。所有数据来自同一路段，实际负载、场景规模和显卡会影响帧率。

## 逐帧画质对照

在同一机位和时间戳下生成 V7.3 与 V7.7 的左右对照。已有 V7.3 的 `follow`、`side` 两组回放及对应相机导出时，可直接使用其父目录作为参考。

```bash
ref=output/v77/reference
for view in follow side; do
  angle=180
  if [ "$view" = side ]; then angle=110; fi
  python tools/visualization/replay_reality.py "$scene" --fast --native --matched --capture-clock \
    --azimuth "$angle" --dump-cameras --gaussian-scene "$base" --gaussian-refine --out "$ref/$view"
done
python tools/reconstruction/compare_native.py "$scene" "$ref" "$model" output/v77/compare --quality 77
```

`comparison.mp4` 上下为跟车和侧视，左侧 V7.3，右侧 V7.7。固定 10 FPS 的对照逐帧匹配 180 次观测，不包含 30 Hz 显示时钟插值。用 `follow.json` 和 `side.json` 查看指标和掩码定义。

| 视角 | 路侧 Sobel 均值，73 → 77 | 光流补偿灰度 MAE，73 → 77 |
|---|---:|---:|
| 跟车 | 4.352 → 4.674（+7.39%） | 3.868 → 4.126（+6.68%） |
| 侧视 | 3.824 → 4.087（+6.86%） | 5.206 → 5.406（+3.84%） |

第 80 帧可以查看侧视建筑拱门和窗框。边缘对比度增强，光流补偿后的帧间误差也增大。该误差同时受锐化、运动和纹理跳变影响，尚不能认为时序稳定性有所改善。视角外的立面、遮挡区和稀疏路面仍会出现模糊或缺损。
