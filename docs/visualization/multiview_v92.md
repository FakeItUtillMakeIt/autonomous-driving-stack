# V9.2 多视角补全建筑立面

这一版复用 [V8.3 分层模型](layered_v83.md) 的 62.5 万个静态高斯和原动态层，可以跳过 [V9.1 的全场增密](surface_v91.md)。六路相机分别利用车辆移动提供的视差估计深度，在首帧激光坐标系内合并结果。新增层只用于显示，原有占用地图、检测和规划流程保持不变。

## 复现

从仓库根目录使用 [离线训练环境](quality_v71.md)，准备同一录制的分层模型以及 [V9.0 远景文件](layered_v90.md)。为每次拟合和回放选择新目录。

```bash
scene=data/replay/continuous/scene-0103
prev=output/layered-0103
base="$prev/rigid/vehicles.rvgs"
out="$prev/v92"
model="$out/fit/multiview.rvgs"

python tools/reconstruction/multiview.py "$scene" "$base" "$out/fit"
python tools/reconstruction/surface_backdrop.py "$scene" "$model" "$out/fit/display.ply"
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" "$out/scores.json" \
  --scales 2 --full-image --detail-frame 79
python tools/visualization/replay_reality.py "$scene" --fast --native \
  --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
  --environment "$prev/environment/environment.bin" --live-actors --incremental-map \
  --perception --out "$out/live"
```

比较 V9.1 时，只将 `compare_quality.py` 的参考模型参数换成 V9.1 的 `surface.rvgs`。旧动作文件绑定旧高斯行号。需要行人关节形变时，按 V9.0 文档对新模型重新生成动作文件。

- `scene.ply` 为静态 3DGS，`display.ply` 另含远景球面。两份文件都使用 Z 轴向上的首帧激光坐标系，建议用支持球谐的高斯查看器。远景为视觉近似，不具备测距意义。
- `multiview.rvgs` 供 C++ 使用，包含原有动态实例。使用 `./driving_app --config ../output/layered-0103/v92/live/run.json --interactive` 可从 build 目录打开交互窗口。重复回放会向配置指定的地图追加记录。
- `stereo.npy` 为拟合前的补点，按列保存 XYZ、RGB、单像素对应的空间尺度和支持该深度的相邻关键帧数。`metrics.json` 记录耗时和高斯数量。

## 实现

1. 剔除每第十帧和重复的留出曝光，按扫描与曝光时刻屏蔽动态框。默认每路相机每 3 个训练曝光选一个关键帧，优先匹配前后约 1 米和 2.6 米基线的同路相机观测。
2. 在 400×225 图像的上方 122 行搜索 96 个逆深度平面，深度范围 6 到 70 米。结合亮度与局部对比度，用 5×5 邻域比较重投影误差。排除低置信度、重复纹理歧义和深度区间端点。
3. 利用其他关键帧独立估计的深度复检，只保留比相机位置高 1.5 至 40 米、原有静态不透明度低于 0.8 的区域。按 19 cm 体素去重，排除孤立点及与原高斯重复的中心。默认最多新增 21 万个高斯。
4. 用局部协方差初始化形状。拟合时把原静态高斯放入同一深度排序，仅更新新增高斯，默认 2 轮。`--interval`、`--budget` 和 `--epochs` 分别控制关键帧间隔、增量预算与优化轮数。

## scene-0103 对照

RTX 5060 8 GB，180 帧。耗时包括准备、拟合和基础模型导出，不含已有 V8.3 模型的训练、可选远景球面生成和评估。各版本各测一次。使用同一组 108 个 800×450 视图，V9.1 的初始地图融合过这些帧，仅用于同场景诊断。

| 指标 | V9.1 | V9.2 |
|---|---:|---:|
| 静态高斯 | 1,500,000 | 835,000 |
| 离线处理时间 | 162.09 秒 | 45.83 秒 |
| PyTorch 分配显存峰值 | 1,763 MiB | 856 MiB |
| 整图覆盖率，不透明度大于 0.7 | 88.18% | 92.13% |
| 整图 PSNR | 13.20 dB | 13.92 dB |
| 整图亮度 SSIM | 0.6291 | 0.6454 |
| 静态激光位置 PSNR | 24.54 dB | 24.14 dB |
| 静态共同覆盖深度 MAE | 70.25 cm | 70.76 cm |

整图指标来自带动态实例的原生高斯渲染，缺失区域为黑色。另将两份带远景的静态展示 PLY 按相机位姿渲染，远裁剪面为 500 米，屏蔽动态框后整幅图 PSNR 从 21.35 提高至 21.56 dB，画面上方 40% 从 20.45 提高至 21.07 dB。建筑上部补全更明显。楼顶边缘、路口远处仍有模糊和局部错误匹配，跟车镜头下差异较小。

C++ 使用 393,216 个静态高斯驻留预算，在线回放收到 180 帧占用，地图更新 9.94 Hz、显示 30.00 Hz、错过 1 个周期，分发至首次写出 P95 为 192.75 ms。深度估计和高斯拟合均为离线步骤。
