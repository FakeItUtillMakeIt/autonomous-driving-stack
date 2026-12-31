# V9.4 多视角几何校正

使用 [V9.2 分层模型](multiview_v92.md) 作为起点，结合激光多帧观测和图像重投影，离线调整静态层的位置、形状、透明度和颜色。保留原实例编号、动态高斯、位姿和时钟。输出用于可视化，在线占用、跟踪和规划的输入保持不变。无需进行 V9.3 颜色拟合。

## 复现

在仓库根目录，使用 [离线训练环境](quality_v71.md)。按本机路径设置同一录制的模型和 [远景文件](layered_v90.md)，为每次实验选新目录。默认留出间隔为 10，与输入模型的训练划分保持一致。

```bash
scene=data/replay/continuous/scene-0103
base=output/v92/fit/multiview.rvgs
out=output/v94-demo
model="$out/fit/geometry.rvgs"

python tools/reconstruction/refine_geometry.py "$scene" "$base" "$out/fit"
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" \
  "$out/validation.json" --scales 2 1 --full-image --actors --detail-frame 79
python tools/reconstruction/surface_backdrop.py "$scene" "$model" "$out/fit/display.ply"

python tools/visualization/replay_reality.py "$scene" --native --fast \
  --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
  --environment output/v90/environment/environment.bin \
  --live-actors --incremental-map --perception --out "$out/online"
(cd build && ./driving_app --config "../$out/online/run.json" --interactive)
```

- `geometry.rvgs` 供 C++ 回放使用，含动态实例。交互回放会向配置对应的地图追加记录。
- `scene.ply` 为静态 3DGS，`display.ply` 另含远景球面。使用支持球谐的查看器，展示版的远裁剪面建议设为 500 米。球面仅模拟远景。
- `metrics.json` 记录拟合耗时和有效深度样本数量。`validation.png` 从左至右为参考相机、V9.2、V9.4，同一行使用相同位姿和裁剪范围。

## 几何约束

1. 留出每第十帧及对应的重复曝光。训练图像按扫描和曝光时刻的动态框遮挡，邻帧点云在自身的扫描时刻剔除动态框。
2. 根据相机名称、时间和车辆位置，在当前帧前后各取最多三帧训练扫描。间隔上限为 5 帧、550 毫秒、4.5 米。把点云投到当前图像，每帧每像素只保留最近回波。
3. 优先保留当前帧实测深度。缺少回波时，在投影像素上取邻帧候选，要求至少两帧在 3×3 邻域内支持该表面，并排除有更近前景的区域。允许深度差为 0.12 米加深度的 1.3%。
4. 同一相机前后各选最多一次曝光，车辆位移在 0.35 至 2.5 米之间。用渲染深度把当前像素投回邻帧，对可见、静态、高覆盖像素计算灰度差。通过深度传递梯度，抑制遮挡和大亮度差。
5. 在 800×450 上联合优化深度、颜色和图像梯度。加强实测位置及高对比度边缘的颜色约束。每轮只更新有梯度的静态高斯，默认一轮。

## scene-0103 实测

RTX 5060 8 GB，180 帧。162 帧训练扫描、972 个训练视图、1,932 对有方向的相邻曝光。每轮有 3,044,101 个原始深度像素，另获 7,606,594 个通过跨帧检验的深度像素。多个视图可观察同一位置，计数按视图累计。835,000 个静态高斯中 818,588 个参与更新。额外离线处理 43.05 秒，PyTorch 分配显存峰值 1,058 MiB，不含基线训练、远景导出和评估。

在 108 个留出视图上比较。深度统计仅使用两个模型都覆盖的激光位置，边缘按原始相机图像的灰度梯度划分。该场景也用于调整损失权重，结果仅代表本次录制。

| 指标 | V9.2 | V9.4 |
|---|---:|---:|
| 800×450 静态深度 MAE | 70.78 cm | 66.78 cm |
| 800×450 静态边缘深度 MAE | 137.32 cm | 131.73 cm |
| 800×450 静态深度误差超过 1 米的比例 | 11.41% | 10.91% |
| 800×450 静态激光位置 PSNR | 24.136 dB | 24.176 dB |
| 800×450 静态边缘 PSNR | 19.304 dB | 19.380 dB |
| 800×450 动态激光位置 PSNR | 18.520 dB | 18.461 dB |
| 800×450 整图亮度 SSIM | 0.64543 | 0.64541 |
| 1600×900 静态深度 MAE | 69.73 cm | 65.78 cm |

带远景的静态 PLY 在 800×450 下屏蔽动态框后，画面上方 40% 的 PSNR 从 21.07 提高到 21.21 dB。动态实例本身未改动，但背景的遮挡和透明度会影响合成结果。车辆边缘、树冠与远处建筑仍有模糊。

C++ 使用 393,216 个静态高斯驻留预算，关闭 V9.3 历史纹理。在线回放收到 180/180 帧占用，建图 9.95 Hz，渲染 30.07 Hz，错过 0 个显示周期，分发至首次写出 P95 为 184.20 ms。另用相同的 180 组跟车位姿逐帧比较，路侧梯度均值提高 0.53%，光流补偿后帧间误差增加 0.92%。几何指标改善比跟车画面的变化更明显。
