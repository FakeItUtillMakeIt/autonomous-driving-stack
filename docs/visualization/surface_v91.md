# V9.1 从语义 RGB 地图重建静态高斯

使用同一段录制的 [V8.3 分层模型](layered_v83.md) 和 [V9.0 在线地图](layered_v90.md)。保留已有静态层，优先在原模型覆盖较稀疏的位置补充有颜色的静态激光点。程序剔除离已有中心不足 3.5 cm 的点，并要求 16 cm 内有训练扫描的静态观测支持。通过局部邻域拟合初始协方差，再用六路相机、静态掩膜、实测深度和图像梯度共同优化。所有参数文件放在独立目录，源地图和原有模型保持不变。

| 文件 | 用途 |
|---|---|
| `scene.ply` | 标准静态 3DGS，包含二阶球谐、对数尺度、旋转和不透明度参数。无观测的天空会露出查看器底色 |
| `display.ply` | 在同一静态模型外增加远景高斯，适合沿采集路线浏览。远景球面仅用于显示，不具备测距意义 |
| `surface.rvgs` | C++ 回放使用，包含原有动态实例和姿态表。可继续使用原来同一录制的远景文件 |

两个 PLY 均在首帧激光坐标系下，Z 轴向上。选择支持 3DGS 的查看器，普通点云模式无法呈现高斯外观。展示版需要足够大的远裁剪距离，本次预览使用 500 米。源地图的语义编号、反射强度与观测次数保留在 `semantic_rgb_surface.ply` 中。请勿将远景层用于占用或规划。

## 复现

使用 [V7.1 的训练环境](quality_v71.md)，在仓库根目录执行。下面假设已经按前两阶段文档在 `output/layered-0103` 中生成分层模型、远景文件和在线地图。

```bash
scene=data/replay/continuous/scene-0103
prev=output/layered-0103
base="$prev/rigid/vehicles.rvgs"
out="$prev/v91"

python tools/visualization/export_global_map.py "$prev/online/map.sqlite3" --output "$out/export"
python tools/reconstruction/refine_surface.py "$scene" "$base" \
  "$out/export/semantic_rgb_surface.ply" "$out/fit" --epochs 5 --static-budget 1500000
model="$out/fit/surface.rvgs"
python tools/reconstruction/surface_backdrop.py "$scene" "$model" "$out/fit/display.ply"
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" "$out/scores.json" \
  --scales 2 --detail-frame 79 --full-image
python tools/visualization/replay_reality.py "$scene" --native --fast \
  --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
  --environment "$prev/environment/environment.bin" --live-actors --incremental-map \
  --perception --out "$out/balanced"
```

训练预算限制模型中的静态高斯总数，回放预算限制同时驻留显存的静态高斯数量。增加静态高斯会改变动态实例的全局行号，旧的动作文件不兼容。需要关节运动时，请按 V9.0 文档使用新 RVGS 重新生成动作文件。

## scene-0103 实测

源地图含 1,211,985 个激光点。在原有 625,000 个静态高斯上新增 875,000 个，共优化 1,500,000 个静态高斯，保留 54,641 个动态高斯。RTX 5060 8 GB 上，972 个 800×450 训练视图，5 轮共 4,860 步，含数据准备和导出用时 162 秒。另行生成的展示版包含 284,061 个远景高斯，半径为 180 米。

比较使用同一组 108 个未参加本轮梯度更新的视图。初始化地图融合了全部 180 帧，包含这些视图的观测，因此数值属于同场景诊断。整图评估包含原动态实例和黑色未覆盖区域，不使用远景层、在线纹理或合成自车。

| 指标 | V9.0 所用的 V8.3 模型 | V9.1 |
|---|---:|---:|
| 静态激光位置 PSNR，dB | 24.15 | 24.54 |
| 静态边缘 PSNR，dB | 19.30 | 19.72 |
| 静态共同覆盖深度 MAE，cm | 69.23 | 70.24 |
| 整图亮度 SSIM | 0.6173 | 0.6291 |
| 整图覆盖率，透明度大于 0.7 | 87.67% | 88.18% |

静态细节有小幅改善，深度误差略有上升。楼顶和街道远处依然缺少实测几何，远景球面产生的模糊和视差误差在偏离原始轨迹时更明显。在线回放使用 393,216 个静态驻留预算时，单次测得 9.95 Hz 建图、30.08 Hz 显示和 184.60 ms 首次写出 P95。将驻留预算增至 786,432 后，一次完整回放测得 28.68 Hz 显示。这些数字只描述当前场景的回放表现，重建在回放前离线完成。
