# V9.5 车辆实例重建

V9.5 在 [V9.4 几何校正](geometry_v94.md) 之后单独拟合车辆。使用同一录制的相机、点云、位姿、动态框和 [实例类别](layered_v83.md)。拟合在离线环境中进行，运行时继续使用现有的 C++ 分层高斯渲染器。

## 复现

在仓库根目录，使用 [离线训练环境](quality_v71.md)，按本机路径设置输入模型和同一录制的 [远景文件](layered_v90.md)。每次拟合和回放使用新目录。

```bash
scene=data/replay/continuous/scene-0103
base=output/v94/fit/geometry.rvgs
out=output/v95-demo
model="$out/fit/vehicles.rvgs"

python tools/reconstruction/refine_vehicles.py "$scene" "$base" "$out/fit"
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" \
  "$out/validation.json" --scales 2 1 --actors --full-image --detail-frame 79
python tools/visualization/replay_reality.py "$scene" --native --fast \
  --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
  --environment output/v90/environment/environment.bin \
  --live-actors --incremental-map --perception --out "$out/online"
(cd build && ./driving_app --config "../$out/online/run.json" --interactive)
```

- `fit/vehicles.rvgs` 保留整个场景，只有车辆高斯的参数发生变化。原静态 PLY 可继续使用，动态车辆需通过 RVGS 和时间戳回放。
- `fit/comparison.png` 从左到右为相机原图、输入模型、V9.5。按留出视图中投影激光位置数量选取最多四辆不同的车，裁剪范围和位姿保持一致。
- `fit/metrics.json` 记录车辆在曝光时刻的结果。`validation.json` 的 `moving_*` 指标沿用扫描时刻，包含行人和两轮车。两组统计的采样区域不同。
- `online/view.mp4` 展示在线感知、跟踪和增量地图。交互回放会向配置指定的地图追加记录。

## 拟合方法

1. 读取 RVGS0002 车辆层并检查时间戳、类别和实例可见性。按相机曝光时间移动标注框内的回波，投影所有回波并取每个像素最近的表面。车辆至少有 6 个前景回波时才参与拟合。每第十帧留出，训练时同时排除重复的留出曝光。
2. 以可见车辆回波为中心裁剪 800×450 图像，保留附近的遮挡物。静态场景与所有可见实例一起进行深度排序和透明度合成。附加通道只累计目标车对像素的可见贡献。
3. 将图像监督扩展到车辆可见范围，覆盖部分激光回波稀疏的车窗和轮胎。对车身边缘、实测颜色和深度加权。在其他物体的前景回波处惩罚目标车的贡献，排除距离车辆回波两像素以内的模糊区域。
4. 仅更新当前车辆在自身坐标系中的高斯。默认两轮，固定高斯数量、排列、位姿和时钟。该步骤没有单独分割车窗或估计车轮旋转。

## scene-0103 实测

RTX 5060 8 GB，180 帧。12 辆车、879 个训练观测、99 个留出观测。更新 38,275 个车辆高斯，额外耗时 29.93 秒，含加载、拟合前评估和模型写出。PyTorch 分配显存峰值 502 MiB。已核对 835,000 个静态高斯、所有非车辆动态高斯、实例编号、类别和位姿表保持不变。

| 曝光时刻车辆指标 | V9.4 | V9.5 |
|---|---:|---:|
| 10,995 个实测位置 PSNR | 19.16 dB | 19.28 dB |
| 2,859 个图像边缘实测位置 PSNR | 17.99 dB | 18.24 dB |
| 实测深度 MAE | 35.66 cm | 35.53 cm |
| 车辆回波位置的平均车辆贡献 | 90.49% | 91.02% |
| 其他物体回波位置的平均车辆贡献 | 8.12% | 7.66% |

最后一项用于观察轮廓外溢，受激光稀疏性和框标注误差影响。该值不代表分割错误率。800×450 整图亮度 SSIM 从 0.64541 变为 0.64582。近距离车窗、反光和轮辐仍有模糊。采用了本场景的留出指标选择训练参数，跨场景效果还需独立验证。

C++ 使用 393,216 个静态高斯驻留预算，启用在线感知、实时跟踪和增量建图。三次文件回放均收到 180/180 帧占用。以下延迟为分发到首次写出，包含显示缓冲和编码。

| 回放 | 建图频率 | 渲染频率 | 错过显示周期 | 首次写出 P95 |
|---|---:|---:|---:|---:|
| 1 | 9.85 Hz | 29.78 Hz | 5 | 177.48 ms |
| 2 | 9.94 Hz | 30.06 Hz | 0 | 181.14 ms |
| 3 | 9.94 Hz | 29.95 Hz | 2 | 211.89 ms |
