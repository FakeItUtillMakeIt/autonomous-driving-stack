# V9.3 历史纹理补偿

建议保留 [V9.2](multiview_v92.md) 作为基线。在线补偿和离线颜色拟合可独立使用，都保持高斯数量、几何、透明度和动态层不变。两者只影响显示，感知和规划仍使用原有输入。

## 在现有模型上回放

从仓库根目录执行。使用同一录制的 V9.2 模型和 [V9.0 远景](layered_v90.md)，按本机实际路径设置变量，每次回放使用新目录。

```bash
cmake --build build --target driving_app -j5
scene=data/replay/continuous/scene-0103
base=output/v92/fit/multiview.rvgs
env_file=output/v90/environment/environment.bin
out=output/v93-demo

python tools/visualization/replay_reality.py "$scene" --native --fast \
  --gaussian-scene "$base" --gaussian-quality 79 --environment "$env_file" \
  --texture-history --static-budget 393216 --live-actors --incremental-map \
  --perception --out "$out/online"

(cd build && ./driving_app --config "../$out/online/run.json" --interactive)
```

配置中的 `view3d_texture_history` 默认为 `false`，需要原生高斯渲染质量 79。去掉命令中的 `--texture-history` 并更换输出目录即可跑基线。交互回放会在指定地图中追加记录。

渲染器在 GPU 端缓存最多 12 组六路观测，按 384 MiB 的图像和深度网格预算估算可保留的组数，至少保留当前观测。相机移动超过 0.85 米时更新关键帧。历史候选距虚拟相机不超过 6 米，时差不超过 3.5 秒，每次最多取三个镜头。回退、地图重置、位姿来源变化、输入尺寸变化或时间间隔超过 250 ms 时清空缓存。

只对高覆盖率的静态像素进行重投影。通过深度邻域、表面类别、视角和颜色一致性检查后，从历史图像的中心与周边采样局部对比度，限制增强量。遮挡边缘、动态目标和缺失表面不会因此得到完整重建。

## 可选的离线颜色拟合

使用 [离线训练环境](quality_v71.md)。在 400×225 上估计每个训练视图的小幅位姿修正，用另外一组图像块检查误差。修正仅用于拟合。读取 1600×900 原图，在动态框、深度突变和激光深度不一致区域以外优化静态颜色和球谐系数。留出每第十帧并排除重复的留出曝光。

```bash
python tools/reconstruction/refine_texture.py "$scene" "$base" "$out/fit"
python tools/reconstruction/compare_quality.py "$scene" "$base" "$out/fit/texture.rvgs" \
  "$out/scores.json" --scales 2 1 --full-image --detail-frame 79
```

`texture.rvgs` 可直接传给 `--gaussian-scene`。`scene.ply` 只包含静态 3DGS，在线历史纹理不会写入 PLY。`corrections.npy` 按训练曝光顺序保存三个平移分量（米）和三个旋转向量分量（弧度）。

## scene-0103 实测

RTX 5060 8 GB，180 帧，835,000 个静态高斯。在线回放使用 393,216 个静态高斯驻留预算，启用实时感知和增量建图。两次独立运行的调度有波动，不能据此推断补偿加快了渲染。

| 在线回放 | V9.2 | V9.2 加历史纹理 |
|---|---:|---:|
| 占用帧数 | 180/180 | 180/180 |
| 建图频率 | 9.94 Hz | 9.95 Hz |
| 渲染频率 | 30.00 Hz | 30.01 Hz |
| 错过显示周期 | 1 | 1 |
| 分发至首次写出 P95 | 192.75 ms | 185.62 ms |

另用 `--matched --capture-clock --dump-cameras` 代替在线运行中的驻留预算、在线实例、增量建图和感知选项，核对 180 个相机位姿。对 1280×720、10 FPS 的两段视频运行 `tools/visualization/compare_reality.py`，路侧 Sobel 梯度均值由 4.759 变为 4.817（+1.21%），光流补偿后灰度 MAE 由 3.938 变为 3.963（+0.64%）。增强边缘也可能放大噪声，两项均无法直接衡量照片真实感。

离线拟合单独耗时 49.46 秒，PyTorch 分配显存峰值 950 MiB，972 个训练视图中 850 个接受了小幅位姿修正。108 个留出视图仅评估模型，不含在线补偿。

| 1600×900 指标 | V9.2 | 离线拟合一轮 |
|---|---:|---:|
| 静态激光位置 PSNR | 23.964 dB | 23.979 dB |
| 边缘位置 PSNR | 18.312 dB | 18.256 dB |
| 整图亮度 SSIM | 0.69853 | 0.69901 |
| 整图 PSNR | 13.893 dB | 13.888 dB |

本场景中离线拟合的收益有限，常规回放可跳过。墙体、树冠和车辆轮廓仍有模糊，优先检查这些区域的几何和遮挡质量。
