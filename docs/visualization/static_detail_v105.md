# V10.5 静态场景细节实验

从 [V10.3](joint_v103.md) 导出的 `joint.rvgs` 和 `environment.bin` 开始。保留所有动态实例参与遮挡和合成，冻结它们的参数、轨迹以及远景颜色。此次实验不叠加 [V10.4 曝光校正](exposure_v104.md)，沿用既有运行配置和分页渲染器。仅适用于同一录制的离线拟合与实时回放。

## 如何复现

在仓库根目录使用 V10.3 的环境和已完成的 `output/v10/fit`、`output/v10/candidate`。下面以高处静态表面方案为例。输出目录需要是新路径。

```bash
scene=data/replay/continuous/scene-0103
out=output/v10
r=tools/reconstruction
d=output/v105/upper
python -m tools.reconstruction.static_detail $scene $out/fit/joint.rvgs $out/fit/environment.bin $d/fit --min-height 0.7 --rate 0.65 --split-budget 0 --epochs 3
python -m tools.reconstruction.compare_joint $scene $out/fit/joint.rvgs $out/fit/environment.bin $d/fit/detail.rvgs $out/fit/environment.bin $d/paired
python $r/vehicle_textures.py $scene $d/fit/detail.rvgs $d/cars --panels
python $r/static_textures.py $scene $d/fit/detail.rvgs $d/static
cmake --build build --target driving_app -j4
export OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
replay_v105() {
 local run=$1
 shift
 python tools/visualization/replay_reality.py $scene --native --fast --perception \
  --gaussian-scene $d/fit/detail.rvgs --gaussian-quality 79 --static-budget 393216 \
  --environment $out/fit/environment.bin --live-actors --incremental-map \
  --static-textures $d/static/surfaces.bin --vehicle-textures $d/cars/vehicles.bin \
  --out $d/$run "$@"
}
replay_v105 live --render-width 960
replay_v105 full
replay_v105 live2 --render-width 960
replay_v105 compact --render-width 800
replay_v105 matched --matched --dump-cameras
python tools/visualization/compare_scene_replay.py $out/candidate $d/matched $d/regions.json --labels V10.3 V10.5
python tools/visualization/compare_vehicle_replay.py $scene $out/candidate $d/matched $d/vehicles.json --labels V10.3 V10.5
(cd build && ./driving_app --config ../output/v105/upper/compact/run.json --interactive)
```

- `fit/detail.rvgs` 是完整的分层场景，`fit/scene.ply` 只包含静态 3DGS。两者均使用校正后的地图坐标。图集根据新模型重新计算可见性。
- `paired/000079-CAM_FRONT.png` 从上至下依次为照片、V10.3 和本次结果。评分使用原生高斯与远景合成，不包含 C++ 相机纹理和 HUD。上下半幅按第 225 行划分，包含多种物体。远处静态回波是相机空间深度至少 20 米的静态实测像素。
- 使用默认参数会训练全部静态层两轮，初始学习率倍率 0.4。推荐命令将高度门槛设为最近的激光雷达轨迹采样点上方 0.7 米，初始倍率为 0.65，训练三轮。高度比较前先把轨迹平移到静态地图的校正高度。该筛选按三维空间位置执行，不能等同于图像的上半幅。

## 可选几何实验

- `--split-budget 12000` 在第一轮后最多细分 12,000 个静态高斯。投影中心需通过深度、透明度与动态区域筛选。累计至少四次有效训练观测后，依据 5×5 邻域颜色残差、宽度和有效观测数排序。子高斯沿长轴分开，继承优化器状态。至少需要两轮训练。
- `--stereo-budget 40000` 在训练前用相同高度校正的多视角深度补点。要求另两个关键帧有一致深度，并排除行车走廊上方靠近车辆的可疑点。没有足够的几何支持时继续微调原场景。
- 两个开关默认均为零。对照实验每次都从原始 V10.3 文件重新开始。修改几何或行数后需重新生成图集。

## scene-0103 实测

972 张训练图，108 张留出图，800×450。V10.5 使用附加的实测像素均方误差与深度约束，位置、旋转、尺度和不透明度的更新倍率降至外观学习率倍率的 35%。动态回波周围和后视相机车身区域不参与静态颜色监督。

| 设置 | 静态高斯数 | 整图 PSNR | 亮度 SSIM | 上半幅 PSNR | 下半幅 PSNR | 远处静态回波 PSNR | 深度 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| V10.3 | 835,000 | 21.655 | 0.7426 | 23.003 | 20.628 | 23.350 | 63.08 cm |
| 两轮，细分 12,000 | 847,000 | 21.648 | 0.7429 | 23.087 | 20.570 | 23.521 | 62.77 cm |
| 两轮，保持原数量 | 835,000 | 21.672 | 0.7435 | 23.120 | 20.588 | 23.554 | 62.78 cm |
| 三轮，仅高处静态表面 | 835,000 | 21.723 | 0.7450 | 23.191 | 20.628 | 23.476 | 62.82 cm |

PSNR 单位为 dB。两轮的两组只改变细分预算，额外分裂未改善整图质量。早期试验使用另一组损失权重，补入 8,545 个立体点并细分 45,000 个高斯，整图仅 21.499 dB，深度 MAE 增至 68.08 cm。这一组无法单独衡量补点的贡献。

高处方案选中 440,637 行，其中 435,003 行实际更新。核对导出文件后，冻结区域、64,509 个动态高斯和姿态表逐字节不变。车辆实测位置 PSNR 基本持平。整图覆盖率从 90.41% 降至 90.34%，黑底 PSNR 从 13.319 降至 13.299 dB。远处建筑边缘仍有锯齿。三轮组同时调整了学习率、训练轮数和高度范围，无法单独归因于高度筛选。本轮用同一组留出图筛选方案，尚无独立场景的验证。

## 实时回放

GPU 静态驻留上限保持为 393,216。沿用现有 4,096 行分页和远处静态小高斯的低阶球谐渲染，实时占用和规划输入保持不变。固定按 10 Hz 分发，开启感知、在线增量地图与视频编码。下表统计独立渲染，另用关闭插值的 180 帧回放做同机位对比。

| RTX 5060 8 GB | 建图 Hz | 渲染 Hz | 错过周期 | 渲染 P95 | 分发至首次写出 P95 |
|---|---:|---:|---:|---:|---:|
| 800×450 | 9.93 | 29.98 | 2 | 18.6 ms | 205.36 ms |
| 960×540 第一次 | 9.84 | 28.98 | 19 | 24.9 ms | 256.81 ms |
| 960×540 第二次 | 9.90 | 29.58 | 8 | 21.4 ms | 215.47 ms |
| 1280×720 | 9.25 | 23.31 | 131 | 50.9 ms | 347.14 ms |

四次回放均收到 180/180 帧占用。800×450 最接近目标，仍错过两个渲染周期。这里的频率是加载离线场景后的回放吞吐，渲染频率包含插值。训练三轮耗时 141 秒，另需重新烘焙图集。

1280×720 同机位对比中，画面上方、路侧、路面、近车的 Sobel 边缘强度分别变化 +0.81%、+0.20%、+0.18%、−0.01%。对应的光流补偿误差分别增加 0.54%、0.19%、0.94%、0.12%。差异很小，视频包含动态跟踪、编码和 HUD。保留 V10.3 配置，V10.5 作为可选实验。
