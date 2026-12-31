# V10.6 六路相机与静态地图配准

这是 [V10.5 静态细节微调](static_detail_v105.md) 的可选离线实验。只更改重建训练图和静态图集使用的投影。原始录制、车辆轨迹、C++ 实时相机标定、占用和规划输入保持不变。默认回放不加载修正文件。

## 方法和限制

1. 原始投影矩阵已经用激光扫描和相机曝光各自的自车位姿补偿运动。scene-0103 的曝光相对扫描时间约为 −50 至 +57 ms。V10.6 保留原始时间戳，在曝光时刻对齐静态地图高度，用相邻曝光的真实间隔估计局部相机运动。
2. 只用训练曝光。将 V10.3 静态高斯投影成 800×450 图像，在透明度高、深度连续的区域选角点。用双向金字塔光流匹配到相机照片，丢弃动态回波邻域、车身和不可靠的匹配。另将锚点投到同一相机的相邻训练图，在深度一致时跟踪，增加跨视角约束。
3. 逐相机求解共享刚体修正、受约束的时间残差和逐曝光位姿残差。使用六轮迭代重加权最小二乘，对相邻残差施加时间平滑。间隔大于 300 ms 时断开时序约束。时间项限幅 ±2 ms，最终相机局部修正限幅 5 cm 和 0.006 rad。沿运动方向的外参、地图误差和时间项可能相互补偿，无法据此推断硬件时钟偏差。
4. `registration.json` 按相机名称和曝光时间索引，六维量依次为相机局部平移（米）与旋转向量（弧度），左乘原世界到相机变换。加载时校验相机顺序、时钟、原始投影、位姿、高度和留出间隔。静态颜色、掩码和激光监督使用同一投影，留出图重建评分始终使用原始机位。
5. 留出特征误差衡量渲染角点与匹配照片位置的差异，受静态地图和光流选择影响。它与整图 PSNR、真实物理标定精度是不同的指标。动态物体仍用原位姿，训练阶段不更新车辆模型。

## 复现

使用 [V10.3 训练环境和模型](joint_v103.md)，对照为 V10.5 的 `upper` 方案。两组都从同一 V10.3 起点训练三轮，保持静态高斯 835,000 行、高度门槛 0.7 米和初始学习率倍率 0.65。每次重跑使用新的输出目录。

```bash
scene=data/replay/continuous/scene-0103
out=output/v10
prev=output/v105/upper
r=tools/reconstruction
d=output/v106
python -m tools.reconstruction.registration $scene $out/fit/joint.rvgs $d/registration --ablate
python -m tools.reconstruction.static_detail $scene $out/fit/joint.rvgs $out/fit/environment.bin $d/fit --min-height 0.7 --rate 0.65 --split-budget 0 --epochs 3 --registration $d/registration/registration.json
python -m tools.reconstruction.compare_joint $scene $prev/fit/detail.rvgs $out/fit/environment.bin $d/fit/detail.rvgs $out/fit/environment.bin $d/paired
python $r/vehicle_textures.py $scene $d/fit/detail.rvgs $d/cars --panels
python $r/static_textures.py $scene $d/fit/detail.rvgs $d/static --registration $d/registration/registration.json
cmake --build build --target driving_app -j4
export OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
replay_v106() {
 local run=$1
 shift
 python tools/visualization/replay_reality.py $scene --native --fast --perception \
  --gaussian-scene $d/fit/detail.rvgs --gaussian-quality 79 --static-budget 393216 \
  --environment $out/fit/environment.bin --live-actors --incremental-map \
  --static-textures $d/static/surfaces.bin --vehicle-textures $d/cars/vehicles.bin \
  --out $d/$run "$@"
}
replay_v106 compact --render-width 800
replay_v106 full
replay_v106 live --render-width 960
replay_v106 matched --matched --dump-cameras
python tools/visualization/compare_scene_replay.py $prev/matched $d/matched $d/regions.json --labels V10.5 V10.6
python tools/visualization/compare_vehicle_replay.py $scene $prev/matched $d/matched $d/vehicles.json --labels V10.5 V10.6
(cd build && ./driving_app --config ../output/v106/compact/run.json --interactive)
```

`--ablate` 会再拟合两组配准对照，不改变导出的修正。省略训练和图集命令中的 `--registration` 即可复现原始投影流程。训练输出 `fit/detail.rvgs` 与 `fit/scene.ply` 分别包含完整分层模型和静态高斯。图集需与对应模型配套使用。对照图 `paired/000079-CAM_FRONT.png` 从上至下为照片、V10.5 和 V10.6。

## scene-0103 结果

训练 972 张照片，留出 108 张。训练匹配共 287,285 条，含 129,613 条跨帧约束。RTX 5060 8 GB 上配准与留出匹配用时约 50 秒，未计入额外对照求解。最大平移 3.27 cm，最大旋转 0.177°。随后静态微调约 86 秒，未计图集制作。

| 留出 16,656 个匹配点 | 中位误差（像素） | P90（像素） |
|---|---:|---:|
| 原始投影 | 0.9560 | 2.9842 |
| 关闭时间残差 | 0.8276 | 2.5193 |
| 关闭跨帧约束 | 0.8265 | 2.5337 |
| 完整配准 | 0.8269 | 2.5171 |

完整配准的六路中位误差均降低。时间残差的边际收益很小，跨帧约束略微改善 P90。

| 原机位留出图 | V10.5 | V10.6 |
|---|---:|---:|
| 整图 PSNR | 21.7235 dB | 21.7144 dB |
| 上半幅 PSNR | 23.1912 dB | 23.1662 dB |
| 整图亮度 SSIM | 0.74505 | 0.74427 |
| 实测深度 MAE | 62.82 cm | 62.81 cm |
| 高斯覆盖率 | 90.34% | 90.34% |

这次实验改善了局部几何对应关系，留出整图分数略降。单段录制尚不足以支持更改全局标定或替换默认模型。

## C++ 回放结果

按 10 Hz 分发，保留增量建图、感知、393,216 行静态驻留预算和视频编码。前四次回放期间观察到多个并发编译进程，后两次在编译负载降低后连续回放两版资产。各次均收到 180/180 帧占用。960×540 的首次写出覆盖 179/180 帧，其余均为 180/180。

| 场景与分辨率 | 建图 Hz | 渲染 Hz | 渲染 P95 | 错过周期 |
|---|---:|---:|---:|---:|
| V10.6，800×450 第一次 | 8.67 | 23.69 | 39.3 ms | 132 |
| V10.6，1280×720 | 8.48 | 19.37 | 60.4 ms | 225 |
| V10.6，960×540 | 9.11 | 24.89 | 47.0 ms | 101 |
| V10.6，800×450 第二次 | 9.13 | 25.30 | 38.4 ms | 94 |
| V10.5，800×450 连续对照 | 9.90 | 29.75 | 18.8 ms | 6 |
| V10.6，800×450 连续对照 | 9.79 | 29.16 | 21.2 ms | 16 |

连续对照中 V10.6 从输入分发到首次写出的 P95 为 241.24 ms。渲染频率包含插值。在当前负载下无法保证稳定 10 Hz 建图、30 Hz 渲染，也无法仅凭一组连续回放把帧率差异归因于资产。

另用关闭插值的 180 帧同机位视频对比 V10.5。画面上方、路侧、路面和近车的边缘强度分别变化 +1.58%、−0.33%、−1.26%、−0.06%，对应的光流补偿误差分别变化 +1.33%、−0.01%、−1.13%、+0.44%。道路区域更平稳，但上方区域出现更多帧间变化。
