# V10.4 六路相机曝光与远景时序稳定

V10.4 是 [V10.3 联合重建](joint_v103.md) 的可选后处理。沿用同一录制的 RVGS v3、车辆与静态图集，只替换 `--environment`。本次保留原有配置。训练可访问后续观测，曝光表只适用于对应录制，实时指标衡量加载已拟合资产后的回放。

## 复现

在仓库根目录、V10.3 的 Python 环境中运行。需要 SciPy、CUDA 版 PyTorch 和 gsplat，以及 V10.3 文档中的 `fit`、`after` 和 `candidate` 目录。各输出目录使用新路径。

```bash
scene=data/replay/continuous/scene-0103
out=output/v10
d=output/v104
python -m tools.reconstruction.harmonize $scene $out/fit/joint.rvgs $out/fit/environment.bin $d/fit
python -m tools.reconstruction.compare_joint $scene $out/fit/joint.rvgs $out/fit/environment.bin $out/fit/joint.rvgs $d/fit/environment.bin $d/paired
cmake --build build --target driving_app -j4
export OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
replay_v104() {
 local run=$1
 shift
 python tools/visualization/replay_reality.py $scene --native --fast --perception \
  --gaussian-scene $out/fit/joint.rvgs --gaussian-quality 79 --static-budget 393216 \
  --environment $d/fit/environment.bin --live-actors --incremental-map \
  --static-textures $out/after/static/surfaces.bin --vehicle-textures $out/after/cars/vehicles.bin \
  --out $d/$run "$@"
}
replay_v104 live --render-width 960
replay_v104 detail --matched --dump-cameras
python tools/visualization/compare_scene_replay.py $out/candidate $d/detail $d/regions_detail.json --labels V10.3 V10.4
python tools/visualization/compare_vehicle_replay.py $scene $out/candidate $d/detail $d/vehicles_detail.json --labels V10.3 V10.4
(cd build && ./driving_app --config ../output/v104/live/run.json --interactive)
```

- `harmonize` 在相邻视角寻找静态激光点的对应区域，排除深度不符、饱和和动态目标附近的样本。在对数空间求解六路 RGB 增益。同一相机的相邻扫描间隔超过 300 ms 时断开平滑约束。留出帧只根据时间邻居和单位增益先验得到校正值。
- 默认用 12 轮优化微调远景颜色，固定前景、几何和置信度。对原始颜色差异大的方向放松跨帧约束。`--epochs 0` 跳过远景拟合，仍会生成逐帧增益并启用相应的回放逻辑。
- `RVENV002` 在扫描时间戳后保存形状为帧数 × 6 × 3 的小端 float32 增益，按相机清单顺序和 RGB 通道排列。保留相邻的 `metrics.json` 以便回放工具核对顺序。C++ 检查时间戳、尺寸和增益范围，直接加载配置时须确保相机顺序与拟合时一致。
- 原生渲染器使用该表时跳过旧的逐帧亮度估计。质量级别 78 及以上启用时序处理时，静态表面按深度重投影，透射率高且没有深度的远景只按旋转对齐。遮挡、视角跳变或颜色突变会限制历史贡献。时序深度标记只写入显示历史，不写入占用或规划。换回 `$out/fit/environment.bin` 可恢复 V10.3 的固定增益和原时序逻辑。

## scene-0103 实测

在 RTX 5060 8 GB 上，972 张训练图产生 1,858 条匹配约束，远景拟合采样 8,961,764 条射线。拟合和重叠区评分合计 51.03 秒，PyTorch 分配峰值 955 MiB。

| 留出指标 | V10.3 | V10.4 |
|---|---:|---:|
| 103 对相机重叠区域的平均绝对对数 RGB 差 | 0.31875 | 0.18033 |
| 108 张 800×450 图像的整图 PSNR | 21.655 dB | 21.636 dB |
| 整图亮度 SSIM | 0.74260 | 0.74199 |
| 黑底高斯 PSNR | 13.319 dB | 13.319 dB |

重叠区域统计匹配点的通道对数差中位数，比较两份增益表，未计入旧版 C++ 的逐帧亮度估计。这个误差下降 43.4%。整图评分使用高斯与远景合成，不含 C++ 在线相机纹理和时序处理。整图分数略降。查看 `paired/000079-CAM_FRONT.png` 可依次对照原图、V10.3 和 V10.4。

1280×720 同机位回放共 180 帧，关闭插值并核对机位和时间戳。下表为相对 V10.3 的变化。光流补偿误差越低表示对齐后的帧间变化越小，边缘强度降低可能意味着细节损失。两者都受编码、运动和叠加内容影响。

| 采样区域 | 光流补偿误差 | Sobel 边缘强度 |
|---|---:|---:|
| 画面上方 | −2.64% | −1.82% |
| 路侧 | −0.14% | −0.46% |
| 路面 | −0.45% | −1.43% |
| 近车，100 对 | +0.14% | +0.02% |

实时回放按 10 Hz 分发，开启感知、增量地图、渲染插值和视频编码。三次均收到 180/180 帧占用。

| 分辨率 | 建图 Hz | 渲染 Hz | 错过周期 | 渲染 P95 | 分发至首次写出 P95 |
|---|---:|---:|---:|---:|---:|
| 960×540 第一次 | 9.91 | 29.90 | 3 | 19.2 ms | 208.95 ms |
| 960×540 第二次 | 9.92 | 29.64 | 8 | 21.1 ms | 216.74 ms |
| 1280×720 | 9.58 | 27.34 | 50 | 39.7 ms | 304.62 ms |

建议本机以 960×540 预览。720p 在本次测试中未稳定达到 30 Hz。单场景结果无法说明其他录制的画质和性能。
