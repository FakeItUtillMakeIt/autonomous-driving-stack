# V8.0 静态高斯几何与纹理拟合

V8.0 改变离线场景文件。运行时沿用 [V7.9](quality_v79.md) 的渲染器和参数，`--gaussian-quality` 仍填 `79`。在同一段录制中可以直接切换新旧 RVGS。训练需要六路标定图像、激光扫描、位姿和运动实例标注。新场景需要先重建，在线感知、规划与控制不读取拟合后的静态高斯。

## 运行

在仓库根目录执行。准备 [V7.1 训练环境](quality_v71.md) 和 [V7.5 车辆拟合模型](quality_v77.md)，或换用同一录制的原始 V7.2 RVGS。每次使用新的输出目录。

```bash
scene=data/replay/continuous/scene-0103
base=output/v77/fit/vehicles.rvgs
run=output/static-0103

python tools/reconstruction/refine_static.py "$scene" "$base" "$run/fit" --epochs 2
model="$run/fit/static.rvgs"

cmake --build build --target driving_app -j4
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --gaussian-scene "$model" --gaussian-quality 79 --out "$run/demo"

(cd build && ./driving_app --config "../$run/demo/run.json" --interactive)
```

拟合器输出 `static.rvgs` 和 `metrics.json`。RVGS 含完整的静态、动态两层。训练前核对录制时间戳。默认每 10 帧保留 1 帧用于评估，训练时同时跳过与留出帧重复的相机曝光。使用其他划分时，训练和评估都需要设置相同的 `--holdout`，并核对基础模型的训练记录。RVGS 文件头没有记录划分信息。

## 拟合方法

- 移除运动框内的雷达点，屏蔽投影到图像的运动框。仅用训练视图中的静态回波拟合几何。以 5 cm 体素去重，给每个静态高斯找 16 个邻近回波，使用主成分分析估计平面。排除过远、近似线状、跨表面或拟合误差过大的邻域。
- 在 800×450 下可微渲染高斯颜色、期望深度和覆盖率。训练同时约束激光深度、点到平面的距离、相对原始位置的漂移、照片颜色和图像梯度。计算梯度时要求两个端点都在有效静态区域内，避免把运动框边界学成纹理。
- 只更新静态高斯的位置、协方差、透明度和球谐系数。禁止跨层写入，保留原文件的时间戳、实例索引、轨迹和动态高斯，不增加高斯数量。评估时从磁盘重新读取新旧模型，覆盖实际序列化过程。

## 按照相同机位验证

```bash
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" "$run/held.json" \
  --scales 2 1 --detail-frame 79

# 使用 V7.9 导出的 follow 和 side 目录，均需包含 cameras
python tools/reconstruction/compare_native.py "$scene" output/v79/paired "$model" \
  "$run/paired" --static-refit
```

第一条命令在留出的真实相机视角比较原始高斯，输出指标和 `held.png` 局部对照。第二条命令输出含自车、相机纹理融合等显示处理的 `comparison.mp4`。如需重新生成参考目录，按 [V7.9 逐帧回放步骤](quality_v79.md)把参考等级改为 79，模型选 `$base`。工具检查两种视角的相机参数和时间戳。

## scene-0103 实测

RTX 5060，训练 2 轮，含数据准备、拟合、导出及 800×450 留出评估共 61.17 秒。972 个训练视图、108 个留出视图。583,442 个静态高斯中有 129,870 个获得局部平面约束。静态中心平均移动 9.4 mm，P95 为 19.4 mm。导出后逐字节检查，54,641 个动态高斯的几何和颜色、所有实例编号、时间戳及位姿表均与输入一致。

| 静态观测指标 | 800×450，原模型 → V8.0 | 1600×900，原模型 → V8.0 |
|---|---:|---:|
| 实测像素数 | 341,753 | 342,238 |
| 颜色 PSNR ↑ | 23.53 → 24.09 dB | 23.41 → 23.92 dB |
| 照片边缘 PSNR ↑ | 18.38 → 19.16 dB | 17.49 → 18.17 dB |
| 共同可见位置深度 MAE ↓ | 74.97 → 70.34 cm | 73.81 → 69.32 cm |
| 实测位置覆盖率 | 99.906% → 99.904% | 99.898% → 99.890% |

指标限于移除运动区域后的激光投影像素。颜色误差包含覆盖不足的像素，深度比较仅使用两个模型覆盖率都超过 0.7 的像素。两种分辨率使用相同曝光，不能当作两个独立测试集。第 79 帧的真实照片与原始高斯对照中仍有路牌文字模糊、墙面细节缺失和远处空洞，动态车辆仍使用原模型。

同一场景用 V7.9 参数合成后，跟车及侧视的光流补偿灰度 MAE 分别下降 0.59% 和 1.43%，路侧 Sobel 梯度分别变化 +0.72% 和 −0.73%。变化小于原始模型测量结果所呈现的差异。实际按采集时钟输入 180 帧，平均 9.24 Hz，1280×720 录制输出 585 帧，显示 30.02 Hz，首次写出平均 170.49 ms、P95 为 180.35 ms。另一次 C++ 虚拟桌面交互回放为 30.03 Hz。两轮均未错过显示周期。
