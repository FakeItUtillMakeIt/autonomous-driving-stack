# V8.1 至 V8.3 分层高斯场景

离线重建读取六路相机、激光扫描、外部位姿和 nuScenes 标注。生成的 RVGS 只进入 FreeView。实时回放时，FlashOCC、激光融合、PointPillars、实例跟踪、预测和规划继续读取各自的传感器与上游数据。叠加显示可用 `P` 切换，`V` 切换虚拟占用视图。场景内高斯实例沿录制轨迹运动，在线跟踪框有独立的 ID 和估计误差。

## 复现

在仓库根目录使用 [V7.1 训练环境](quality_v71.md) 和同一录制的 [V8.0 模型](static_v80.md)。选择新的输出目录。以下命令假定原始 nuScenes 数据位于 `~/dataset/nuscenes`，所有阶段沿用每 10 帧留出 1 帧的划分。旧模型缺少训练报告时，需从原始训练记录确认划分。

```bash
scene=data/replay/continuous/scene-0103
base=output/v80/fit/static.rvgs
out=output/layered-0103

# 已有连续回放时只补元数据。新数据省略 --layers-only
python tools/nuscenes/prepare_continuous.py --scene scene-0103 --layers-only
python tools/reconstruction/refine_static.py "$scene" "$base" "$out/balanced" \
  --static-budget 625000 --epochs 2
python tools/reconstruction/refine_actors.py "$scene" "$out/balanced/static.rvgs" \
  "$out/rigid" --layered --epochs 3
model="$out/rigid/vehicles.rvgs"

cmake --build build --target driving_app test_free_view -j4
python tools/visualization/replay_reality.py "$scene" --fast --native --perception \
  --gaussian-scene "$model" --gaussian-quality 79 --out "$out/live"
(cd build && ./driving_app --config "../$out/live/run.json" --interactive)
```

默认固定 10 Hz 分发录制输入，添加 `--capture-clock` 可按原始采集间隔播放。省略 `--perception` 可关闭占用叠加，推理链路保持运行。`--gaussian-quality 79` 控制显示端纹理增强。与 V8.0 相同，快速模式使用预建高斯和当前帧 RGB-D 上下文，未在线重新拟合整幅地图。

## 三个阶段

1. V8.1 在 `offline_layers.json` 保存类别、实例标识和雷达时间序列。旧版 `offline_boxes.json` 保持原格式，实例号加一对应 RVGS 编号。工具验证现有回放和标注一致后才补写元数据。相机曝光时刻按相邻扫描的平移和最短弧归一化四元数插值，排除目标缺失、大角度跳变及超过 250 ms 的间隔。车辆观测将实测回波从目标局部坐标变换到曝光时刻，静态训练屏蔽扫描和曝光两个时刻的动态框。
2. V8.2 在首轮拟合后剔除多次可见且透明度低的静态高斯，按照位置梯度、尺度和观测次数拆分高斯，同步调整平面约束和优化器状态。`--static-budget` 是静态层上限，需要覆盖原静态数量。省略后保留 V8.0 固定数量拟合。
3. V8.3 在固定背景下联合优化车辆局部高斯及六自由度位姿。轨迹修正使用间隔 400 ms 的控制点，单轴平移限制在 5.5 cm 内。按雷达时间写出完整刚体姿态，渲染时对中心、协方差和纹理重投影使用相同旋转。行人与两轮车已经独立分类，当前仍使用录制刚体运动。人体骨骼和非刚体形变尚未接入。

RVGS0002 沿用旧版文件头的四个小端 uint32 数量字段、高斯编号和时间戳布局。在编号后增加每个实例一个 uint8 类型，0 为背景、1 为车辆、2 为行人、3 为两轮车、4 为其他或保留槽。每帧每实例为 7 个 float32，顺序为 x、y、z、qw、qx、qy、qz。全零四元数标记缺席，背景固定为单位变换。几何和球谐布局保持不变。新版读取器也接受 RVGS0001。

## 对照和限制

```bash
python tools/reconstruction/compare_quality.py "$scene" "$base" "$model" "$out/held.json" \
  --scales 2 1 --detail-frame 79 --actors --full-image
ctest --test-dir build --output-on-failure
```

RTX 5060 8 GB，scene-0103，180 帧，108 个留出视图。静态层从 583,442 增至 625,000 个高斯，删除 794 个、拆分 42,352 个。动态层共 54,641 个高斯，其中 38,285 个车辆高斯参与优化。未启用额外的车辆拆分。车辆拟合的 99 个留出样本共 10,995 个实测位置，按曝光时刻评估，拟合前后 PSNR 为 18.91 和 19.23 dB。

| 800×450 留出指标 | V8.0 | V8.3 |
|---|---:|---:|
| 静态实测像素 PSNR，dB | 24.09 | 24.15 |
| 静态实测边缘 PSNR，dB | 19.16 | 19.30 |
| 静态共同覆盖深度 MAE，cm | 70.33 | 69.20 |
| 全部动态实测像素 PSNR，dB | 18.49 | 18.52 |
| 全部动态共同覆盖深度 MAE，cm | 59.41 | 59.56 |
| 整图 PSNR，dB | 13.045 | 13.046 |
| 整图亮度 SSIM | 0.6192 | 0.6173 |
| 整图覆盖率，透明度超过 0.7 | 87.53% | 87.67% |

稀疏指标和局部对照图沿用旧版扫描时刻。整图评估使用相机曝光时刻，包含缺失区域，不使用在线纹理补偿。局部改善有限，整图 SSIM 略降，车轮、行人、文字及天空仍需改进。调参使用了这段场景的留出结果，还需要独立场景验证。

| 1280×720 录制模式 | 上下文 Hz | 显示 Hz | 错过显示周期 | 分发到首次写出 P95 |
|---|---:|---:|---:|---:|
| V8.0 开启占用叠加 | 10.01 | 30.02 | 0 | 185.66 ms |
| V8.3 开启占用叠加 | 10.00 | 29.91 | 2 | 187.90 ms |
| V8.3 关闭占用叠加 | 10.01 | 30.03 | 0 | 181.58 ms |

V8.3 开启叠加时 180 帧均收到占用，分发到规划完成 P95 为 59.65 ms，最大 101.06 ms。首次写出另含显示缓冲和编码。各模式各运行一次，固定频率的文件回放不代表实车端到端时延。渲染插值不会提高感知更新频率。
