# V10.0 至 V10.3 联合重建实验

这条实验路径从已对齐的 RVGS v3 文件和同一录制的 RVENV001 远景开始，在离线训练时使用六路相机、激光、位姿和标注。在线 FreeView 直接加载导出的资产。占用、跟踪和规划保持各自的数据来源。训练可以访问回放时刻之后采集的观测，结果只适用于同一段录制。

## 各阶段

| 命令 | 作用 |
|---|---|
| `compare_joint` | V10.0 统一评估导出的场景，单列训练曝光和留出曝光 |
| `joint --stage 101` | V10.1 全图 L1、局部亮度 SSIM、激光深度与不透明度约束，更新静态高斯和有观测支持的远景颜色。保留冻结的动态实例参与深度排序 |
| `joint --stage 102` | V10.2 同时更新车辆局部高斯和每 400 ms 一个控制点的位姿修正。对运动回波邻域加权，给相邻控制点添加平滑约束 |
| `joint --stage 103` | V10.3 在前 80% 步数内周期性移除低透明度静态高斯，根据宽度、位置梯度与有效更新次数选择分裂对象。保留未剪枝行的 Adam 状态 |

三个训练开关逐项包含前一阶段的功能。做消融时使用相同的输入模型分别启动。默认静态容量取输入行数，`--static-budget` 可以指定更高上限。该值与运行时的 GPU 静态驻留预算相互独立。天空沿用局部方向图的置信度，未观测的方向无法靠颜色优化补齐。相机标定、曝光增益、行人和骑行者在本轮固定。

## 复现短程对照

使用 [V7.1 训练环境](quality_v71.md)，在仓库根目录运行。需要 CUDA 版 PyTorch、gsplat 1.5.3、支持当前 GPU 架构的 CUDA 工具链，以及 [连续输入](neural_scene.md) 和 `offline_layers.json`。本轮使用 CUDA 12.8 编译 gsplat。输出路径应取新目录。

已有同一划分的 v3 模型和远景时，可跳过下列准备命令。这里将初始训练缩短为 3,000 步，将静态对齐拟合缩短为 5 轮，独立设置重建后的静态行数。它复用了 V9.7 的算法，不能代表历史完整版的分数。

```bash
scene=data/replay/continuous/scene-0103
out=output/v10
r=tools/reconstruction
python $r/prepare_v71.py $scene $out/cache --root ~/dataset/nuscenes
python $r/quality.py $out/cache $out/initial --steps 3000 --budget 500000
python $r/export_native.py $out/initial/step-3000.pt $out/initial/base.rvgs
python $r/refine_actors.py $scene $out/initial/base.rvgs $out/rigid --layered --epochs 3 --densify
python $r/refine_vehicles.py $scene $out/rigid/vehicles.rvgs $out/cars
python $r/align_static.py $scene $out/cars/vehicles.rvgs $out/aligned --static-budget 835000 --epochs 5
python $r/environment.py $scene $out/aligned/aligned.rvgs $out/env
```

对照模型取 `aligned/aligned.rvgs` 和 `env/environment.bin`。目录中的 `metrics.json` 用于核对留出间隔。基线和候选须使用相同的相机、时钟、实例表与留出划分。对于没有划分记录的旧 RVGS，请先核查训练数据来源。

```bash
python -m tools.reconstruction.joint $scene $out/aligned/aligned.rvgs $out/env/environment.bin $out/fit --steps 3000 --interval 500 --stage 103
python -m tools.reconstruction.compare_joint $scene $out/aligned/aligned.rvgs $out/env/environment.bin $out/fit/joint.rvgs $out/fit/environment.bin $out/paired --train
```

- `fit/joint.rvgs` 包含静态和实例高斯、静态高度修正、逐帧刚体姿态。与 `fit/environment.bin` 一起使用。
- `fit/scene.ply` 仅包含高度对齐后的静态 3DGS，查看时需要支持球谐的高斯渲染器。
- `paired/metrics.json` 分别记录带远景、黑底原生高斯和实测位置的指标。第 79 帧的六张对照图从上到下为相机照片、起点模型、联合优化结果。可用 `--preview` 指定其他留出帧。
- 每第 10 个时刻保留六路曝光和扫描用于验证，训练排除重复留出曝光。遮挡时取曝光时刻的最近回波，实测位置按未优化的标注固定。车辆与运动指标仅统计这些稀疏位置，无法衡量完整轮廓。
- PSNR 用所有对应像素的 RGB 均方误差计算。亮度 SSIM 取 11×11 高斯窗口并排除边界。评估分辨率为 800×450，远景沿时间线性插值、按方向双线性采样。额外的 C++ 纹理、跟踪和在线观测不参与传感器视角评分。

## C++ 实时与同机位验证

生成两组独立的车辆和静态图集。位姿或高斯行号改变后，旧图集与新模型可能不匹配。下面的命令在同一个 Bash 会话中依次运行。各次实时回放都启用感知叠加、在线跟踪和增量建图。另两次 `--matched` 回放仅用于同机位比较，关闭插值。

```bash
cmake --preset full
cmake --build build --target driving_app -j4
for run in before after; do
 model=$out/aligned/aligned.rvgs
 if [ "$run" = after ]; then model=$out/fit/joint.rvgs; fi
 python $r/vehicle_textures.py $scene "$model" $out/$run/cars --panels
 python $r/static_textures.py $scene "$model" $out/$run/static
done
replay_v10() {
 local run=$1 name=$2 model=$out/fit/joint.rvgs env_file=$out/fit/environment.bin
 shift 2
 if [ "$run" = before ]; then model=$out/aligned/aligned.rvgs; env_file=$out/env/environment.bin; fi
 python tools/visualization/replay_reality.py $scene --native --fast --perception \
   --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
   --environment "$env_file" --live-actors --incremental-map \
   --static-textures $out/$run/static/surfaces.bin --vehicle-textures $out/$run/cars/vehicles.bin \
   --out $out/$name "$@"
}
# 以下线程设置只用于当前测试会话
export OPENCV_FOR_THREADS_NUM=1 OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
replay_v10 after balanced --render-width 960
replay_v10 after full1
replay_v10 after clock --capture-clock
replay_v10 before reference --matched --dump-cameras
replay_v10 after candidate --matched --dump-cameras
python tools/visualization/compare_scene_replay.py $out/reference $out/candidate $out/regions.json --labels 'V9.7 short' 'V10.3'
python tools/visualization/compare_vehicle_replay.py $scene $out/reference $out/candidate $out/vehicles.json --labels 'V9.7 short' 'V10.3'
(cd build && ./driving_app --config ../output/v10/balanced/run.json --interactive)
```

`[FreeView]` 输出每次绘制的渲染与写出耗时 P95，分别统计，按 0.1 ms 向上取整，超过 200 ms 的分位数显示为 inf。原有 avg_ms 包含写出。首次写出延迟从输入分发开始计时，包括显示缓冲。默认回放按固定 10 Hz 分发，`--capture-clock` 使用记录的原始间隔。渲染插值不会提高传感器观测频率。

## scene-0103 实测

RTX 5060 8 GB，短程对照模型和 V10.3 都使用 835,000 个静态高斯、64,509 个实例高斯。联合训练 3,000 步耗时 146.09 秒，包含加载和导出，不含基线准备、评估和图集制作。PyTorch 分配峰值 1,155 MiB。四次剪枝和分裂共重新分配 2,158 行。位姿控制点拟合后，车辆中心最大平移修正为 3.70 cm。

| 传感器视角指标 | V9.7 短程对照 | V10.3 |
|---|---:|---:|
| 972 张训练图，带远景整图 PSNR | 22.10 dB | 22.54 dB |
| 108 张留出图，带远景整图 PSNR | 21.28 dB | 21.65 dB |
| 留出整图亮度 SSIM | 0.6885 | 0.7426 |
| 留出车辆回波位置 PSNR，11,065 像素 | 18.19 dB | 18.95 dB |
| 留出动态回波位置 PSNR，15,321 像素 | 17.93 dB | 18.60 dB |
| 留出帧全部实测位置深度 MAE | 63.73 cm | 63.08 cm |
| 留出整图黑底原生高斯 PSNR | 13.39 dB | 13.32 dB |
| 留出整图高斯覆盖率，透明度大于 0.7 | 90.61% | 90.41% |

远景合成改善了第 79 帧正前方建筑的轮廓，远处仍有像素块和色斑，车辆轮廓偏软。整图 PSNR 提高约 0.38 dB，低于 2 dB 的阶段目标。黑底指标和覆盖率略有回退。上述结果来自同一段数据，尚未测量跨场景泛化。

180 帧跟车视频通过机位、时间戳逐帧核对。在同样开启静态图集、车辆图集和感知叠加的 1280×720 视频中，上方、路侧、路面的光流补偿误差分别变化 +1.25%、−0.73%、+0.37%。近车区域 100 对图像的误差变化 +0.46%，边缘梯度变化 +1.19%。这些差值很小，视频包含在线纹理和叠加元素，无法直接归因于某一训练阶段。

| 输入时钟与显示分辨率 | 建图 Hz | 渲染 Hz | 错过周期 | 渲染 P95 | 分发至首次写出 P95 |
|---|---:|---:|---:|---:|---:|
| 固定 10 Hz，960×540 第一次 | 9.92 | 30.01 | 1 | 19.7 ms | 181.69 ms |
| 固定 10 Hz，960×540 第二次 | 9.94 | 29.95 | 2 | 19.6 ms | 208.35 ms |
| 固定 10 Hz，960×540 第三次 | 9.93 | 29.85 | 4 | 19.9 ms | 211.65 ms |
| 固定 10 Hz，1280×720 第一次 | 9.84 | 28.70 | 24 | 36.3 ms | 261.20 ms |
| 固定 10 Hz，1280×720 第二次 | 9.53 | 25.28 | 89 | 50.9 ms | 307.26 ms |
| 原始时钟约 9.23 Hz，1280×720 | 9.18 | 29.70 | 7 | 24.9 ms | 196.07 ms |

表中各次回放均收到 180/180 帧占用，保留 393,216 个静态驻留预算与 32,768 个增量表面样本预算，开启视频编码。960×540 的分发到规划完成 P95 为 54.56–64.48 ms。更早使用其他线程设置时，固定时钟 720p 曾降至 20.34 Hz。不同轮次的系统负载有波动，未隔离每个环境变量的影响。建议在本机先用 960×540 验证，默认分辨率仍为 1280×720。
