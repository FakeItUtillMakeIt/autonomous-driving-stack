# V9.6 车辆多视角纹理

用 [V9.5 分层场景](vehicles_v95.md) 和同一录制的训练相机照片，为每辆可见车辆离线制作纹理图集。C++ 按当前视角和车辆位姿实时重投影，改善近景车灯、车窗和轮毂细节。没有可靠观测的区域沿用原来的高斯颜色。图集仅用于显示，感知、规划和保存的占用地图不读取它。

## 运行

从仓库根目录使用 [离线训练环境](quality_v71.md)。准备好同一场景的 RVGS0002、`offline_boxes.json`、`offline_layers.json` 和 [远景文件](layered_v90.md)。每次生成使用新目录。

```bash
cmake --build build --target driving_app -j5
scene=data/replay/continuous/scene-0103
base=output/v95/fit/vehicles.rvgs
out=output/v96-demo
env_file=output/v90/environment/environment.bin
atlas="$out/opt/vehicles.bin"
model="$out/opt/display.rvgs"

python tools/reconstruction/vehicle_textures.py "$scene" "$base" "$out/opt" --clear-ego
python tools/visualization/replay_reality.py "$scene" --native --fast \
  --gaussian-scene "$model" --vehicle-textures "$atlas" --gaussian-quality 79 \
  --environment "$env_file" --static-budget 393216 --live-actors --incremental-map \
  --perception --out "$out/live"
(cd build && ./driving_app --config "../$out/live/run.json" --interactive)
```

- 回放脚本把 `--vehicle-textures` 写入 `map_vis` 的 `view3d_vehicle_textures`。需要原生质量 79。省略这个选项可关闭车辆纹理。V9.3 静态历史纹理是独立开关，此处默认关闭。
- 不需要清理近景漂浮点时，生成图集时省略 `--clear-ego`，并将 `model` 指向 `$base`。原有文件保持不变。交互模式复用配置中的地图路径，会追加回放记录。
- `--views` 限制每辆车的图块数，默认及上限为 24。图集最多 3,200 万个纹理像素，超限可降低该值。调整高斯数量、车辆位姿或重新拟合车辆后应重新生成图集。

## 处理流程

1. 保留每第十帧作对照，同时剔除训练集中同名相机的重复留出曝光。拟合和评估使用相同的留出间隔。使用曝光插值位姿计算车辆局部坐标到图像的投影矩阵，按激光支持、距离、观察方向和尺度挑选源视图。
2. 在 800×450 相机图像内裁剪车辆区域，联合渲染所有可见实例和背景。累计目标车可见权重、深度及其二阶矩。对遮挡、低覆盖和深度分散像素降权，排除其他物体的更近回波。每个纹理像素保存 BGR、置信度和毫米深度。
3. 加载图集时校验录制时钟、实例类型、源位姿、数据边界及图块数。渲染器独立累计车辆深度，不让远处背景透过车窗时拉偏纹理坐标。只在同一实例的连续表面平滑贴图深度。显示和叠加使用原场景深度。
4. 将目标像素变换到当前显示车辆的局部坐标，包括在线匹配平移和显示时间插值。对候选图块逐个检查深度与视角，并根据视差、颜色差和分辨率控制贡献。再根据加权颜色方差和有效视图数调整混合强度，减轻单视角误差与反光造成的跳变。混合轮廓、无有效采样的像素、行人和无图集的车辆保留原渲染。
5. `--clear-ego` 仅适合车顶激光原点对应录制轨迹的场景。对每个静态高斯查找水平距离最近的轨迹点。距离小于 0.9 米、相对高度在 −0.9 至 +0.55 米内时，在展示副本中将其透明度置零。该几何假设可能不适用于其他安装位置或有明显位姿漂移的录制。

## 对照方法

先用原始 V9.5 模型比较开启和关闭图集的差异。评估脚本在临时目录编译 C++ 接口并链接 `build/liblidar_nodes.so`。两次渲染均不输入留出照片，仅在渲染完成后读取原图评分。输出 `metrics.json` 和 `comparison.png`，从左至右为留出相机、V9.5 和 V9.6。

```bash
python tools/reconstruction/score_vehicle_textures.py "$scene" "$base" "$atlas" \
  "$out/validation" --holdout 10 --build build
```

用同一录制时钟和同一跟车镜头逐帧检查。以下命令保留两侧相同的远景、渲染质量和相机设置，单独比较 V9.5 与带清理的 V9.6。

```bash
common=(--native --fast --matched --capture-clock --dump-cameras --gaussian-quality 79 \
        --environment "$env_file")
python tools/visualization/replay_reality.py "$scene" "${common[@]}" \
  --gaussian-scene "$base" --out "$out/before"
python tools/visualization/replay_reality.py "$scene" "${common[@]}" \
  --gaussian-scene "$model" --vehicle-textures "$atlas" --out "$out/after"
python tools/visualization/compare_vehicle_replay.py "$scene" "$out/before" "$out/after" \
  "$out/vehicles.json" --labels V9.5 V9.6
```

## scene-0103 实测

RTX 5060 8 GB，180 帧。图集生成耗时 7.99 秒，含展示模型写出。879 个训练观测选出 205 个图块，覆盖 12 辆车中的 11 辆，图集约 38.8 MiB。第 39 帧遮挡自车的大灰斑已消除。展示副本共屏蔽 47 个静态高斯，保持原始行数和实例表。

| 指标 | V9.5 | V9.6 |
|---|---:|---:|
| 车辆实测位置 PSNR | 19.28 dB | 19.43 dB |
| 车辆边缘实测位置 PSNR | 18.23 dB | 18.37 dB |
| 跟车近景车辆区域 Sobel 梯度均值 | 7.182 | 7.181 |
| 跟车近景车辆区域光流补偿灰度 MAE | 6.489 | 6.322 |

前两项使用同一份 V9.5 模型，仅切换图集，按曝光时刻对照 57 张留出照片中 99 个车辆观测，共 10,995 个实测像素、2,859 个边缘像素。按车辆分别计算 PSNR，5 辆提高、6 辆下降、1 辆持平。整体提升主要来自少数车辆。此录制参与参数选择，尚未用独立场景验证。

后两项使用带近景清理的展示模型，统计 25 米内 6 辆车的投影区域，共 104 帧、100 对相邻帧。光流补偿后的帧间误差下降 2.58%，梯度基本持平。该区域可能包含背景，梯度也会受噪声影响。侧窗反光、轮胎转动和观测不足的车顶仍可能出现模糊或局部接缝。

| 1280×720 在线回放 | 建图 | 渲染 | 错过显示周期 | 分发至首次写出 P95 |
|---|---:|---:|---:|---:|
| 1 | 9.97 Hz | 30.07 Hz | 0 | 178.50 ms |
| 2 | 9.94 Hz | 30.05 Hz | 0 | 180.81 ms |
| 3 | 9.98 Hz | 30.07 Hz | 0 | 185.13 ms |

三次均收到 180/180 帧占用。图集来自预先录制的同一批车辆，可包含当前回放时刻之后采集的训练视图。该结果适用于已建场景回放，新出现的车辆需要独立的在线纹理积累机制。
