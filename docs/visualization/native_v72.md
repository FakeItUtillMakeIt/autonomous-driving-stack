# RealityView V7.2 原生高斯场景渲染

V7.2 复用 [V7.1 的混合训练模型](quality_v71.md)。每步训练使用 800×450 像素，后期包含从 1600×900 原图截取的裁块。训练分辨率和显示分辨率可以分别选择。以下示例输出 1280×720 视频。

在 `driving_app` 的 FreeView 中，CUDA 直接从高斯场景生成颜色和深度，可以按当前相机旋转、缩放或平移。该模式需要已重建的录制场景，运动实例由离线标注驱动。在线占用、感知、规划和控制继续使用原始传感器链路。未指定场景时，原有在线显示行为保持不变。

## 生成和回放

使用启用了 FreeView 和 CUDA 的完整构建。以下命令从仓库根目录运行。导出需要 PyTorch 和 NumPy，回放运行时无需 PyTorch、gsplat 或预渲染图层。示例使用已完成的 V7.1 训练目录，生成时请使用新的文件名和输出目录。

```bash
cmake --build build --target driving_app -j4
scene=data/replay/continuous/scene-0103
model=output/native-0103/scene.rvgs
python tools/reconstruction/export_native.py output/v71/fit/step-15000.pt "$model"

# 采集时钟驱动的独立渲染，目标 30 Hz
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --gaussian-scene "$model" --out output/native-0103/live

# 逐帧绕车，每秒旋转 20 度，180 帧正好一圈
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock --matched \
  --gaussian-scene "$model" --orbit-dps 20 --out output/native-0103/orbit

# 对比 V7.1 的两组固定机位，先核对各帧相机和采集时刻
python tools/reconstruction/compare_native.py "$scene" output/v71/views "$model" output/native-0103/paired
```

交互回放在第一条回放命令上加 `--interactive`。左键拖动旋转，滚轮缩放，右键拖动平移，O 自动旋转，R 恢复机位，V 切换结构化显示。独立渲染的视频帧率是编码目标，实际吞吐请查看 `run.log` 中的 `[FreeView]`。逐帧回放以固定 10 FPS 编码，不能用它测量实时性能。

## 渲染过程

1. `export_native.py` 把四元数和三轴尺度转换为实例局部坐标系中的对称协方差。RVGS 文件保留中心、透明度、球谐系数、实例 ID、逐帧刚体位姿和雷达时间戳。支持一至三阶球谐。导出的是显示资产，训练仍使用原始检查点。
2. FreeView 一次加载模型，复用 GPU 缓冲区。根据帧号和时间戳选择对应的运动实例，跳过当前不可见实例。连续显示时，相机可以随显示时钟运动，实例采用选中的录制帧位姿。
3. CUDA 投影各向异性协方差，按观察方向计算球谐颜色。用前缀和展开 16×16 分块，按块和深度排序，由近到远按透明度合成。覆盖率超过 0.7 时写入期望深度，用于自车与叠加层的遮挡测试。
4. 根据剩余透射率填充背景，最后沿用原有的自车、可选感知和导航叠加。背景图像不写回地图。原生场景与 V7.1 预渲染图层互斥。

配置中使用 `view3d_renderer=gaussian`、`view3d_device=cuda` 和 `view3d_gaussian_scene` 指向 RVGS 文件。场景与输入必须共享首帧雷达世界坐标、帧号和采集时间戳。运行时校验帧号和时间戳，无法自动检测坐标系被更换。背景模式通过 `--gaussian-background` 或 `view3d_gaussian_background` 指定。

| 模式 | 用途和限制 |
|---|---|
| `distant` 默认 | 只在地平线附近和上方按六路相机方向补色，远处道路用局部地面估计修正视差。有限距离车辆、坡道和远近交界仍可能出现重影和接缝。 |
| `black` | 未覆盖区域保留黑色，便于检查几何空洞。自车和已启用的叠加层仍会绘制。 |
| `online` | 同时运行完整的在线环境渲染，为未覆盖区域提供颜色和深度，需要额外的渲染和传输开销。 |

## scene-0103 实测

RTX 5060 上复用 V7.1 混合训练 15,000 步的 638,083 个高斯，RVGS 约 93 MiB。独立显示测试包含在线推理、建图、自车绘制和视频编码。180 帧采集跨度 19.4 秒，输入平均约 9.23 Hz。

| 背景 | 建图 Hz | 实际显示 Hz | 每份地图首次写出 P95 |
|---|---:|---:|---:|
| 远景补色 | 9.23 | 28.84 | 230 ms |
| 黑色 | 8.71 | 28.97 | 300 ms |
| 完整在线画面 | 8.68 | 18.09 | 355 ms |

以上为单次回放，运行负载有波动。远景模式共输出 562 帧，错过 24 个显示周期。高斯渲染和远景合成耗时中位数 6.87 ms，P95 为 20.02 ms。每份地图首次写出延迟从传感器数据分发开始统计，包含上游计算和编码。当前未达到稳定的 30 Hz。

跟车和侧视各 180 帧使用相同的相机、时间戳和混合训练模型，比较 V7.1 在线纹理合成与 V7.2 默认远景模式。光流补偿灰度 MAE 分别下降 34.61% 和 13.70%，路侧 Sobel 梯度分别下降 7.56% 和 13.62%。侧视停靠车辆的轮廓更完整，路面文字和部分立面细节变软。模糊也会降低帧间误差，这组指标无法证明整体画质提高。

在两机位各抽查 8 帧，关闭背景和自车后，将原生渲染与相同相机下 gsplat 的 PNG 按透明度合成到黑底的结果比较。各帧每通道平均绝对差均低于 0.3 个 8 位色阶，高覆盖区域和毫米 TIFF 的平均深度差约 0.25 mm。这只衡量渲染器的一致性。
