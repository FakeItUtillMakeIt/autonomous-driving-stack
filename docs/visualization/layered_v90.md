# V8.4 至 V9.0 分层实景与在线增量建图

有两条可独立运行的路径。**在线模式**从六路相机、激光点云和外部位姿开始，边回放边建图，适合没有预建场景的录制。**分层模式**还会加载同一录制提前拟合的 RVGS v2、远景和人体动作，近处路面覆盖更完整。两种模式都运行在线占用、目标跟踪、预测和规划。拟合资产只用于显示。

```text
六路相机 + 激光 + 位姿
    ├─ 占用融合、跟踪 ── 预测与规划 ────────────────────────┐
    ├─ 静态实测点 + 在线 RGB ── 滚动地图 ── SQLite 分块地图  │
    │                             └─ 局部表面 ────┐          │
    └─ RGB-D + 当前跟踪 ── 动态实例和当前观测 ───┤          │
可选 RVGS + 远景 + 人体动作 ─────────────────────┴─ 渲染 ── 感知叠加
```

## 运行

在仓库根目录执行。使用 [V8.3 的连续输入和运行环境](layered_v83.md)。每次给 `--out` 一个新目录。输入默认以 10 Hz 分发，显示线程目标为 30 Hz。加上 `--capture-clock` 可使用原始采集间隔。

```bash
cmake --build build --target driving_app test_free_view -j4
scene=data/replay/continuous/scene-0103
out=output/layered-0103
python tools/visualization/replay_reality.py "$scene" --fast --incremental-map \
  --online-balanced --perception --out "$out/online"

# 在新目录继续融合已有地图，保留源库
python tools/visualization/replay_reality.py "$scene" --fast --incremental-map \
  --online-balanced --perception --resume-map "$out/online/map.sqlite3" \
  --out "$out/continued"
```

`--online-balanced` 使用 768×432 内部环境画面、24,000 个稠密样本预算和 1280×720 输出。改用 `--native` 可切到 1280×720 原生环境画面。两者互斥。地图副本由 SQLite 备份接口生成，加载时校验格式、坐标系和分辨率。请确保同名场景对应相同的首帧原点和标定。再次回放相同录制会重复融合已有观测。

分层模式需要 [V8.3 车辆模型](layered_v83.md) 与 [离线训练环境](quality_v71.md)。下面用本机 torchvision 的 Keypoint R-CNN 权重生成行人动作。没有权重时可使用下文的 SMPL 数据，或同时省略动作生成和 `--articulation`。

```bash
model="$out/rigid/vehicles.rvgs"
python tools/reconstruction/environment.py "$scene" "$model" "$out/environment"
python tools/reconstruction/articulation.py "$scene" "$model" "$out/actors" \
  --keypoints "$HOME/.cache/torch/hub/checkpoints/keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
python tools/visualization/replay_reality.py "$scene" --native --fast --perception \
  --gaussian-scene "$model" --gaussian-quality 79 --static-budget 393216 \
  --environment "$out/environment/environment.bin" --articulation "$out/actors/motion.bin" \
  --live-actors --incremental-map --out "$out/layered"
```

输出目录包含 `run.json`、`run.log`、`view.mp4` 和 `map.sqlite3`。在有图形桌面的环境可直接给回放脚本加 `--interactive`，或执行下方 C++ 命令。C++ 的 `--interactive` 关闭视频写出，复用原配置仍会在同一地图增加一次运行记录。按 `P` 切换叠加，`V` 切换虚拟视图，空格暂停。录制纯实景可省略 `--perception`，跟踪仍可驱动动态实例。

```bash
(cd build && ./driving_app --config "../$out/layered/run.json" --interactive)
ctest --test-dir build --output-on-failure
```

## 各阶段的实现和边界

- **V8.4** 每 8 帧设置一张 768×160 局部方向图。使用高斯透射率估计未覆盖区域的颜色，交替拟合远景和六相机 RGB 增益。CUDA 按置信度与当前相机远景融合。要求 `--gaussian-quality` 至少为 76。
- **V8.5** 通过曝光时刻的投影关联行人关键点，估计双臂和双腿的两段运动。两轮车利用多帧激光上部回波估计局部位移。只存有运动的高斯行，量化步长 2.5 mm，每轴截断到 ±31.75 cm。CUDA 在实例局部坐标插值中心位移，协方差仍随实例刚体旋转。运动文件需匹配原模型的高斯排列和时间序列。
- **V8.6** 静态高斯在主机按空间分成每页最多 4,096 个，GPU 按视锥和距离更新驻留页，动态实例常驻。超过 38 m 的微小静态高斯降低球谐阶数并过滤弱贡献。`--static-budget` 向下取整为整页，限制 GPU 静态高斯数。主机仍保留整幅静态模型。省略该参数可恢复全量加载。
- **V8.7** 逐帧按类别、距离和高度把在线跟踪与 RVGS v2 动态资产一对一关联，修正中心位置。朝向与形变继续使用录制资产。无匹配的资产隐藏，未被已匹配框覆盖的交通参与者使用当前 RGB-D，最多 24,000 个样本。与其他高斯共同按深度排序。遮挡和密集交会仍可能造成漏配或跳变。
- **V9.0** 在快速模式保留异步滚动地图和全局存储。实测几何、在线 RGB 和语义占用各自分块持久化。分层模式将同一帧的局部实测表面加入 CUDA 排序，预算为 32,768 个样本。在线模式使用原有实时高斯解码器合并局部表面。关闭耗时的局部光度重拟合，运行中不改写 RVGS 或重新训练完整的 3DGS。

### 可选 SMPL 输入

`--smpl DIR` 读取 `DIR/<RVGS实例编号>.npz`，优先于同一行人的图像估计。时间戳 `times_ns[T]` 必须与模型完全一致。提供实例局部坐标系下以米为单位的静止模板 `vertices[V,3]` 和归一化蒙皮权重 `weights[V,24]`，并任选一组姿态数据。

- `transforms[T,24,3,4]` 表示从静止模板到当前姿态的刚体变换。
- `joints[24,3]`、`parents[24]` 和弧度制局部轴角 `rotvec[T,24,3]` 用于前向运动学。根节点父索引为 -1，父关节排在子关节之前。

高斯继承最近模板顶点的蒙皮权重。输入需已完成形状拟合和坐标对齐。仓库未附带 SMPL 模板。当前验证使用合成关节测试和真实关键点回放，尚未使用真实 SMPL 模板测量画质。

## scene-0103 实测

RTX 5060 8 GB，180 帧输入，1280×720 视频。各行是独立运行结果。规划 P95 从输入分发计到规划完成，首次写出 P95 还包含显示缓冲、渲染和编码。地图与渲染频率来自 FreeView，插值不会增加感知帧数。

| 模式 | 地图 Hz | 显示 Hz | 错过显示周期 | 规划 P95 | 首次写出 P95 |
|---|---:|---:|---:|---:|---:|
| 在线均衡，开启叠加 | 9.97 | 30.02 | 0 | 47.95 ms | 204.11 ms |
| 在线原生，开启叠加 | 9.96 | 29.36 | 12 | 56.01 ms | 195.82 ms |
| 分层原生，开启叠加 | 9.94 | 29.80 | 5 | 71.58 ms | 216.17 ms |
| 分层原生，关闭叠加 | 9.96 | 30.04 | 0 | 58.61 ms | 184.68 ms |

开启叠加的各组都收到 180 帧占用。分层原生开启叠加时统计到 1,454 次跟踪观测、696 次资产关联。在线与离线覆盖的目标集合有差异，这两个数量无法推导跟踪准确率。地图记录了 180 组位姿、252 个语义块、284 个几何块和 284 个 RGB 块。在副本上续跑时首帧恢复 709,717 个栅格，两轮各记录 180 帧，源库校验值不变。

远景拟合使用 972 张训练图像、108 张留出图像，排除与留出集重复的曝光。在 400×225 离线图像上，将原始高斯未覆盖的黑色区域用拟合远景补齐后，整图 PSNR 从 13.09 增至 21.77 dB，亮度 SSIM 从 0.6151 增至 0.6867。这个对照只评估远景补全，不能代表相对 V8.3 最终视频的提升。动作估计使用 4,580 次关节角观测和 35 次骑行目标扫描，8,767 个行人高斯和 622 个两轮车高斯产生位移。

当前只测试了一段已知位姿的文件回放。在线模式近车路面仍有空洞，分层模式仍有遮挡重影、远景模糊和拼接痕迹。显示频率可能随 GPU 负载波动，尚未验证长距离多场景或实车时延。
