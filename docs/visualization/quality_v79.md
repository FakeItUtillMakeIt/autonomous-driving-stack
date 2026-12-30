# RealityView V7.8 与 V7.9

继续使用 [V7.7 的车辆模型和录制数据](quality_v77.md)，无需重新训练。V7.8 在原生 CUDA 渲染中稳定静态表面的颜色，V7.9 进一步改善建筑立面纹理。两个阶段都只改变显示颜色，保留原有深度、占用和规划结果。

## 运行

在仓库根目录执行以下命令。请使用已经拟合的 RVGS 路径和新的输出目录。

```bash
cmake --build build --target driving_app -j4
scene=data/replay/continuous/scene-0103
model=output/v77/fit/vehicles.rvgs
python tools/visualization/replay_reality.py "$scene" --fast --native --capture-clock \
  --gaussian-scene "$model" --gaussian-quality 79 --out output/v79/demo

(cd build && ./driving_app --config ../output/v79/demo/run.json --interactive)
```

回放命令可以直接加 `--interactive`。通过 `--gaussian-quality 77`、`78`、`79` 切换阶段，也可设置 JSON 中的 `view3d_gaussian_quality`。78 和 79 默认开启 `view3d_taa`，显式设为 `false` 可关闭时序融合。保留 `--gaussian-refine` 的默认等级 73。

## 渲染处理

- **V7.8 静态颜色稳定**。在自车和界面绘制前，把当前高斯深度对应的世界点投回上一显示视角。对双线性采样的四个点逐个检查深度，排除运动实例、混合轮廓和无效深度。颜色差异过大时放弃历史。两次采集之间的插值显示使用较低历史权重。
- **细节保留**。时序融合得到的颜色与当前观测相减，使用 7×7 深度加权邻域平滑差值，再加回当前观测。锐化后的图像不会回写历史。720p 下两组颜色和深度历史、一个颜色工作区共约 15 MiB 显存。
- **重置条件**。回放倒退、跳帧、采集间隔超过 250 ms、地图重置、位姿来源变化、渲染等级或分辨率变化均丢弃历史。大幅转动、平移或缩放视角时也会重置。
- **V7.9 立面投影**。仅在语义为建筑且没有运动实例贡献的区域，从水平、垂直和两个对角方向取对称点。利用平面逆深度的线性关系估计纹理投影深度。校正后的相机投影仍须通过语义、深度、视角和颜色检查。相邻采样同属建筑且深度连续时，才引入原始照片的局部对比度。此步骤不会补全没有被相机观测到的墙面。

## 复现对照

准备 V7.7 两个视角的逐帧视频和相机参数。已有这些输出时，可将 `ref` 设置为它们的父目录，跳过第一个循环。

```bash
ref=output/v79/reference
for view in follow side; do
  angle=180
  if [ "$view" = side ]; then angle=110; fi
  python tools/visualization/replay_reality.py "$scene" --fast --native --matched --capture-clock \
    --azimuth "$angle" --dump-cameras --gaussian-scene "$model" --gaussian-quality 77 --out "$ref/$view"
done
for stage in 78 79; do
  python tools/reconstruction/compare_native.py "$scene" "$ref" "$model" "output/v79/compare-$stage" --quality "$stage"
done
```

对照工具检查相机和时间戳，输出 `comparison.mp4`、`follow.json` 与 `side.json`。视频上方跟车、下方侧视，左侧为参考版本。逐帧对照固定 10 FPS，独立于实时帧率测试。

## 实测结果

使用同一台 RTX 5060、同一个车辆 RVGS、相同的 180 帧 `scene-0103` 数据和 1280×720 分辨率。下表为相对 V7.7 的均值变化，各组在各自与基准的共同有效像素上计算。

| 视角 | 阶段 | 光流补偿灰度 MAE | 路侧 Sobel 梯度 |
|---|---|---:|---:|
| 跟车 | 78 | −4.87% | −2.05% |
| 跟车 | 79 | −4.60% | −1.11% |
| 侧视 | 78 | −4.97% | −1.17% |
| 侧视 | 79 | −4.53% | +0.85% |

V7.8 两个视角的帧间误差最低。V7.9 增强建筑立面后，侧视保留更多路侧边缘，帧间误差略高于 V7.8。光流误差也会受运动、遮挡和模糊影响。梯度反映对比度，不能当作几何精度或照片保真度。第 80 帧的拱门和窗框可用于检查局部变化，拱门顶部和遮挡区域仍可见模糊。

按采集时钟回放 V7.9，输入平均 9.23 Hz。两轮录制都包含感知、规划和视频编码。首次写出统计每份观测从分发到首次写入视频的耗时，包含显示缓冲。

| 模式 | 显示 Hz | 输出帧 | 错过显示周期 | 首次写出均值 / P95 |
|---|---:|---:|---:|---:|
| 首次录制 | 29.91 | 583 | 2 | 174.24 / 208.28 ms |
| 独立复测 | 30.02 | 585 | 0 | 170.19 / 177.06 ms |
| C++ 虚拟桌面交互 | 30.02 | 585 | 0 | 无视频写出 |
