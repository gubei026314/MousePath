# Machine Learning Mouse Path

mlmp (Machine Learning Mouse Path) 是一个基于机器学习的鼠标轨迹生成库，能够生成拟人化的鼠标移动路径。v2.0 引入了**速度曲线系统**，输出的轨迹带有逐点速度信息，支持多种速度模式和 FPS 游戏专用瞄准预测。

## 功能

- **速度曲线轨迹预测** — 输出轨迹点 + 每步速度，支持 `fast_slow`、`linear`、`slow_fast`、`smooth` 四种速度曲线
- **FPS 瞄准预测器** — 快速定位 + 微调两阶段模拟，带过冲补偿
- **数据收集器** — 全屏连续采集模式，自动排除反应时间，距离分布均匀（近30% / 中40% / 远30%）
- **模型训练** — Transformer + BiLSTM 混合架构，自定义多任务损失函数，自动数据清洗，导出 ONNX
- **可视化工具** — 轨迹绘制、速度曲线图表、实时动画演示
- **兼容旧版** — 原有 `mouse()` / `dev_mouse()` / `TrainBySelf()` 接口保留可用

## 安装

```bash
pip install mlmp
```

训练和可视化需要额外依赖：

```bash
pip install torch pandas matplotlib
```

## 快速开始

项目提供了交互式快速启动脚本：

```bash
python quick_start.py
```

支持：收集数据、查看数据统计、训练模型、可视化测试、预测功能测试、FPS 瞄准模式测试。

## 使用示例

### 速度曲线预测（推荐）

```python
from mlmp import SpeedCurvePredictor

# 使用内置算法
predictor = SpeedCurvePredictor(speed_curve='fast_slow', num_points=20)
path = predictor.predict(start=(0, 0), end=(200, 100))
# 返回: [(dx, dy, speed), ...] 每步的增量位移和速度 (px/s)

# 加载自训练模型
predictor = SpeedCurvePredictor(model_path='speed_curve_model.onnx')
path = predictor.predict((0, 0), (200, 100))

# 生成器模式 (逐帧输出，支持中途取消)
for dx, dy, speed, progress in predictor.generate((0, 0), (200, 100)):
    send_mouse_move(dx, dy)

# 固定帧率输出
moves = predictor.get_move_sequence((0, 0), (200, 100), target_fps=60)
# 返回: [(dx, dy), ...] 每帧的移动量
```

### FPS 瞄准预测

```python
from mlmp import FPSAimPredictor

predictor = FPSAimPredictor()
path = predictor.predict_aim(
    current_pos=(960, 540),
    target_pos=(1100, 480),
    urgency=1.5  # 0.5~2.0，越高越快
)
# 返回: [(dx, dy, speed, phase), ...]
# phase: 'acquisition'(快速定位) 或 'micro_adjust'(微调)
```

### 便捷函数

```python
from mlmp import quick_predict, quick_aim

# 快速预测
path = quick_predict((0, 0), (200, 100), curve_type='fast_slow')

# 快速瞄准
path = quick_aim((960, 540), (1100, 480), urgency=1.0)
```

### 数据收集与训练

```python
from mlmp import SpeedCurveTrainer

trainer = SpeedCurveTrainer()

# 收集数据（全屏窗口，点击红球→移动到蓝球→点击，连续50组）
trainer.collect_data()

# 可多次收集，数据按时间戳保存在 speed_curve_data/ 目录
trainer.collect_data()

# 查看已收集的数据
trainer.list_data()

# 训练模型（自动划分训练集/测试集）
trainer.train(epochs=500, batch_size=32, test_ratio=0.2)
# 训练完成后生成 speed_curve_model.onnx

# 可视化测试
trainer.visualize()
```

### 兼容旧版接口

```python
from mlmp import mouse

m = mouse()
result = m.mouse_output(start=(0, 0), end=(100, 100))
# 返回: [(dx, dy), ...] 每步增量位移

# 绝对坐标模式
result = m.mouse_output((0, 0), (100, 100), absulute=True)
# 返回: [(x, y), ...] 绝对坐标
```

## 模型架构

速度曲线模型采用 **Transformer + 双向 LSTM** 混合架构：

1. **输入编码器 (MLP)** — 将目标位移 (dx, dy) 和时间编码为高维特征
2. **Transformer 解码器** — 4 头注意力 × 3 层，生成序列特征
3. **BiLSTM 精修层** — 2 层双向 LSTM，平滑序列并捕捉时序依赖
4. **分离输出头** — 位置头 (x, y, t) + 速度头 (Softplus 保证非负)

损失函数组合：位置 MSE + 速度 MSE + 终点加权损失 + 速度曲线平滑度 + 快慢形状约束

## 项目结构

```
mlmp/
├── __init__.py              # 包入口，导出所有接口
├── predict.py               # 原始 ONNX 推理 (MLMouse / DevMLMouse)
├── speed_curve_predict.py   # 速度曲线预测器 / FPS瞄准预测器
├── speed_curve_model.py     # 模型定义 / 数据集 / 训练函数
├── speed_curve_collector.py # 全屏数据收集器
├── visualizer.py            # 可视化工具
├── normal_mouse_data.py     # 旧版数据收集
├── time_seq_mouse_data.py   # 时间序列数据收集 (实验性)
├── time_seq_train.py        # 时间序列训练 (实验性)
├── train.py                 # 旧版训练
└── mouse.dll                # 内置预训练模型
quick_start.py               # 交互式快速启动脚本
```

## 依赖

- **运行时**: `onnxruntime`
- **训练**: `torch`, `pandas`
- **可视化**: `matplotlib` (可选)

## 许可证

本项目基于 MIT 许可证发布。详情请参阅 [LICENSE](LICENSE) 文件。

## 项目主页

访问 [GitHub 仓库](https://github.com/gubei026314/MousePath) 获取最新版本和源代码。

## 致谢

本项目的部分代码借鉴了 [suixin1424/mouse_control](https://github.com/suixin1424/mouse_control) 的实现。