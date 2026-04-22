# -*- coding: utf-8 -*-
"""
带速度曲线的鼠标轨迹模型
使用 Transformer + LSTM 混合架构，输出位置和速度信息
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import os


class SpeedCurveDataset(Dataset):
    """带速度曲线的数据集 - 支持加载多个CSV文件，带数据清洗"""
    
    def __init__(self, csv_paths, num_keypoints=20, clean_data=True):
        """
        参数:
            csv_paths: 可以是单个CSV路径(str)，CSV路径列表(list)，或目录路径(str)
            num_keypoints: 关键点数量
            clean_data: 是否清洗数据（去除噪声样本）
        """
        self.num_keypoints = num_keypoints
        raw_data = self._load_data(csv_paths)
        
        if clean_data:
            self.data = self._clean_data(raw_data)
            print(f"[数据集] 清洗后保留 {len(self.data)}/{len(raw_data)} 条数据 ({len(self.data)/len(raw_data)*100:.1f}%)")
        else:
            self.data = raw_data
            print(f"[数据集] 加载了 {len(self.data)} 条数据")
        
    def _load_data(self, csv_paths):
        """加载数据，支持多种输入格式"""
        all_data = []
        
        # 处理不同的输入格式
        if isinstance(csv_paths, str):
            if os.path.isdir(csv_paths):
                # 目录: 加载目录下所有CSV文件
                csv_files = [
                    os.path.join(csv_paths, f) 
                    for f in os.listdir(csv_paths) 
                    if f.endswith('.csv') and f.startswith('mouse_data_speed')
                ]
                print(f"[数据集] 从目录 {csv_paths} 找到 {len(csv_files)} 个CSV文件")
            else:
                # 单个文件
                csv_files = [csv_paths]
        elif isinstance(csv_paths, list):
            csv_files = csv_paths
        else:
            raise ValueError("csv_paths 必须是字符串或列表")
        
        # 加载所有CSV文件
        for csv_file in csv_files:
            if os.path.exists(csv_file):
                try:
                    df = pd.read_csv(csv_file)
                    all_data.append(df)
                    print(f"  ✓ 加载 {os.path.basename(csv_file)}: {len(df)} 条")
                except Exception as e:
                    print(f"  ✗ 加载 {csv_file} 失败: {e}")
        
        if not all_data:
            raise ValueError("没有成功加载任何数据!")
        
        # 合并所有数据
        return pd.concat(all_data, ignore_index=True)
    
    def _clean_data(self, df):
        """
        清洗数据，去除噪声样本
        
        过滤规则:
        1. 起点反向移动: 开始时移动方向与目标方向相反（手抖）
        2. 路径偏差过大: 实际路径长度远超直线距离
        3. 抖动过多: 方向变化次数过多
        4. 近距离长路径: 目标很近但路径很长
        """
        print("\n[数据清洗] 开始过滤噪声数据...")
        
        valid_indices = []
        stats = {
            'reverse_start': 0,      # 起点反向
            'path_deviation': 0,     # 路径偏差
            'short_dist_long_path': 0,  # 近距离长路径
            'valid': 0
        }
        
        for idx in range(len(df)):
            row = df.iloc[idx]
            
            try:
                # 获取目标位置
                target_dx = float(row['target_dx'])
                target_dy = float(row['target_dy'])
                target_dist = math.sqrt(target_dx**2 + target_dy**2)
                
                if target_dist < 1:
                    continue
                
                # 目标方向（单位向量）
                target_dir_x = target_dx / target_dist
                target_dir_y = target_dy / target_dist
                
                # 获取轨迹点
                points = []
                for i in range(self.num_keypoints):
                    x = float(row[f'x{i}'])
                    y = float(row[f'y{i}'])
                    points.append((x, y))
                
                # === 检查1: 起点反向移动 ===
                # 检查前3个点是否有反向移动
                reverse_start = False
                for i in range(1, min(4, len(points))):
                    dx = points[i][0] - points[i-1][0]
                    dy = points[i][1] - points[i-1][1]
                    move_dist = math.sqrt(dx*dx + dy*dy)
                    if move_dist > 5:  # 移动距离足够大才判断
                        # 计算与目标方向的点积
                        dot = (dx * target_dir_x + dy * target_dir_y) / move_dist
                        if dot < -0.3:  # 反向移动
                            reverse_start = True
                            break
                
                if reverse_start:
                    stats['reverse_start'] += 1
                    continue
                
                # === 检查2: 路径总长度与直线距离的比值 ===
                total_path_length = 0
                for i in range(1, len(points)):
                    dx = points[i][0] - points[i-1][0]
                    dy = points[i][1] - points[i-1][1]
                    total_path_length += math.sqrt(dx*dx + dy*dy)
                
                # 路径效率：直线距离 / 实际路径长度
                if total_path_length > 0:
                    path_efficiency = target_dist / total_path_length
                else:
                    path_efficiency = 0
                
                # 效率太低说明偏差太大（正常应该在0.7以上）
                if path_efficiency < 0.5:
                    stats['path_deviation'] += 1
                    continue
                
                # === 检查3: 抖动 - 保留，不过滤 ===
                # (轻微抖动是人类特征，保留)
                
                # === 检查4: 近距离但路径过长 ===
                if target_dist < 100 and total_path_length > target_dist * 2.5:
                    stats['short_dist_long_path'] += 1
                    continue
                
                # 通过所有检查
                valid_indices.append(idx)
                stats['valid'] += 1
                
            except Exception as e:
                continue
        
        # 打印统计
        print(f"  - 起点反向移动: {stats['reverse_start']} 条被过滤")
        print(f"  - 路径偏差过大: {stats['path_deviation']} 条被过滤")
        print(f"  - 近距离长路径: {stats['short_dist_long_path']} 条被过滤")
        print(f"  ✓ 有效数据: {stats['valid']} 条")
        
        return df.iloc[valid_indices].reset_index(drop=True)
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # 输入: 目标位置 (dx, dy) 和总时间
        target_dx = float(row['target_dx'])
        target_dy = float(row['target_dy'])
        total_time = float(row['total_time'])
        
        # 计算目标距离，用于确定最低速度
        target_dist = math.sqrt(target_dx**2 + target_dy**2)
        
        # 归一化输入
        input_tensor = torch.tensor([
            target_dx / 500.0,  # 归一化到大约 [-1, 1]
            target_dy / 500.0,
            total_time / 500.0  # 时间归一化
        ], dtype=torch.float32)
        
        # 先读取所有速度，计算基准
        all_speeds = []
        for i in range(self.num_keypoints):
            speed = float(row[f'speed{i}'])
            all_speeds.append(speed)
        
        # 计算最大速度和基准速度
        max_speed = max(all_speeds) if all_speeds else 1500
        base_speed = max(800, min(2500, 500 + target_dist * 5))  # 根据距离估算基准速度
        
        # 最低速度限制
        MIN_START_SPEED = base_speed * 0.5   # 起始最低50%
        MIN_END_SPEED = base_speed * 0.3     # 结束最低30%
        MIN_SPEED = 300  # 绝对最低速度
        
        # 输出: 轨迹序列 (x, y, t, speed) * num_keypoints
        sequence = torch.zeros((self.num_keypoints, 4), dtype=torch.float32)
        for i in range(self.num_keypoints):
            x = float(row[f'x{i}'])
            y = float(row[f'y{i}'])
            t = float(row[f't{i}'])
            speed = all_speeds[i]
            
            # 速度下限处理
            progress = i / (self.num_keypoints - 1) if self.num_keypoints > 1 else 0
            
            if progress < 0.15:
                # 起始阶段：速度不低于 MIN_START_SPEED
                min_speed = MIN_START_SPEED
            elif progress > 0.85:
                # 结束阶段：速度不低于 MIN_END_SPEED
                min_speed = MIN_END_SPEED
            else:
                # 中间阶段：最低速度
                min_speed = MIN_SPEED
            
            # 应用下限
            speed = max(speed, min_speed)
            
            # 归一化输出
            sequence[i] = torch.tensor([
                x / 500.0,
                y / 500.0,
                t / 500.0,
                speed / 3000.0  # 速度归一化 (假设最大速度约3000 px/s)
            ], dtype=torch.float32)
        
        return input_tensor, sequence


class PositionalEncoding(nn.Module):
    """位置编码，用于Transformer"""
    
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class SpeedCurveModel(nn.Module):
    """
    带速度曲线的鼠标轨迹生成模型
    
    架构:
    1. 输入编码器 (MLP) - 将目标位置编码为高维特征
    2. Transformer解码器 - 生成序列特征
    3. LSTM精修层 - 平滑序列并捕捉时序依赖
    4. 输出头 - 位置头 + 速度头（分离设计）
    """
    
    def __init__(self, input_dim=3, hidden_dim=128, num_keypoints=20, 
                 num_heads=4, num_layers=3, dropout=0.1):
        super().__init__()
        
        self.num_keypoints = num_keypoints
        self.hidden_dim = hidden_dim
        
        # 输入编码器
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        
        # 序列生成器 (将单个输入扩展为序列)
        self.sequence_generator = nn.Linear(hidden_dim, hidden_dim * num_keypoints)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(hidden_dim, num_keypoints)
        
        # Transformer层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # LSTM精修层
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True
        )
        
        # 融合层 (双向LSTM输出融合)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # 位置输出头
        self.position_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3)  # x, y, t
        )
        
        # 速度输出头 (单独设计，更好地学习速度曲线)
        self.speed_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()  # 确保速度非负
        )
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # 编码输入
        encoded = self.input_encoder(x)  # [B, hidden_dim]
        
        # 生成序列
        seq = self.sequence_generator(encoded)  # [B, hidden_dim * num_keypoints]
        seq = seq.view(batch_size, self.num_keypoints, self.hidden_dim)  # [B, seq_len, hidden_dim]
        
        # 添加位置编码
        seq = self.pos_encoding(seq)
        
        # Transformer处理
        seq = self.transformer(seq)  # [B, seq_len, hidden_dim]
        
        # LSTM精修
        lstm_out, _ = self.lstm(seq)  # [B, seq_len, hidden_dim * 2]
        
        # 融合
        fused = self.fusion(lstm_out)  # [B, seq_len, hidden_dim]
        
        # 分别输出位置和速度
        positions = self.position_head(fused)  # [B, seq_len, 3] (x, y, t)
        speeds = self.speed_head(fused)  # [B, seq_len, 1]
        
        # 合并输出
        output = torch.cat([positions, speeds], dim=-1)  # [B, seq_len, 4]
        
        return output


class SpeedCurveLoss(nn.Module):
    """
    自定义损失函数
    
    组合:
    1. 位置损失 (MSE) - 轨迹准确性
    2. 速度损失 (MSE + 曲线平滑度)
    3. 终点损失 (加权) - 确保到达目标
    4. 速度曲线形状损失 - 鼓励"快-慢"模式
    """
    
    def __init__(self, position_weight=1.0, speed_weight=0.5, 
                 endpoint_weight=2.0, curve_weight=0.3):
        super().__init__()
        self.position_weight = position_weight
        self.speed_weight = speed_weight
        self.endpoint_weight = endpoint_weight
        self.curve_weight = curve_weight
        self.mse = nn.MSELoss()
        self.smooth_l1 = nn.SmoothL1Loss()
    
    def forward(self, pred, target):
        # 分离位置和速度
        pred_pos = pred[:, :, :3]  # x, y, t
        pred_speed = pred[:, :, 3]
        target_pos = target[:, :, :3]
        target_speed = target[:, :, 3]
        
        # 1. 位置损失
        pos_loss = self.mse(pred_pos, target_pos)
        
        # 2. 速度损失
        speed_loss = self.mse(pred_speed, target_speed)
        
        # 3. 终点损失 (最后一个点更重要)
        endpoint_loss = self.mse(pred_pos[:, -1, :2], target_pos[:, -1, :2])
        
        # 4. 速度曲线平滑度损失
        speed_diff = pred_speed[:, 1:] - pred_speed[:, :-1]
        smoothness_loss = torch.mean(speed_diff ** 2)
        
        # 5. 速度曲线形状损失 (鼓励前半段快，后半段慢)
        mid_point = pred_speed.size(1) // 2
        first_half_speed = pred_speed[:, :mid_point].mean(dim=1)
        second_half_speed = pred_speed[:, mid_point:].mean(dim=1)
        # 希望前半段速度 > 后半段速度
        shape_loss = torch.mean(torch.relu(second_half_speed - first_half_speed * 0.7))
        
        # 总损失
        total_loss = (
            self.position_weight * pos_loss +
            self.speed_weight * speed_loss +
            self.endpoint_weight * endpoint_loss +
            self.curve_weight * (smoothness_loss + shape_loss)
        )
        
        return total_loss, {
            'position': pos_loss.item(),
            'speed': speed_loss.item(),
            'endpoint': endpoint_loss.item(),
            'smoothness': smoothness_loss.item(),
            'shape': shape_loss.item()
        }


def train_speed_curve_model(
    train_data='speed_curve_data',
    test_ratio=0.2,
    epochs=500,
    batch_size=32,
    lr=0.001,
    save_path='speed_curve_model.onnx'
):
    """
    训练带速度曲线的模型
    
    参数:
        train_data: 训练数据来源，可以是:
            - 目录路径: 自动加载目录下所有 mouse_data_speed_*.csv 文件
            - 单个CSV文件路径
            - CSV文件路径列表
        test_ratio: 测试集比例 (从训练数据中自动划分)
        epochs: 训练轮数
        batch_size: 批次大小
        lr: 学习率
        save_path: 模型保存路径
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载所有数据
    print(f"\n[数据加载] 从 {train_data} 加载数据...")
    full_dataset = SpeedCurveDataset(train_data)
    
    # 自动划分训练集和测试集
    total_size = len(full_dataset)
    test_size = int(total_size * test_ratio)
    train_size = total_size - test_size
    
    print(f"\n[数据划分] 总数据: {total_size}, 训练集: {train_size}, 测试集: {test_size}")
    
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)  # 固定种子保证可复现
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 初始化模型
    model = SpeedCurveModel().to(device)
    criterion = SpeedCurveLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)
    
    # 训练循环
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        train_metrics = {'position': 0, 'speed': 0, 'endpoint': 0, 'smoothness': 0, 'shape': 0}
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss, metrics = criterion(outputs, targets)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            for k, v in metrics.items():
                train_metrics[k] += v
        
        scheduler.step()
        
        # 验证阶段
        model.eval()
        val_loss = 0
        val_metrics = {'position': 0, 'speed': 0, 'endpoint': 0, 'smoothness': 0, 'shape': 0}
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss, metrics = criterion(outputs, targets)
                val_loss += loss.item()
                for k, v in metrics.items():
                    val_metrics[k] += v
        
        # 计算平均损失
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(test_loader)
        
        # 打印进度
        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print(f"  训练损失: {avg_train_loss:.6f}")
            print(f"  验证损失: {avg_val_loss:.6f}")
            print(f"  位置损失: {val_metrics['position']/len(test_loader):.6f}")
            print(f"  速度损失: {val_metrics['speed']/len(test_loader):.6f}")
            print(f"  学习率: {scheduler.get_last_lr()[0]:.6f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_speed_curve_model.pth')
            print(f"  [保存最佳模型] 验证损失: {avg_val_loss:.6f}")
    
    # 导出ONNX模型
    print("\n导出ONNX模型...")
    model.eval()
    model.to('cpu')
    dummy_input = torch.randn(1, 3)
    
    try:
        torch.onnx.export(
            model,
            dummy_input,
            save_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            },
            opset_version=14  # 需要14以支持unflatten操作
        )
        print(f"模型已保存到: {save_path}")
    except Exception as e:
        print(f"ONNX导出失败: {e}")
        print("已保存PyTorch模型: best_speed_curve_model.pth")
        print("提示: 可以使用PyTorch模型进行推理")
    
    return model


if __name__ == '__main__':
    train_speed_curve_model()

