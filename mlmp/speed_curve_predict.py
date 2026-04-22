# -*- coding: utf-8 -*-
"""
带速度曲线的鼠标轨迹预测器
用于自瞄项目集成

特性:
1. 输出轨迹点 + 速度信息
2. 支持自适应速度曲线
3. 可配置的速度模式 (快-慢, 线性, 自定义)
4. 实时增量输出
5. 支持ONNX和PyTorch模型
"""

import math
import random
import time
import numpy as np
import os

try:
    import onnxruntime
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class SpeedCurvePredictor:
    """
    带速度曲线的轨迹预测器
    
    使用方法:
    ```python
    predictor = SpeedCurvePredictor()
    
    # 获取完整轨迹
    path = predictor.predict(start=(0, 0), end=(100, 100))
    # 返回: [(dx1, dy1, speed1), (dx2, dy2, speed2), ...]
    
    # 或者使用迭代器逐帧获取
    for dx, dy, speed, progress in predictor.generate(start, end):
        send_mouse_move(dx, dy)
        time.sleep(1.0 / speed * distance_per_step)
    ```
    """
    
    # 预设速度曲线
    CURVE_FAST_SLOW = 'fast_slow'  # FPS常用: 快速定位 + 慢速微调
    CURVE_LINEAR = 'linear'        # 线性速度
    CURVE_SLOW_FAST = 'slow_fast'  # 慢启动 + 快速冲刺
    CURVE_SMOOTH = 'smooth'        # 平滑的贝塞尔曲线
    
    def __init__(self, model_path=None, speed_curve=None, num_points=20):
        """
        初始化预测器
        
        参数:
            model_path: 模型路径 (支持 .onnx 或 .pth)，None则使用内置算法
            speed_curve: 速度曲线类型，None则自动选择
            num_points: 轨迹点数量
        """
        self.model_session = None  # ONNX session
        self.torch_model = None    # PyTorch model
        self.model_path = model_path
        self.num_points = num_points
        self.speed_curve = speed_curve or self.CURVE_FAST_SLOW
        self.model_type = None  # 'onnx' or 'torch'
        
        if model_path:
            self._load_model(model_path)
    
    def _load_model(self, path):
        """加载模型 (支持ONNX和PyTorch)"""
        if not os.path.exists(path):
            print(f"[SpeedCurvePredictor] 模型文件不存在: {path}")
            return
        
        # 根据扩展名选择加载方式
        if path.endswith('.onnx') and HAS_ONNX:
            try:
                self.model_session = onnxruntime.InferenceSession(path)
                self.model_type = 'onnx'
                print(f"[SpeedCurvePredictor] ONNX模型已加载: {path}")
            except Exception as e:
                print(f"[SpeedCurvePredictor] ONNX模型加载失败: {e}")
                
        elif path.endswith('.pth') and HAS_TORCH:
            try:
                from mlmp.speed_curve_model import SpeedCurveModel
                self.torch_model = SpeedCurveModel()
                self.torch_model.load_state_dict(torch.load(path, map_location='cpu'))
                self.torch_model.eval()
                self.model_type = 'torch'
                print(f"[SpeedCurvePredictor] PyTorch模型已加载: {path}")
            except Exception as e:
                print(f"[SpeedCurvePredictor] PyTorch模型加载失败: {e}")
        else:
            print(f"[SpeedCurvePredictor] 不支持的模型格式或缺少依赖: {path}")
    
    def predict(self, start, end, speed_multiplier=1.0):
        """
        预测从起点到终点的轨迹
        
        参数:
            start: 起点坐标 (x, y)
            end: 终点坐标 (x, y)
            speed_multiplier: 速度倍数
        
        返回:
            列表 [(dx, dy, speed), ...] 每一步的增量移动和速度
        """
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = math.sqrt(dx * dx + dy * dy)
        
        if distance < 1:
            return []
        
        # 检查是否有可用模型
        if self.model_session or self.torch_model:
            return self._predict_with_model(start, end, speed_multiplier)
        else:
            return self._predict_with_algorithm(start, end, speed_multiplier)
    
    def _predict_with_model(self, start, end, speed_multiplier):
        """使用模型预测 (支持ONNX和PyTorch)"""
        target_dx = end[0] - start[0]
        target_dy = end[1] - start[1]
        distance = math.sqrt(target_dx * target_dx + target_dy * target_dy)
        
        # 估算时间
        estimated_time = distance / (1500 * speed_multiplier)
        
        # 模型输入
        input_data = np.array([[
            target_dx / 500.0,
            target_dy / 500.0,
            estimated_time * 1000 / 500.0  # 转换为毫秒并归一化
        ]], dtype=np.float32)
        
        try:
            # 根据模型类型选择推理方式
            if self.model_type == 'onnx' and self.model_session:
                input_name = self.model_session.get_inputs()[0].name
                output_name = self.model_session.get_outputs()[0].name
                result = self.model_session.run([output_name], {input_name: input_data})[0][0]
            elif self.model_type == 'torch' and self.torch_model:
                with torch.no_grad():
                    input_tensor = torch.from_numpy(input_data)
                    output = self.torch_model(input_tensor)
                    result = output.numpy()[0]
            else:
                return self._predict_with_algorithm(start, end, speed_multiplier)
            
            # 解析模型输出的绝对位置
            raw_positions = []
            for point in result:
                x = point[0] * 500.0
                y = point[1] * 500.0
                speed = point[3] * 3000.0 * speed_multiplier
                raw_positions.append((x, y, speed))
            
            # 获取模型预测的最终位置
            if raw_positions:
                model_final_x = raw_positions[-1][0]
                model_final_y = raw_positions[-1][1]
            else:
                return self._predict_with_algorithm(start, end, speed_multiplier)
            
            # 计算缩放因子，确保轨迹到达目标
            # 模型输出可能不准确，需要缩放到实际目标
            if abs(model_final_x) > 1 or abs(model_final_y) > 1:
                scale_x = target_dx / model_final_x if abs(model_final_x) > 1 else 1.0
                scale_y = target_dy / model_final_y if abs(model_final_y) > 1 else 1.0
            else:
                scale_x = scale_y = 1.0
            
            # 转换为增量，并应用缩放
            path = []
            last_x, last_y = 0, 0
            
            for i, (x, y, speed) in enumerate(raw_positions):
                # 应用缩放
                scaled_x = x * scale_x
                scaled_y = y * scale_y
                
                # 转换为增量
                delta_x = scaled_x - last_x
                delta_y = scaled_y - last_y
                last_x, last_y = scaled_x, scaled_y
                
                path.append((delta_x, delta_y, max(100, speed)))
            
            # 修正最后的误差
            total_dx = sum(p[0] for p in path)
            total_dy = sum(p[1] for p in path)
            error_x = target_dx - total_dx
            error_y = target_dy - total_dy
            
            # 将误差分摊到最后几个点
            if path and (abs(error_x) > 1 or abs(error_y) > 1):
                num_adjust = min(5, len(path))
                for i in range(num_adjust):
                    idx = len(path) - num_adjust + i
                    weight = (i + 1) / num_adjust
                    old_dx, old_dy, speed = path[idx]
                    path[idx] = (
                        old_dx + error_x * weight / num_adjust,
                        old_dy + error_y * weight / num_adjust,
                        speed
                    )
            
            return path
            
        except Exception as e:
            print(f"[SpeedCurvePredictor] 模型推理失败: {e}")
            import traceback
            traceback.print_exc()
            return self._predict_with_algorithm(start, end, speed_multiplier)
    
    def _predict_with_algorithm(self, start, end, speed_multiplier):
        """使用内置算法预测"""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        distance = math.sqrt(dx * dx + dy * dy)
        
        # 生成轨迹点
        path = []
        
        # 基础速度 (根据距离调整)
        base_speed = min(3000, 500 + distance * 5) * speed_multiplier
        
        for i in range(self.num_points):
            t = (i + 1) / self.num_points
            
            # 计算速度曲线
            speed = self._get_speed_at_progress(t, base_speed)
            
            # 计算位置 (使用贝塞尔曲线添加自然弯曲)
            curve_x, curve_y = self._bezier_position(t, dx, dy, distance)
            
            # 添加微小随机抖动
            jitter = distance * 0.005
            curve_x += random.uniform(-jitter, jitter)
            curve_y += random.uniform(-jitter, jitter)
            
            path.append((curve_x / self.num_points, curve_y / self.num_points, speed))
        
        # 确保最终到达目标
        self._adjust_endpoint(path, dx, dy)
        
        return path
    
    def _get_speed_at_progress(self, t, base_speed):
        """
        根据进度获取速度
        
        设计原则:
        - 起始速度不低于 base_speed * 0.6 (不要太慢)
        - 结束速度不低于 base_speed * 0.35 (保留一定速度)
        - 峰值在 30-50% 位置
        """
        # 最低速度系数
        MIN_START_FACTOR = 0.6   # 起始最低 60%
        MIN_END_FACTOR = 0.35    # 结束最低 35%
        
        if self.speed_curve == self.CURVE_FAST_SLOW:
            # FPS最佳: 快速启动 → 峰值 → 减速 → 微调
            if t < 0.1:
                # 快速启动阶段: 从60%快速上升到100%
                factor = MIN_START_FACTOR + (1.0 - MIN_START_FACTOR) * (t / 0.1)
                return base_speed * factor
            elif t < 0.5:
                # 峰值阶段: 100% ~ 130%
                progress = (t - 0.1) / 0.4
                factor = 1.0 + 0.3 * math.sin(progress * math.pi)
                return base_speed * factor
            elif t < 0.8:
                # 减速阶段: 从100%降到50%
                progress = (t - 0.5) / 0.3
                factor = 1.0 - 0.5 * progress
                return base_speed * factor
            else:
                # 微调阶段: 保持在35%~50%
                progress = (t - 0.8) / 0.2
                factor = 0.5 - 0.15 * progress
                return base_speed * max(MIN_END_FACTOR, factor)
        
        elif self.speed_curve == self.CURVE_LINEAR:
            # 线性但有起始和结束限制
            return base_speed * max(MIN_END_FACTOR, 1.0 - t * 0.3)
        
        elif self.speed_curve == self.CURVE_SLOW_FAST:
            # 稍慢启动 + 加速
            if t < 0.2:
                factor = MIN_START_FACTOR + 0.4 * (t / 0.2)
                return base_speed * factor
            else:
                factor = 1.0 + (t - 0.2) * 0.25
                return base_speed * factor
        
        elif self.speed_curve == self.CURVE_SMOOTH:
            # 平滑曲线，有最低限制
            factor = 0.5 + 0.5 * math.sin((t - 0.3) * math.pi * 0.8)
            return base_speed * max(MIN_END_FACTOR, 0.5 + 0.5 * factor)
        
        else:
            return base_speed
    
    def _bezier_position(self, t, total_dx, total_dy, distance):
        """使用贝塞尔曲线计算位置"""
        # 控制点偏移 (根据距离和随机因素)
        offset_factor = min(0.15, distance * 0.0003)
        ctrl_offset_x = total_dy * offset_factor * random.uniform(-1, 1)
        ctrl_offset_y = total_dx * offset_factor * random.uniform(-1, 1)
        
        # 控制点
        ctrl_x = total_dx * 0.5 + ctrl_offset_x
        ctrl_y = total_dy * 0.5 + ctrl_offset_y
        
        # 二次贝塞尔曲线
        x = (1-t)**2 * 0 + 2*(1-t)*t * ctrl_x + t**2 * total_dx
        y = (1-t)**2 * 0 + 2*(1-t)*t * ctrl_y + t**2 * total_dy
        
        return x, y
    
    def _adjust_endpoint(self, path, target_dx, target_dy):
        """调整路径确保到达终点"""
        if not path:
            return
        
        # 计算当前总移动量
        total_x = sum(p[0] for p in path)
        total_y = sum(p[1] for p in path)
        
        # 计算误差
        error_x = target_dx - total_x
        error_y = target_dy - total_y
        
        # 在最后几个点分摊误差
        adjust_count = min(5, len(path))
        for i in range(adjust_count):
            idx = len(path) - adjust_count + i
            weight = (i + 1) / adjust_count
            
            old_x, old_y, speed = path[idx]
            path[idx] = (
                old_x + error_x * weight / adjust_count,
                old_y + error_y * weight / adjust_count,
                speed
            )
    
    def generate(self, start, end, speed_multiplier=1.0):
        """
        生成器模式: 逐帧返回移动数据
        
        用于实时控制，支持中途取消
        
        Yields:
            (dx, dy, speed, progress) - 增量移动、速度、进度(0-1)
        """
        path = self.predict(start, end, speed_multiplier)
        
        for i, (dx, dy, speed) in enumerate(path):
            progress = (i + 1) / len(path)
            yield dx, dy, speed, progress
    
    def get_move_sequence(self, start, end, target_fps=60, speed_multiplier=1.0):
        """
        获取固定帧率的移动序列
        
        参数:
            start, end: 起点和终点
            target_fps: 目标帧率
            speed_multiplier: 速度倍数
        
        返回:
            列表 [(dx, dy), ...] 每帧的移动量
        """
        path = self.predict(start, end, speed_multiplier)
        
        if not path:
            return []
        
        # 计算总时间
        total_distance = math.sqrt((end[0]-start[0])**2 + (end[1]-start[1])**2)
        avg_speed = sum(p[2] for p in path) / len(path)
        total_time = total_distance / avg_speed if avg_speed > 0 else 0.1
        
        # 计算帧数
        num_frames = max(1, int(total_time * target_fps))
        
        # 重采样到目标帧数
        result = []
        accumulated_x, accumulated_y = 0, 0
        
        for i in range(num_frames):
            progress = (i + 1) / num_frames
            
            # 找到对应的路径点
            path_idx = int(progress * (len(path) - 1))
            
            # 计算应该到达的位置
            target_x = sum(p[0] for p in path[:path_idx+1])
            target_y = sum(p[1] for p in path[:path_idx+1])
            
            # 计算这一帧的增量
            dx = target_x - accumulated_x
            dy = target_y - accumulated_y
            accumulated_x, accumulated_y = target_x, target_y
            
            result.append((dx, dy))
        
        return result


class FPSAimPredictor(SpeedCurvePredictor):
    """
    专为FPS游戏优化的瞄准预测器
    
    特性:
    - 支持"一次定位 + 二次微调"模式
    - 自动根据距离调整速度曲线
    - 支持紧急取消和目标切换
    """
    
    def __init__(self, model_path=None):
        super().__init__(model_path, speed_curve=self.CURVE_FAST_SLOW, num_points=15)
        
        # FPS专用参数
        self.acquisition_ratio = 0.7  # 快速定位阶段占比
        self.micro_adjust_speed = 0.3  # 微调阶段速度系数
        self.overshoot_factor = 0.02   # 过冲系数
    
    def predict_aim(self, current_pos, target_pos, urgency=1.0):
        """
        预测瞄准路径
        
        参数:
            current_pos: 当前准星位置
            target_pos: 目标位置
            urgency: 紧急程度 (0.5-2.0)，越高速度越快
        
        返回:
            列表 [(dx, dy, speed, phase), ...]
            phase: 'acquisition' 或 'micro_adjust'
        """
        distance = math.sqrt(
            (target_pos[0] - current_pos[0])**2 + 
            (target_pos[1] - current_pos[1])**2
        )
        
        if distance < 1:
            return []
        
        # 根据距离调整点数
        num_points = max(5, min(25, int(distance / 20)))
        self.num_points = num_points
        
        # 获取基础路径
        base_path = self.predict(current_pos, target_pos, urgency)
        
        # 添加阶段标记
        result = []
        acquisition_end = int(len(base_path) * self.acquisition_ratio)
        
        for i, (dx, dy, speed) in enumerate(base_path):
            if i < acquisition_end:
                phase = 'acquisition'
            else:
                phase = 'micro_adjust'
                speed *= self.micro_adjust_speed
            
            result.append((dx, dy, speed, phase))
        
        # 添加过冲补偿
        if distance > 50:
            self._add_overshoot_compensation(result, distance)
        
        return result
    
    def _add_overshoot_compensation(self, path, distance):
        """添加过冲补偿 (模拟人类过冲后修正)"""
        if len(path) < 3:
            return
        
        overshoot = distance * self.overshoot_factor
        
        # 在定位阶段末尾添加轻微过冲
        acq_end = int(len(path) * self.acquisition_ratio)
        if acq_end < len(path):
            dx, dy, speed, phase = path[acq_end]
            direction = math.atan2(dy, dx)
            path[acq_end] = (
                dx + overshoot * math.cos(direction),
                dy + overshoot * math.sin(direction),
                speed,
                phase
            )
        
        # 在微调阶段修正过冲
        for i in range(acq_end + 1, min(acq_end + 3, len(path))):
            dx, dy, speed, phase = path[i]
            correction = overshoot / (i - acq_end + 1)
            direction = math.atan2(dy, dx)
            path[i] = (
                dx - correction * math.cos(direction),
                dy - correction * math.sin(direction),
                speed * 0.8,
                phase
            )


# 简化接口
def quick_predict(start, end, curve_type='fast_slow'):
    """快速预测轨迹"""
    predictor = SpeedCurvePredictor(speed_curve=curve_type)
    return predictor.predict(start, end)


def quick_aim(current, target, urgency=1.0):
    """快速获取FPS瞄准路径"""
    predictor = FPSAimPredictor()
    return predictor.predict_aim(current, target, urgency)


if __name__ == '__main__':
    # 测试
    print("=== 速度曲线预测器测试 ===\n")
    
    # 测试基础预测
    predictor = SpeedCurvePredictor()
    path = predictor.predict((0, 0), (200, 100))
    
    print(f"轨迹点数: {len(path)}")
    print("\n前5个点:")
    for i, (dx, dy, speed) in enumerate(path[:5]):
        print(f"  {i+1}: dx={dx:6.2f}, dy={dy:6.2f}, speed={speed:7.1f} px/s")
    
    print("\n后5个点:")
    for i, (dx, dy, speed) in enumerate(path[-5:]):
        print(f"  {len(path)-4+i}: dx={dx:6.2f}, dy={dy:6.2f}, speed={speed:7.1f} px/s")
    
    # 测试FPS瞄准
    print("\n=== FPS瞄准预测测试 ===\n")
    aim_predictor = FPSAimPredictor()
    aim_path = aim_predictor.predict_aim((0, 0), (150, 80), urgency=1.5)
    
    print(f"瞄准轨迹点数: {len(aim_path)}")
    for i, (dx, dy, speed, phase) in enumerate(aim_path):
        marker = "🎯" if phase == 'acquisition' else "🔧"
        print(f"  {marker} {i+1}: dx={dx:6.2f}, dy={dy:6.2f}, speed={speed:7.1f}, phase={phase}")

