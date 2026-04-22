# -*- coding: utf-8 -*-
"""
MLMousePath - 机器学习鼠标轨迹生成库

增强版特性:
- 速度曲线支持
- FPS游戏专用预测器
- 可视化测试工具
- 多种速度曲线模式
"""

import os.path
from importlib.resources import files as resource_path

# 原有模块
from mlmp.predict import MLMouse, DevMLMouse

# 新增: 速度曲线模块
from mlmp.speed_curve_predict import (
    SpeedCurvePredictor,
    FPSAimPredictor,
    quick_predict,
    quick_aim
)

__all__ = [
    # 原有接口
    'mouse',
    'dev_mouse', 
    'TrainBySelf',
    
    # 新增接口
    'SpeedCurvePredictor',
    'FPSAimPredictor',
    'quick_predict',
    'quick_aim',
    'SpeedCurveTrainer',
    'visualize'
]

__version__ = '2.0.0'


# ============ 原有类 ============

class mouse:
    """原始鼠标轨迹预测器 (兼容旧版)"""
    def __init__(self, model_path: str = None, dll: bool = True):
        if model_path is None:
            dll_resource = resource_path('mlmp').joinpath('mouse.dll')
            model_path = str(dll_resource)
        self.mlmouse = MLMouse(model_path, dll)

    def mouse_output(self, start, end, absulute=False) -> list:
        return self.mlmouse.mouse_output(start, end, absulute)


class dev_mouse:
    """开发版鼠标预测器 (时间序列)"""
    def __init__(self, model_path: str = None, dll: bool = True):
        if model_path is None:
            dll_resource = resource_path('mlmp').joinpath('mouse.dll')
            model_path = str(dll_resource)
        self.mlmouse = DevMLMouse(model_path, dll)

    def mouse_output(self, start, end, absulute=False) -> list:
        return self.mlmouse.mouse_output(start, end, absulute)


class TrainBySelf:
    """自训练工具"""
    def __init__(self, dev_features: bool = False):
        self.dev_features = dev_features

    @staticmethod
    def collect_data():
        import mlmp.normal_mouse_data
        mlmp.normal_mouse_data.MouseDataCollector()

    @staticmethod
    def train():
        if os.path.exists('mouse_data.csv'):
            pass
        else:
            raise Exception('mouse_data.csv not found')
        if os.path.exists('mouse_data_test.csv'):
            pass
        else:
            raise Exception('mouse_data_test.csv not found')
        import mlmp.train
        mlmp.train.main_prog()

    def time_seq_mouse_data(self):
        import mlmp.time_seq_mouse_data
        if not self.dev_features:
            raise Exception('Dev features not enabled')
        mlmp.time_seq_mouse_data.MouseDataCollector()

    def time_seq_train(self):
        import mlmp.time_seq_train
        if not self.dev_features:
            raise Exception('Dev features not enabled')
        if os.path.exists('mouse_data_time_seq.csv'):
            pass
        else:
            raise Exception('mouse_data_time_seq.csv not found')
        if os.path.exists('mouse_data_time_seq_test.csv'):
            pass
        else:
            raise Exception('mouse_data_time_seq_test.csv not found')
        mlmp.time_seq_train.train_model()


# ============ 新增类 ============

class SpeedCurveTrainer:
    """
    速度曲线模型训练器
    
    使用方法:
    ```python
    trainer = SpeedCurveTrainer()
    trainer.collect_data()        # 收集数据 (带时间戳保存)
    trainer.collect_data()        # 可多次收集，数据会累积
    trainer.train()               # 自动加载所有数据训练
    trainer.visualize()           # 可视化测试
    ```
    """
    
    def __init__(self):
        self.data_dir = 'speed_curve_data'
        self.model_path = 'speed_curve_model.onnx'
    
    def collect_data(self, samples=100):
        """
        收集带速度曲线的训练数据
        每次收集会创建带时间戳的新文件
        
        参数:
            samples: 收集样本数量
        """
        from mlmp.speed_curve_collector import SpeedCurveCollector
        SpeedCurveCollector()
    
    def list_data(self):
        """列出所有收集的数据文件"""
        if not os.path.exists(self.data_dir):
            print(f"数据目录 {self.data_dir}/ 不存在")
            return []
        
        csv_files = sorted([
            f for f in os.listdir(self.data_dir) 
            if f.endswith('.csv') and f.startswith('mouse_data_speed')
        ])
        
        print(f"\n数据目录: {self.data_dir}/")
        print(f"共 {len(csv_files)} 个文件:\n")
        
        total_rows = 0
        for f in csv_files:
            try:
                import pandas as pd
                df = pd.read_csv(os.path.join(self.data_dir, f))
                rows = len(df)
                total_rows += rows
                print(f"  {f}: {rows} 条")
            except Exception as e:
                print(f"  {f}: 读取失败 ({e})")
        
        print(f"\n总计: {total_rows} 条数据")
        return csv_files
    
    def train(self, epochs=500, batch_size=32, test_ratio=0.2):
        """
        训练速度曲线模型
        自动加载数据目录下所有CSV文件
        
        参数:
            epochs: 训练轮数
            batch_size: 批次大小
            test_ratio: 测试集比例 (自动从数据中划分)
        """
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f'{self.data_dir}/ 目录不存在，请先收集数据')
        
        csv_files = [f for f in os.listdir(self.data_dir) if f.endswith('.csv')]
        if not csv_files:
            raise FileNotFoundError(f'{self.data_dir}/ 目录下没有数据文件')
        
        from mlmp.speed_curve_model import train_speed_curve_model
        train_speed_curve_model(
            train_data=self.data_dir,
            test_ratio=test_ratio,
            epochs=epochs,
            batch_size=batch_size,
            save_path=self.model_path
        )
    
    def visualize(self, model_path=None):
        """
        启动可视化测试工具
        
        参数:
            model_path: 模型路径，None则尝试加载默认模型
        """
        from mlmp.visualizer import SpeedCurveVisualizer
        path = model_path or (self.model_path if os.path.exists(self.model_path) else None)
        SpeedCurveVisualizer(path)


def visualize(model_path=None):
    """
    快速启动可视化工具
    
    参数:
        model_path: 可选的模型路径
    """
    from mlmp.visualizer import SpeedCurveVisualizer
    SpeedCurveVisualizer(model_path)


# ============ 便捷函数 ============

def create_fps_predictor(model_path=None):
    """
    创建FPS游戏专用预测器
    
    返回:
        FPSAimPredictor 实例
    """
    return FPSAimPredictor(model_path)


def create_predictor(model_path=None, speed_curve='fast_slow'):
    """
    创建通用轨迹预测器
    
    参数:
        model_path: 模型路径
        speed_curve: 速度曲线类型 ('fast_slow', 'linear', 'slow_fast', 'smooth')
    
    返回:
        SpeedCurvePredictor 实例
    """
    return SpeedCurvePredictor(model_path, speed_curve)
