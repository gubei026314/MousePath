# -*- coding: utf-8 -*-
"""
MLMousePath 快速启动脚本

功能:
1. 收集带速度曲线的训练数据
2. 训练模型
3. 可视化测试
4. 测试预测功能
"""

import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_menu():
    """打印菜单"""
    print("\n" + "=" * 50)
    print("🎯 MLMousePath 速度曲线版 - 快速启动")
    print("=" * 50)
    print("\n请选择功能:\n")
    print("  1. 📊 收集训练数据 (带速度曲线)")
    print("  2. 📂 查看已收集的数据")
    print("  3. 🧠 训练模型")
    print("  4. 👁️  可视化测试")
    print("  5. 🔬 测试预测功能")
    print("  6. 🎮 FPS瞄准模式测试")
    print("  7. ❌ 退出")
    print()


def collect_data():
    """收集数据"""
    print("\n[数据收集] 启动中...")
    print("操作说明:")
    print("  - 点击红色球开始记录")
    print("  - 移动到蓝色球")
    print("  - 点击蓝色球结束记录")
    print("  - 按 ESC 退出")
    print("\n数据将保存到 speed_curve_data/ 目录，带时间戳文件名\n")
    
    from mlmp.speed_curve_collector import SpeedCurveCollector
    SpeedCurveCollector()
    
    # 显示统计
    list_data()


def list_data():
    """查看已收集的数据"""
    data_dir = "speed_curve_data"
    
    print("\n[数据统计]")
    print("-" * 50)
    
    if not os.path.exists(data_dir):
        print(f"数据目录 {data_dir}/ 不存在")
        print("请先收集数据!")
        return
    
    csv_files = sorted([
        f for f in os.listdir(data_dir) 
        if f.endswith('.csv') and f.startswith('mouse_data_speed')
    ])
    
    if not csv_files:
        print(f"数据目录 {data_dir}/ 下没有数据文件")
        return
    
    print(f"数据目录: {data_dir}/")
    print(f"文件数量: {len(csv_files)}\n")
    
    total_rows = 0
    import pandas as pd
    
    for f in csv_files:
        try:
            df = pd.read_csv(os.path.join(data_dir, f))
            rows = len(df)
            total_rows += rows
            # 从文件名提取时间戳
            timestamp = f.replace('mouse_data_speed_', '').replace('.csv', '')
            print(f"  📄 {timestamp}: {rows:4d} 条")
        except Exception as e:
            print(f"  ❌ {f}: 读取失败")
    
    print("-" * 50)
    print(f"总计: {total_rows} 条数据")
    
    if total_rows < 100:
        print(f"\n💡 建议: 收集至少 100 条数据以获得更好的训练效果")
    elif total_rows < 500:
        print(f"\n✅ 数据量适中，可以开始训练")
    else:
        print(f"\n🎉 数据量充足！")


def train_model():
    """训练模型"""
    data_dir = "speed_curve_data"
    
    # 检查数据目录
    if not os.path.exists(data_dir):
        print(f"\n❌ 错误: 数据目录 {data_dir}/ 不存在")
        print("请先收集数据!")
        return
    
    # 统计CSV文件
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and f.startswith('mouse_data_speed')]
    if not csv_files:
        print(f"\n❌ 错误: {data_dir}/ 目录下没有数据文件")
        print("请先收集数据!")
        return
    
    # 统计总数据量
    total_rows = 0
    for f in csv_files:
        try:
            import pandas as pd
            df = pd.read_csv(os.path.join(data_dir, f))
            total_rows += len(df)
        except:
            pass
    
    print(f"\n[模型训练] 数据统计:")
    print(f"  数据目录: {data_dir}/")
    print(f"  CSV文件数: {len(csv_files)}")
    print(f"  总数据条数: {total_rows}")
    
    if total_rows < 50:
        print(f"\n⚠️ 警告: 数据量较少 ({total_rows} 条)，建议收集至少 100 条数据")
        confirm = input("是否继续训练? (y/N): ").strip().lower()
        if confirm != 'y':
            return
    
    print("\n[模型训练] 启动中...")
    print("(自动从数据中划分 80% 训练集 + 20% 测试集)")
    
    try:
        epochs = int(input("\n训练轮数 (默认 200): ") or "200")
    except ValueError:
        epochs = 200
    
    try:
        test_ratio = float(input("测试集比例 (默认 0.2): ") or "0.2")
    except ValueError:
        test_ratio = 0.2
    
    from mlmp.speed_curve_model import train_speed_curve_model
    train_speed_curve_model(
        train_data=data_dir,
        test_ratio=test_ratio,
        epochs=epochs
    )
    
    print("\n[模型训练] 完成!")
    print("模型已保存到: speed_curve_model.onnx")


def visualize():
    """可视化测试"""
    print("\n[可视化] 启动中...")
    
    model_path = None
    # 优先加载ONNX模型，其次PyTorch模型
    if os.path.exists('speed_curve_model.onnx'):
        model_path = 'speed_curve_model.onnx'
        print(f"已加载ONNX模型: {model_path}")
    elif os.path.exists('best_speed_curve_model.pth'):
        model_path = 'best_speed_curve_model.pth'
        print(f"已加载PyTorch模型: {model_path}")
    else:
        print("未找到训练模型，将使用内置算法")
    
    from mlmp.visualizer import SpeedCurveVisualizer
    SpeedCurveVisualizer(model_path)


def test_prediction():
    """测试预测功能"""
    print("\n[预测测试]")
    print("-" * 40)
    
    from mlmp import SpeedCurvePredictor
    
    # 测试不同速度曲线
    curves = ['fast_slow', 'linear', 'smooth', 'slow_fast']
    
    for curve in curves:
        print(f"\n📈 速度曲线: {curve}")
        predictor = SpeedCurvePredictor(speed_curve=curve, num_points=10)
        path = predictor.predict((0, 0), (200, 100))
        
        print("  点  |   dx   |   dy   |  速度(px/s)")
        print("  " + "-" * 40)
        for i, (dx, dy, speed) in enumerate(path):
            print(f"  {i+1:2d}  | {dx:6.1f} | {dy:6.1f} | {speed:8.1f}")
        
        # 速度变化趋势
        speeds = [p[2] for p in path]
        trend = "↗️" if speeds[-1] > speeds[0] else "↘️" if speeds[-1] < speeds[0] else "→"
        print(f"\n  趋势: {speeds[0]:.0f} {trend} {speeds[-1]:.0f} px/s")


def test_fps_aim():
    """测试FPS瞄准模式"""
    print("\n[FPS瞄准测试]")
    print("-" * 40)
    
    from mlmp import FPSAimPredictor
    
    predictor = FPSAimPredictor()
    
    # 测试不同距离
    targets = [
        ((0, 0), (50, 30), "近距离"),
        ((0, 0), (150, 80), "中距离"),
        ((0, 0), (300, 150), "远距离"),
    ]
    
    for start, end, desc in targets:
        print(f"\n🎯 {desc}: {start} → {end}")
        path = predictor.predict_aim(start, end, urgency=1.0)
        
        acq_count = sum(1 for p in path if p[3] == 'acquisition')
        adj_count = len(path) - acq_count
        
        print(f"  总点数: {len(path)}")
        print(f"  定位阶段: {acq_count} 点")
        print(f"  微调阶段: {adj_count} 点")
        
        # 显示速度变化
        acq_speeds = [p[2] for p in path if p[3] == 'acquisition']
        adj_speeds = [p[2] for p in path if p[3] == 'micro_adjust']
        
        if acq_speeds:
            print(f"  定位速度: {min(acq_speeds):.0f} ~ {max(acq_speeds):.0f} px/s")
        if adj_speeds:
            print(f"  微调速度: {min(adj_speeds):.0f} ~ {max(adj_speeds):.0f} px/s")


def main():
    """主函数"""
    while True:
        print_menu()
        
        try:
            choice = input("请输入选项 (1-7): ").strip()
        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        
        if choice == '1':
            collect_data()
        elif choice == '2':
            list_data()
        elif choice == '3':
            train_model()
        elif choice == '4':
            visualize()
        elif choice == '5':
            test_prediction()
        elif choice == '6':
            test_fps_aim()
        elif choice == '7':
            print("\n👋 再见!")
            break
        else:
            print("\n❌ 无效选项，请重新输入")
        
        input("\n按 Enter 继续...")


if __name__ == '__main__':
    main()

