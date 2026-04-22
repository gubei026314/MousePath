# -*- coding: utf-8 -*-
"""
鼠标轨迹和速度曲线可视化工具
支持:
1. 模型预测轨迹可视化
2. 速度曲线图表
3. 实时动画演示
4. 与真实数据对比
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import math
import time
import threading
import os

try:
    import onnxruntime
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    print("警告: onnxruntime 未安装，部分功能不可用")

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib 未安装，图表功能不可用")


class SpeedCurveVisualizer:
    """轨迹和速度曲线可视化器"""
    
    def __init__(self, model_path=None):
        self.root = tk.Tk()
        self.root.title("🎯 鼠标轨迹 & 速度曲线可视化")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1e1e2e')
        
        # 使用 SpeedCurvePredictor (支持ONNX和PyTorch)
        from mlmp.speed_curve_predict import SpeedCurvePredictor
        self.predictor = SpeedCurvePredictor(model_path, speed_curve='fast_slow')
        self.model_path = model_path
        self.model_session = getattr(self.predictor, 'model_session', None)  # 兼容性
        
        # 状态
        self.start_pos = None
        self.end_pos = None
        self.predicted_path = []
        self.predicted_speeds = []
        self.animation_running = False
        
        # 创建界面
        self.create_ui()
        
        self.root.mainloop()
    
    def load_model(self, path):
        """加载模型 (支持ONNX和PyTorch)"""
        try:
            from mlmp.speed_curve_predict import SpeedCurvePredictor
            self.predictor = SpeedCurvePredictor(path)
            self.model_path = path
            self.model_session = self.predictor.model_session
            
            # 更新UI显示
            if hasattr(self, 'model_label'):
                import os
                self.model_label.config(text=os.path.basename(path))
            
            print(f"模型已加载: {path}")
            return True
        except Exception as e:
            print(f"加载模型失败: {e}")
            return False
    
    def create_ui(self):
        """创建用户界面"""
        # 主框架
        main_frame = tk.Frame(self.root, bg='#1e1e2e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧: 轨迹画布
        left_frame = tk.Frame(main_frame, bg='#1e1e2e')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 轨迹画布标题
        tk.Label(
            left_frame, text="📍 轨迹可视化", 
            font=("Segoe UI", 14, "bold"),
            bg='#1e1e2e', fg='#cdd6f4'
        ).pack(pady=(0, 5))
        
        # 轨迹画布
        self.trajectory_canvas = tk.Canvas(
            left_frame, 
            width=700, height=600,
            bg='#11111b', 
            highlightthickness=1,
            highlightbackground='#45475a'
        )
        self.trajectory_canvas.pack(fill=tk.BOTH, expand=True)
        
        # 绑定鼠标事件
        self.trajectory_canvas.bind('<Button-1>', self.on_canvas_click)
        self.trajectory_canvas.bind('<B1-Motion>', self.on_canvas_drag)
        self.trajectory_canvas.bind('<ButtonRelease-1>', self.on_canvas_release)
        
        # 右侧: 控制面板和图表
        right_frame = tk.Frame(main_frame, bg='#1e1e2e', width=450)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        right_frame.pack_propagate(False)
        
        # 控制面板
        self.create_control_panel(right_frame)
        
        # 速度曲线图表
        self.create_speed_chart(right_frame)
        
        # 信息面板
        self.create_info_panel(right_frame)
        
        # 绘制网格
        self.draw_grid()
        
        # 绘制提示
        self.draw_hint()
    
    def create_control_panel(self, parent):
        """创建控制面板"""
        panel = tk.LabelFrame(
            parent, text="⚙️ 控制面板",
            font=("Segoe UI", 11, "bold"),
            bg='#1e1e2e', fg='#cdd6f4',
            padx=10, pady=10
        )
        panel.pack(fill=tk.X, pady=(0, 10))
        
        # 模型选择
        model_frame = tk.Frame(panel, bg='#1e1e2e')
        model_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(
            model_frame, text="模型:",
            font=("Segoe UI", 10),
            bg='#1e1e2e', fg='#a6adc8'
        ).pack(side=tk.LEFT)
        
        self.model_label = tk.Label(
            model_frame, 
            text=os.path.basename(self.model_path) if self.model_path else "未加载",
            font=("Segoe UI", 10),
            bg='#1e1e2e', fg='#89b4fa'
        )
        self.model_label.pack(side=tk.LEFT, padx=5)
        
        tk.Button(
            model_frame, text="📂 加载",
            font=("Segoe UI", 9),
            bg='#45475a', fg='#cdd6f4',
            command=self.browse_model
        ).pack(side=tk.RIGHT)
        
        # 按钮区
        btn_frame = tk.Frame(panel, bg='#1e1e2e')
        btn_frame.pack(fill=tk.X, pady=10)
        
        self.predict_btn = tk.Button(
            btn_frame, text="🎯 预测轨迹",
            font=("Segoe UI", 10, "bold"),
            bg='#89b4fa', fg='#1e1e2e',
            width=12,
            command=self.predict_trajectory
        )
        self.predict_btn.pack(side=tk.LEFT, padx=2)
        
        self.animate_btn = tk.Button(
            btn_frame, text="▶️ 动画演示",
            font=("Segoe UI", 10, "bold"),
            bg='#a6e3a1', fg='#1e1e2e',
            width=12,
            command=self.animate_trajectory
        )
        self.animate_btn.pack(side=tk.LEFT, padx=2)
        
        tk.Button(
            btn_frame, text="🗑️ 清除",
            font=("Segoe UI", 10),
            bg='#f38ba8', fg='#1e1e2e',
            width=8,
            command=self.clear_canvas
        ).pack(side=tk.RIGHT, padx=2)
        
        # 参数调整
        param_frame = tk.Frame(panel, bg='#1e1e2e')
        param_frame.pack(fill=tk.X, pady=5)
        
        tk.Label(
            param_frame, text="动画速度:",
            font=("Segoe UI", 10),
            bg='#1e1e2e', fg='#a6adc8'
        ).pack(side=tk.LEFT)
        
        self.speed_scale = tk.Scale(
            param_frame, from_=0.1, to=3.0, resolution=0.1,
            orient=tk.HORIZONTAL, length=150,
            bg='#1e1e2e', fg='#cdd6f4',
            highlightthickness=0, troughcolor='#45475a'
        )
        self.speed_scale.set(1.0)
        self.speed_scale.pack(side=tk.LEFT, padx=10)
    
    def create_speed_chart(self, parent):
        """创建速度曲线图表"""
        chart_frame = tk.LabelFrame(
            parent, text="📈 速度曲线",
            font=("Segoe UI", 11, "bold"),
            bg='#1e1e2e', fg='#cdd6f4',
            padx=5, pady=5
        )
        chart_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        if HAS_MATPLOTLIB:
            # 创建matplotlib图表
            self.fig = Figure(figsize=(5, 3), facecolor='#1e1e2e')
            self.ax = self.fig.add_subplot(111)
            self.setup_chart_style()
            
            self.chart_canvas = FigureCanvasTkAgg(self.fig, chart_frame)
            self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        else:
            # 简单的Canvas替代
            self.speed_canvas = tk.Canvas(
                chart_frame, 
                width=420, height=200,
                bg='#11111b',
                highlightthickness=0
            )
            self.speed_canvas.pack(fill=tk.BOTH, expand=True)
    
    def setup_chart_style(self):
        """设置图表样式"""
        self.ax.set_facecolor('#11111b')
        self.ax.spines['bottom'].set_color('#45475a')
        self.ax.spines['top'].set_color('#45475a')
        self.ax.spines['left'].set_color('#45475a')
        self.ax.spines['right'].set_color('#45475a')
        self.ax.tick_params(colors='#a6adc8')
        self.ax.set_xlabel('进度 (%)', color='#a6adc8')
        self.ax.set_ylabel('速度 (px/s)', color='#a6adc8')
        self.ax.grid(True, alpha=0.2, color='#45475a')
    
    def create_info_panel(self, parent):
        """创建信息面板"""
        info_frame = tk.LabelFrame(
            parent, text="ℹ️ 信息",
            font=("Segoe UI", 11, "bold"),
            bg='#1e1e2e', fg='#cdd6f4',
            padx=10, pady=10
        )
        info_frame.pack(fill=tk.X)
        
        self.info_text = tk.Text(
            info_frame, 
            height=6, width=40,
            font=("Consolas", 10),
            bg='#11111b', fg='#cdd6f4',
            insertbackground='#cdd6f4',
            state=tk.DISABLED
        )
        self.info_text.pack(fill=tk.X)
        
        self.update_info("点击画布设置起点和终点\n拖动可以实时预览轨迹")
    
    def update_info(self, text):
        """更新信息文本"""
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, text)
        self.info_text.config(state=tk.DISABLED)
    
    def draw_grid(self):
        """绘制网格"""
        canvas = self.trajectory_canvas
        w = canvas.winfo_reqwidth()
        h = canvas.winfo_reqheight()
        
        # 绘制网格线
        grid_size = 50
        for x in range(0, w, grid_size):
            canvas.create_line(x, 0, x, h, fill='#313244', tags='grid')
        for y in range(0, h, grid_size):
            canvas.create_line(0, y, w, y, fill='#313244', tags='grid')
        
        # 中心十字线
        cx, cy = w // 2, h // 2
        canvas.create_line(cx, 0, cx, h, fill='#45475a', dash=(3, 3), tags='grid')
        canvas.create_line(0, cy, w, cy, fill='#45475a', dash=(3, 3), tags='grid')
    
    def draw_hint(self):
        """绘制提示文字"""
        canvas = self.trajectory_canvas
        w = canvas.winfo_reqwidth()
        h = canvas.winfo_reqheight()
        
        canvas.create_text(
            w // 2, h // 2,
            text="🖱️ 点击设置起点，拖动设置终点",
            font=("Segoe UI", 14),
            fill='#585b70',
            tags='hint'
        )
    
    def browse_model(self):
        """浏览并加载模型"""
        path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("ONNX模型", "*.onnx"), ("所有文件", "*.*")]
        )
        if path:
            if self.load_model(path):
                self.model_label.config(text=os.path.basename(path))
                messagebox.showinfo("成功", "模型加载成功!")
            else:
                messagebox.showerror("错误", "模型加载失败!")
    
    def on_canvas_click(self, event):
        """画布点击事件"""
        self.trajectory_canvas.delete('hint')
        self.trajectory_canvas.delete('trajectory')
        self.trajectory_canvas.delete('points')
        
        self.start_pos = (event.x, event.y)
        self.end_pos = None
        
        # 绘制起点
        self.draw_point(event.x, event.y, '#a6e3a1', 'start', 8)
    
    def on_canvas_drag(self, event):
        """画布拖动事件"""
        if self.start_pos:
            self.trajectory_canvas.delete('end')
            self.trajectory_canvas.delete('preview')
            
            self.end_pos = (event.x, event.y)
            
            # 绘制终点
            self.draw_point(event.x, event.y, '#f38ba8', 'end', 8)
            
            # 绘制预览线
            self.trajectory_canvas.create_line(
                *self.start_pos, *self.end_pos,
                fill='#585b70', dash=(5, 5), width=1,
                tags='preview'
            )
            
            # 更新信息
            dx = self.end_pos[0] - self.start_pos[0]
            dy = self.end_pos[1] - self.start_pos[1]
            dist = math.sqrt(dx*dx + dy*dy)
            self.update_info(f"起点: {self.start_pos}\n终点: {self.end_pos}\n距离: {dist:.1f} px")
    
    def on_canvas_release(self, event):
        """画布释放事件"""
        if self.start_pos and self.end_pos:
            # 自动预测
            self.predict_trajectory()
    
    def draw_point(self, x, y, color, tag, radius=5):
        """绘制点"""
        self.trajectory_canvas.create_oval(
            x - radius, y - radius, x + radius, y + radius,
            fill=color, outline='white', width=2,
            tags=('points', tag)
        )
    
    def predict_trajectory(self):
        """预测轨迹"""
        if not self.start_pos or not self.end_pos:
            messagebox.showwarning("提示", "请先设置起点和终点!")
            return
        
        # 使用预测器 (支持模型和内置算法)
        if hasattr(self, 'predictor') and (self.predictor.model_session or self.predictor.torch_model):
            self._predict_with_predictor()
        else:
            self.predict_with_bezier()
    
    def _predict_with_predictor(self):
        """使用SpeedCurvePredictor预测"""
        try:
            # 获取预测结果
            path_data = self.predictor.predict(self.start_pos, self.end_pos)
            
            if not path_data:
                self.predict_with_bezier()
                return
            
            # 转换为绝对坐标路径
            self.predicted_path = [self.start_pos]  # 从起点开始
            self.predicted_speeds = [100]  # 起点速度
            
            current_x, current_y = self.start_pos
            for dx, dy, speed in path_data:
                current_x += dx
                current_y += dy
                self.predicted_path.append((current_x, current_y))
                self.predicted_speeds.append(max(100, speed))
            
            # 计算最后一个预测点到终点的距离
            last_x, last_y = self.predicted_path[-1]
            end_x, end_y = self.end_pos
            remaining_dist = math.sqrt((end_x - last_x)**2 + (end_y - last_y)**2)
            
            # 如果距离较大，平滑插值到终点（而不是直接跳过去）
            if remaining_dist > 5:
                # 添加过渡点，平滑到终点
                num_transition = max(3, int(remaining_dist / 20))  # 每20像素一个过渡点
                last_speed = self.predicted_speeds[-1]
                
                for i in range(1, num_transition + 1):
                    t = i / num_transition
                    # 使用smoothstep插值
                    t_smooth = t * t * (3 - 2 * t)
                    
                    x = last_x + (end_x - last_x) * t_smooth
                    y = last_y + (end_y - last_y) * t_smooth
                    # 速度逐渐降低到微调速度
                    speed = last_speed * (1 - t_smooth * 0.7)
                    
                    self.predicted_path.append((x, y))
                    self.predicted_speeds.append(max(100, speed))
            
            # 最后确保终点在路径中
            if self.predicted_path[-1] != self.end_pos:
                self.predicted_path[-1] = self.end_pos
            
            # 插值生成更多帧 (平滑动画)
            self._interpolate_path(target_points=80)
            
            # 绘制轨迹和速度曲线
            self.draw_trajectory()
            self.draw_speed_curve()
            
            # 更新信息
            avg_speed = sum(self.predicted_speeds) / len(self.predicted_speeds)
            max_speed = max(self.predicted_speeds)
            dist = math.sqrt((self.end_pos[0]-self.start_pos[0])**2 + 
                           (self.end_pos[1]-self.start_pos[1])**2)
            self.update_info(
                f"轨迹点数: {len(self.predicted_path)}\n"
                f"平均速度: {avg_speed:.0f} px/s\n"
                f"最大速度: {max_speed:.0f} px/s\n"
                f"距离: {dist:.1f} px"
            )
            
        except Exception as e:
            print(f"预测失败: {e}")
            import traceback
            traceback.print_exc()
            self.predict_with_bezier()
    
    def _interpolate_path(self, target_points=60):
        """插值生成更多帧，使动画更平滑"""
        if len(self.predicted_path) < 2:
            return
        
        old_path = self.predicted_path
        old_speeds = self.predicted_speeds
        
        new_path = []
        new_speeds = []
        
        # 计算每段需要插入多少点
        total_segments = len(old_path) - 1
        points_per_segment = max(1, target_points // total_segments)
        
        for i in range(len(old_path) - 1):
            x1, y1 = old_path[i]
            x2, y2 = old_path[i + 1]
            s1 = old_speeds[i] if i < len(old_speeds) else old_speeds[-1]
            s2 = old_speeds[i + 1] if i + 1 < len(old_speeds) else old_speeds[-1]
            
            for j in range(points_per_segment):
                t = j / points_per_segment
                # 使用平滑插值
                t_smooth = t * t * (3 - 2 * t)  # smoothstep
                
                x = x1 + (x2 - x1) * t_smooth
                y = y1 + (y2 - y1) * t_smooth
                speed = s1 + (s2 - s1) * t_smooth
                
                new_path.append((x, y))
                new_speeds.append(speed)
        
        # 添加最后一个点
        new_path.append(old_path[-1])
        new_speeds.append(old_speeds[-1] if old_speeds else 0)
        
        self.predicted_path = new_path
        self.predicted_speeds = new_speeds
    
    def _predict_trajectory_old(self):
        """预测轨迹 (旧版本，保留兼容)"""
        if not self.start_pos or not self.end_pos:
            messagebox.showwarning("提示", "请先设置起点和终点!")
            return
        
        if not self.model_session:
            # 使用简单的贝塞尔曲线模拟
            self.predict_with_bezier()
            return
        
        try:
            # 计算相对坐标
            dx = self.end_pos[0] - self.start_pos[0]
            dy = self.start_pos[1] - self.end_pos[1]  # Y轴翻转
            
            # 估算时间 (基于距离)
            dist = math.sqrt(dx*dx + dy*dy)
            estimated_time = dist / 2.0  # 假设平均速度 2000 px/s
            
            # 模型输入
            input_data = np.array([[
                dx / 500.0,
                dy / 500.0,
                estimated_time / 500.0
            ]], dtype=np.float32)
            
            # 推理
            input_name = self.model_session.get_inputs()[0].name
            output_name = self.model_session.get_outputs()[0].name
            result = self.model_session.run([output_name], {input_name: input_data})[0][0]
            
            # 解析结果
            self.predicted_path = []
            self.predicted_speeds = []
            
            for point in result:
                x = point[0] * 500.0 + self.start_pos[0]
                y = self.start_pos[1] - point[1] * 500.0  # Y轴翻转回来
                speed = point[3] * 3000.0
                
                self.predicted_path.append((x, y))
                self.predicted_speeds.append(speed)
            
            # 绘制轨迹和速度曲线
            self.draw_trajectory()
            self.draw_speed_curve()
            
            # 更新信息
            avg_speed = sum(self.predicted_speeds) / len(self.predicted_speeds)
            max_speed = max(self.predicted_speeds)
            self.update_info(
                f"轨迹点数: {len(self.predicted_path)}\n"
                f"平均速度: {avg_speed:.0f} px/s\n"
                f"最大速度: {max_speed:.0f} px/s\n"
                f"距离: {dist:.1f} px"
            )
            
        except Exception as e:
            messagebox.showerror("错误", f"预测失败: {e}")
            self.predict_with_bezier()
    
    def predict_with_bezier(self):
        """使用贝塞尔曲线模拟轨迹 (无模型时使用)"""
        if not self.start_pos or not self.end_pos:
            return
        
        # 生成贝塞尔曲线控制点
        sx, sy = self.start_pos
        ex, ey = self.end_pos
        dist = math.sqrt((ex-sx)**2 + (ey-sy)**2)
        
        # 中间控制点 (添加随机偏移，基于距离)
        offset = min(50, dist * 0.15)
        mx = (sx + ex) / 2 + np.random.uniform(-offset, offset)
        my = (sy + ey) / 2 + np.random.uniform(-offset, offset)
        
        # 生成轨迹点 (更多点以获得平滑动画)
        self.predicted_path = []
        self.predicted_speeds = []
        num_points = 60  # 增加到60点
        
        # 基础速度根据距离调整
        base_speed = min(3000, 800 + dist * 3)
        
        for i in range(num_points):
            t = i / (num_points - 1)
            
            # 二次贝塞尔曲线
            x = (1-t)**2 * sx + 2*(1-t)*t * mx + t**2 * ex
            y = (1-t)**2 * sy + 2*(1-t)*t * my + t**2 * ey
            
            self.predicted_path.append((x, y))
            
            # 模拟FPS速度曲线 (快启动-峰值-减速)
            # 起始不低于60%，结束不低于35%
            if t < 0.1:
                # 快速启动: 60% → 100%
                speed_factor = 0.6 + 0.4 * (t / 0.1)
            elif t < 0.5:
                # 峰值阶段: 100% ~ 120%
                progress = (t - 0.1) / 0.4
                speed_factor = 1.0 + 0.2 * math.sin(progress * math.pi)
            elif t < 0.8:
                # 减速阶段: 100% → 50%
                progress = (t - 0.5) / 0.3
                speed_factor = 1.0 - 0.5 * progress
            else:
                # 微调阶段: 保持 35%~50%
                progress = (t - 0.8) / 0.2
                speed_factor = 0.5 - 0.15 * progress
            
            speed = base_speed * max(0.35, speed_factor)
            self.predicted_speeds.append(max(300, speed))
        
        self.draw_trajectory()
        self.draw_speed_curve()
        
        avg_speed = sum(self.predicted_speeds) / len(self.predicted_speeds)
        max_speed = max(self.predicted_speeds)
        self.update_info(
            f"[贝塞尔模拟]\n"
            f"轨迹点数: {len(self.predicted_path)}\n"
            f"平均速度: {avg_speed:.0f} px/s\n"
            f"最大速度: {max_speed:.0f} px/s\n"
            f"距离: {dist:.1f} px"
        )
    
    def draw_trajectory(self):
        """绘制轨迹"""
        self.trajectory_canvas.delete('trajectory')
        
        if len(self.predicted_path) < 2:
            return
        
        # 根据速度着色绘制轨迹
        max_speed = max(self.predicted_speeds) if self.predicted_speeds else 1
        
        for i in range(1, len(self.predicted_path)):
            x1, y1 = self.predicted_path[i-1]
            x2, y2 = self.predicted_path[i]
            
            # 速度映射到颜色
            speed = self.predicted_speeds[i] if i < len(self.predicted_speeds) else 0
            intensity = min(1.0, speed / max_speed)
            
            # 颜色渐变: 蓝(慢) -> 黄(中) -> 红(快)
            if intensity < 0.5:
                r = int(255 * intensity * 2)
                g = int(255 * intensity * 2)
                b = 255
            else:
                r = 255
                g = int(255 * (1 - intensity) * 2)
                b = 0
            
            color = f'#{r:02x}{g:02x}{b:02x}'
            
            self.trajectory_canvas.create_line(
                x1, y1, x2, y2,
                fill=color, width=3,
                tags='trajectory'
            )
        
        # 绘制轨迹点
        for i, (x, y) in enumerate(self.predicted_path):
            size = 3
            self.trajectory_canvas.create_oval(
                x - size, y - size, x + size, y + size,
                fill='white', outline='',
                tags='trajectory'
            )
    
    def draw_speed_curve(self):
        """绘制速度曲线"""
        if not self.predicted_speeds:
            return
        
        if HAS_MATPLOTLIB:
            self.ax.clear()
            self.setup_chart_style()
            
            # 进度百分比
            x = np.linspace(0, 100, len(self.predicted_speeds))
            
            # 绘制速度曲线
            self.ax.fill_between(x, self.predicted_speeds, alpha=0.3, color='#89b4fa')
            self.ax.plot(x, self.predicted_speeds, color='#89b4fa', linewidth=2)
            
            # 标记关键点
            max_idx = np.argmax(self.predicted_speeds)
            self.ax.scatter([x[max_idx]], [self.predicted_speeds[max_idx]], 
                           color='#f38ba8', s=50, zorder=5)
            self.ax.annotate(f'最大: {self.predicted_speeds[max_idx]:.0f}',
                            (x[max_idx], self.predicted_speeds[max_idx]),
                            textcoords="offset points", xytext=(5, 5),
                            color='#f38ba8', fontsize=8)
            
            self.ax.set_xlim(0, 100)
            self.ax.set_ylim(0, max(self.predicted_speeds) * 1.2)
            
            self.chart_canvas.draw()
        else:
            # 简单Canvas绘制
            self.draw_speed_curve_simple()
    
    def draw_speed_curve_simple(self):
        """简单Canvas绘制速度曲线"""
        canvas = self.speed_canvas
        canvas.delete('curve')
        
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        
        if w <= 1:
            w = 420
            h = 200
        
        margin = 30
        chart_w = w - margin * 2
        chart_h = h - margin * 2
        
        if not self.predicted_speeds:
            return
        
        max_speed = max(self.predicted_speeds)
        n = len(self.predicted_speeds)
        
        # 绘制坐标轴
        canvas.create_line(margin, h - margin, w - margin, h - margin, 
                          fill='#45475a', tags='curve')
        canvas.create_line(margin, margin, margin, h - margin, 
                          fill='#45475a', tags='curve')
        
        # 绘制曲线
        points = []
        for i, speed in enumerate(self.predicted_speeds):
            x = margin + (i / (n - 1)) * chart_w
            y = h - margin - (speed / max_speed) * chart_h
            points.extend([x, y])
        
        if len(points) >= 4:
            canvas.create_line(*points, fill='#89b4fa', width=2, smooth=True, tags='curve')
    
    def animate_trajectory(self):
        """动画演示轨迹"""
        if not self.predicted_path:
            messagebox.showwarning("提示", "请先预测轨迹!")
            return
        
        if self.animation_running:
            self.animation_running = False
            self.animate_btn.config(text="▶️ 动画演示")
            return
        
        self.animation_running = True
        self.animate_btn.config(text="⏹️ 停止")
        
        # 在新线程中运行动画
        threading.Thread(target=self._run_animation, daemon=True).start()
    
    def _run_animation(self):
        """运行动画 (平滑版本)"""
        self.trajectory_canvas.delete('cursor')
        self.trajectory_canvas.delete('trail')
        
        speed_multiplier = self.speed_scale.get()
        total_points = len(self.predicted_path)
        
        # 计算总时间 (基于距离和平均速度)
        if self.predicted_speeds:
            avg_speed = sum(self.predicted_speeds) / len(self.predicted_speeds)
            dist = math.sqrt((self.end_pos[0]-self.start_pos[0])**2 + 
                           (self.end_pos[1]-self.start_pos[1])**2)
            total_time = dist / max(500, avg_speed) / speed_multiplier
        else:
            total_time = 0.5 / speed_multiplier
        
        # 每帧时间 (目标60fps)
        frame_time = max(0.008, total_time / total_points)  # 最低8ms
        
        # 轨迹尾巴
        trail_points = []
        trail_length = 8  # 尾巴长度
        
        for i, (x, y) in enumerate(self.predicted_path):
            if not self.animation_running:
                break
            
            frame_start = time.perf_counter()
            
            # 更新尾巴
            trail_points.append((x, y))
            if len(trail_points) > trail_length:
                trail_points.pop(0)
            
            # 清除旧的光标和尾巴
            self.trajectory_canvas.delete('cursor')
            self.trajectory_canvas.delete('trail')
            
            # 绘制尾巴 (渐变透明效果)
            if len(trail_points) >= 2:
                for j in range(len(trail_points) - 1):
                    alpha = (j + 1) / len(trail_points)
                    width = 2 + alpha * 4
                    # 颜色从暗到亮
                    r = int(249 * alpha)
                    g = int(226 * alpha)
                    b = int(175 * alpha)
                    color = f'#{r:02x}{g:02x}{b:02x}'
                    
                    self.trajectory_canvas.create_line(
                        trail_points[j][0], trail_points[j][1],
                        trail_points[j+1][0], trail_points[j+1][1],
                        fill=color, width=width, capstyle='round',
                        tags='trail'
                    )
            
            # 绘制光标
            self.trajectory_canvas.create_oval(
                x - 8, y - 8, x + 8, y + 8,
                fill='#f9e2af', outline='white', width=2,
                tags='cursor'
            )
            
            # 更新信息 (减少更新频率)
            if i % 3 == 0 or i == total_points - 1:
                speed = self.predicted_speeds[i] if i < len(self.predicted_speeds) else 0
                progress_pct = (i + 1) / total_points * 100
                
                def update_ui(s=speed, p=progress_pct, idx=i):
                    self.update_info(
                        f"动画进度: {idx+1}/{total_points} ({p:.0f}%)\n"
                        f"当前速度: {s:.0f} px/s"
                    )
                self.root.after(0, update_ui)
            
            # 根据当前速度调整帧时间
            if i < len(self.predicted_speeds) and self.predicted_speeds[i] > 0:
                current_speed = self.predicted_speeds[i]
                # 速度越快，帧时间越短
                adaptive_frame_time = frame_time * (avg_speed / max(100, current_speed))
            else:
                adaptive_frame_time = frame_time
            
            # 精确延迟
            elapsed = time.perf_counter() - frame_start
            sleep_time = max(0.001, adaptive_frame_time - elapsed)
            time.sleep(sleep_time)
        
        self.animation_running = False
        self.root.after(0, lambda: self.animate_btn.config(text="▶️ 动画演示"))
        
        # 动画结束后清理
        time.sleep(0.3)
        self.trajectory_canvas.delete('cursor')
        self.trajectory_canvas.delete('trail')
    
    def clear_canvas(self):
        """清除画布"""
        self.trajectory_canvas.delete('trajectory')
        self.trajectory_canvas.delete('points')
        self.trajectory_canvas.delete('preview')
        self.trajectory_canvas.delete('cursor')
        
        self.start_pos = None
        self.end_pos = None
        self.predicted_path = []
        self.predicted_speeds = []
        
        self.draw_hint()
        
        if HAS_MATPLOTLIB:
            self.ax.clear()
            self.setup_chart_style()
            self.chart_canvas.draw()
        
        self.update_info("点击画布设置起点和终点\n拖动可以实时预览轨迹")


def main():
    """主函数"""
    import sys
    
    model_path = None
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    SpeedCurveVisualizer(model_path)


if __name__ == "__main__":
    main()

