# -*- coding: utf-8 -*-
"""
带速度曲线的鼠标数据收集器 - 连续模式
特点:
1. 点击第一个红球开始，连续收集100次
2. 每次的终点自动成为下一次的起点
3. 速度>0时才开始正式记录（排除反应时间）
"""

import os
import random
import math
import tkinter as tk
import csv
import time
from datetime import datetime
from tkinter import Label, messagebox


class SpeedCurveCollector:
    """连续模式数据收集器"""
    
    BALL_RADIUS = 25
    MIN_DISTANCE = 80
    MAX_DISTANCE = 450
    TARGET_SAMPLES = 50  # 每次测试50组
    NUM_KEYPOINTS = 20
    SPEED_THRESHOLD = 50  # 速度阈值，超过才开始记录 (px/s)
    
    # 距离分布：近距离、中距离、远距离各占一定比例
    DISTANCE_RANGES = [
        (80, 150, 0.3),    # 近距离 30%
        (150, 300, 0.4),   # 中距离 40%
        (300, 450, 0.3),   # 远距离 30%
    ]
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Speed Curve Collector - 连续模式")
        self.root.attributes('-fullscreen', True)
        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        
        # 状态变量
        self.state = 'waiting'  # waiting, ready, recording, reaction
        self.raw_path = []
        self.sample_count = 0
        self.session_started = False
        
        # 当前起点和目标
        self.current_start = None
        self.current_target = None
        
        # 反应时间统计
        self.reaction_start_time = 0
        self.reaction_times = []
        
        # 距离统计
        self.dist_stats = {'近': 0, '中': 0, '远': 0}
        
        # 初始化
        self.create_widgets()
        self.setup_file_handler()
        
        # 事件绑定
        self.canvas.bind('<Motion>', self.on_mouse_move)
        self.canvas.bind('<Button-1>', self.on_mouse_click)
        self.root.bind('<Key>', self.on_key_press)
        
        # 显示说明
        self.show_instructions()
        
        # 初始化第一个目标
        self.setup_first_target()
        
        self.root.mainloop()
    
    def show_instructions(self):
        """显示使用说明"""
        instructions = f"""
🎯 连续模式数据收集器

操作方法:
1. 点击红色球开始收集
2. 快速移动到蓝色球并点击
3. 蓝色球会变成新的红色球（新起点）
4. 新的蓝色目标会出现
5. 重复直到收集完成

特点:
- 连续 {self.TARGET_SAMPLES} 次，无需重复点击起点
- 自动排除反应时间
- 距离分布: 近(30%) + 中(40%) + 远(30%)
- 目标保持在屏幕中央区域

按 ESC 退出
        """
        messagebox.showinfo("使用说明", instructions)
    
    def create_widgets(self):
        """创建界面"""
        # 顶部信息栏
        info_frame = tk.Frame(self.root, bg='#1a1a2e', height=50)
        info_frame.pack(fill=tk.X)
        info_frame.pack_propagate(False)
        
        self.status_label = Label(
            info_frame,
            text=f"准备开始 | 目标: 0/{self.TARGET_SAMPLES}",
            font=("Consolas", 14, "bold"),
            bg='#1a1a2e',
            fg='#00ff88'
        )
        self.status_label.pack(side=tk.LEFT, padx=20, pady=10)
        
        self.speed_label = Label(
            info_frame,
            text="速度: 0 px/s | 状态: 等待开始",
            font=("Consolas", 12),
            bg='#1a1a2e',
            fg='#ffff00'
        )
        self.speed_label.pack(side=tk.RIGHT, padx=20, pady=10)
        
        # 画布
        self.canvas = tk.Canvas(
            self.root,
            width=self.screen_width,
            height=self.screen_height - 50,
            bg='#0f0f1a',
            highlightthickness=0
        )
        self.canvas.pack()
        
        # 轨迹
        self.trail_items = []
    
    def setup_file_handler(self):
        """初始化CSV文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = f"mouse_data_speed_{timestamp}.csv"
        
        self.data_dir = "speed_curve_data"
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)
        
        self.csv_path = os.path.join(self.data_dir, self.csv_path)
        
        # 写入表头
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            header = ['target_dx', 'target_dy', 'total_time', 'reaction_time']
            for i in range(self.NUM_KEYPOINTS):
                header.extend([f'x{i}', f'y{i}', f't{i}', f'speed{i}'])
            csv.writer(f).writerow(header)
        
        print(f"[数据收集] 数据将保存到: {self.csv_path}")
    
    def setup_first_target(self):
        """设置第一个目标"""
        # 起点在屏幕中央
        self.current_start = (self.screen_width // 2, self.screen_height // 2)
        self.current_target = self.generate_target_position(self.current_start)
        
        self.draw_scene()
    
    def generate_target_position(self, from_pos):
        """生成新的目标位置 - 保持居中，距离分布均匀"""
        margin = self.BALL_RADIUS + 80
        center_x = self.screen_width // 2
        center_y = self.screen_height // 2
        
        # 根据分布随机选择距离范围
        r = random.random()
        cumulative = 0
        for min_dist, max_dist, prob in self.DISTANCE_RANGES:
            cumulative += prob
            if r <= cumulative:
                distance = random.randint(min_dist, max_dist)
                break
        else:
            distance = random.randint(self.MIN_DISTANCE, self.MAX_DISTANCE)
        
        for _ in range(100):  # 最多尝试100次
            angle = random.uniform(0, 2 * math.pi)
            
            new_x = from_pos[0] + int(distance * math.cos(angle))
            new_y = from_pos[1] + int(distance * math.sin(angle))
            
            # 计算到屏幕中心的距离
            dist_to_center = math.sqrt((new_x - center_x)**2 + (new_y - center_y)**2)
            
            # 限制活动区域：到中心距离不超过屏幕宽度的35%
            max_from_center = min(self.screen_width, self.screen_height) * 0.35
            
            # 边界检查 + 居中检查
            if (margin <= new_x <= self.screen_width - margin and
                margin <= new_y <= self.screen_height - margin - 50 and
                dist_to_center <= max_from_center):
                return (new_x, new_y)
            
            # 如果位置太边缘，尝试稍微向中心拉回
            if dist_to_center > max_from_center:
                # 计算向中心的方向
                dx = center_x - new_x
                dy = center_y - new_y
                dist = math.sqrt(dx*dx + dy*dy)
                if dist > 0:
                    # 将点拉到允许范围内
                    scale = max_from_center / dist
                    new_x = center_x - int(dx * scale * 0.9)
                    new_y = center_y - int(dy * scale * 0.9)
                    
                    if (margin <= new_x <= self.screen_width - margin and
                        margin <= new_y <= self.screen_height - margin - 50):
                        return (new_x, new_y)
        
        # 如果找不到合适位置，返回屏幕中央附近
        offset = random.randint(100, 200)
        angle = random.uniform(0, 2 * math.pi)
        return (center_x + int(offset * math.cos(angle)),
                center_y + int(offset * math.sin(angle)))
    
    def draw_scene(self):
        """绘制场景"""
        self.canvas.delete('balls')
        self.canvas.delete('guide')
        
        if self.current_start and self.current_target:
            # 绘制引导线
            self.canvas.create_line(
                *self.current_start, *self.current_target,
                fill='#333344', dash=(5, 5), width=1, tags='guide'
            )
            
            # 绘制起点 (红色)
            self.draw_ball(*self.current_start, '#ff4466', 'start')
            
            # 绘制目标 (蓝色)
            self.draw_ball(*self.current_target, '#4466ff', 'target')
            
            # 计算距离和类型
            dist = math.sqrt((self.current_target[0] - self.current_start[0])**2 +
                           (self.current_target[1] - self.current_start[1])**2)
            
            # 判断距离类型
            if dist < 150:
                dist_type = "近"
                dist_color = '#88ff88'
            elif dist < 300:
                dist_type = "中"
                dist_color = '#ffff88'
            else:
                dist_type = "远"
                dist_color = '#ff8888'
            
            # 显示距离和类型
            mid_x = (self.current_start[0] + self.current_target[0]) // 2
            mid_y = (self.current_start[1] + self.current_target[1]) // 2
            self.canvas.create_text(
                mid_x, mid_y - 20,
                text=f"{dist:.0f}px [{dist_type}]",
                fill=dist_color, font=("Consolas", 11, "bold"),
                tags='guide'
            )
    
    def draw_ball(self, x, y, color, tag):
        """绘制球"""
        r = self.BALL_RADIUS
        
        # 外发光
        for i in range(3):
            expand = (3 - i) * 4
            alpha = 0.3 - i * 0.1
            self.canvas.create_oval(
                x - r - expand, y - r - expand,
                x + r + expand, y + r + expand,
                fill='', outline=color, width=2,
                tags=('balls', tag)
            )
        
        # 主体
        self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill=color, outline='white', width=2,
            tags=('balls', tag)
        )
        
        # 中心点
        self.canvas.create_oval(
            x - 3, y - 3, x + 3, y + 3,
            fill='white', outline='',
            tags=('balls', tag)
        )
    
    def on_mouse_move(self, event):
        """鼠标移动"""
        current_time = time.perf_counter() * 1000
        
        if self.state == 'reaction':
            # 等待用户开始移动
            if self.raw_path:
                last = self.raw_path[-1]
                dt = (current_time - last[2]) / 1000
                if dt > 0:
                    dist = math.sqrt((event.x - last[0])**2 + (event.y - last[1])**2)
                    speed = dist / dt
                    
                    self.speed_label.config(
                        text=f"速度: {speed:.0f} px/s | 状态: 等待移动..."
                    )
                    
                    # 速度超过阈值，开始正式记录
                    if speed > self.SPEED_THRESHOLD:
                        reaction_time = current_time - self.reaction_start_time
                        self.reaction_times.append(reaction_time)
                        
                        self.state = 'recording'
                        # 重置路径，从当前位置开始
                        self.raw_path = [(event.x, event.y, current_time)]
                        
                        self.speed_label.config(
                            text=f"速度: {speed:.0f} px/s | 🔴 记录中...",
                            fg='#ff4444'
                        )
            
            # 临时记录位置（用于计算速度）
            self.raw_path.append((event.x, event.y, current_time))
            if len(self.raw_path) > 10:
                self.raw_path = self.raw_path[-10:]  # 只保留最近10个点
        
        elif self.state == 'recording':
            # 正式记录
            self.raw_path.append((event.x, event.y, current_time))
            
            # 计算并显示速度
            if len(self.raw_path) >= 2:
                p1 = self.raw_path[-2]
                p2 = self.raw_path[-1]
                dt = (p2[2] - p1[2]) / 1000
                if dt > 0:
                    dist = math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
                    speed = dist / dt
                    self.speed_label.config(
                        text=f"速度: {speed:.0f} px/s | 🔴 记录中..."
                    )
            
            # 绘制轨迹
            if len(self.raw_path) >= 2:
                p1 = self.raw_path[-2]
                p2 = self.raw_path[-1]
                
                # 根据速度着色
                dt = (p2[2] - p1[2]) / 1000
                if dt > 0:
                    speed = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2) / dt
                    intensity = min(1.0, speed / 2500)
                    r = int(255 * intensity)
                    b = int(255 * (1 - intensity))
                    color = f'#{r:02x}88{b:02x}'
                else:
                    color = '#888888'
                
                line = self.canvas.create_line(
                    p1[0], p1[1], p2[0], p2[1],
                    fill=color, width=3, capstyle='round'
                )
                self.trail_items.append(line)
    
    def on_mouse_click(self, event):
        """鼠标点击"""
        if self.state == 'waiting':
            # 检查是否点击起点
            if self.is_clicked_ball(event, self.current_start):
                self.start_session()
        
        elif self.state in ('reaction', 'recording'):
            # 检查是否点击目标
            if self.is_clicked_ball(event, self.current_target):
                self.complete_sample()
    
    def is_clicked_ball(self, event, pos):
        """检查是否点击到球"""
        if pos is None:
            return False
        dist = math.sqrt((event.x - pos[0])**2 + (event.y - pos[1])**2)
        return dist <= self.BALL_RADIUS + 10
    
    def start_session(self):
        """开始收集会话"""
        self.session_started = True
        self.state = 'reaction'
        self.reaction_start_time = time.perf_counter() * 1000
        self.raw_path = []
        
        # 清除旧轨迹
        for item in self.trail_items:
            self.canvas.delete(item)
        self.trail_items = []
        
        # 更新起点颜色为绿色
        self.canvas.delete('start')
        self.draw_ball(*self.current_start, '#00ff88', 'start')
        
        self.status_label.config(
            text=f"收集中 | 完成: {self.sample_count}/{self.TARGET_SAMPLES}"
        )
        self.speed_label.config(
            text="速度: 0 px/s | 等待移动...",
            fg='#ffff00'
        )
    
    def complete_sample(self):
        """完成一次采样"""
        if self.state != 'recording' or len(self.raw_path) < 5:
            # 数据不足，重新开始这次
            self.state = 'reaction'
            self.reaction_start_time = time.perf_counter() * 1000
            self.raw_path = []
            return
        
        # 统计距离类型
        dist = math.sqrt((self.current_target[0] - self.current_start[0])**2 +
                        (self.current_target[1] - self.current_start[1])**2)
        if dist < 150:
            self.dist_stats['近'] += 1
        elif dist < 300:
            self.dist_stats['中'] += 1
        else:
            self.dist_stats['远'] += 1
        
        # 保存数据
        self.save_data()
        self.sample_count += 1
        
        # 清除轨迹
        for item in self.trail_items:
            self.canvas.delete(item)
        self.trail_items = []
        
        # 更新UI
        stats_str = f"近:{self.dist_stats['近']} 中:{self.dist_stats['中']} 远:{self.dist_stats['远']}"
        self.status_label.config(
            text=f"完成: {self.sample_count}/{self.TARGET_SAMPLES} | {stats_str}"
        )
        
        # 检查是否完成
        if self.sample_count >= self.TARGET_SAMPLES:
            self.finish_collection()
            return
        
        # 设置下一个目标
        # 当前目标变成新起点
        self.current_start = self.current_target
        self.current_target = self.generate_target_position(self.current_start)
        
        # 重绘场景
        self.draw_scene()
        
        # 自动开始下一次（无需再点击起点）
        self.state = 'reaction'
        self.reaction_start_time = time.perf_counter() * 1000
        self.raw_path = []
        
        # 更新起点为绿色
        self.canvas.delete('start')
        self.draw_ball(*self.current_start, '#00ff88', 'start')
        
        self.speed_label.config(
            text="速度: 0 px/s | 等待移动...",
            fg='#ffff00'
        )
    
    def save_data(self):
        """保存数据"""
        try:
            if len(self.raw_path) < 5:
                return
            
            # 计算相对坐标
            base_x, base_y, base_t = self.raw_path[0]
            
            rel_path = []
            for x, y, t in self.raw_path:
                rel_x = x - base_x
                rel_y = base_y - y  # Y轴翻转
                rel_t = t - base_t
                rel_path.append((rel_x, rel_y, rel_t))
            
            # 计算速度
            speeds = [0.0]
            for i in range(1, len(rel_path)):
                dx = rel_path[i][0] - rel_path[i-1][0]
                dy = rel_path[i][1] - rel_path[i-1][1]
                dt = (rel_path[i][2] - rel_path[i-1][2]) / 1000
                if dt > 0:
                    speed = math.sqrt(dx*dx + dy*dy) / dt
                else:
                    speed = speeds[-1]
                speeds.append(speed)
            
            # 采样关键点
            keypoints = self.sample_keypoints(rel_path, speeds)
            
            # 目标信息
            target_dx = self.current_target[0] - self.current_start[0]
            target_dy = self.current_start[1] - self.current_target[1]  # Y轴翻转
            total_time = rel_path[-1][2]
            
            # 反应时间
            reaction_time = self.reaction_times[-1] if self.reaction_times else 0
            
            # 写入CSV
            row = [target_dx, target_dy, total_time, reaction_time]
            for x, y, t, speed in keypoints:
                row.extend([x, y, t, speed])
            
            with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                csv.writer(f).writerow(row)
                
        except Exception as e:
            print(f"保存数据出错: {e}")
    
    def sample_keypoints(self, path, speeds):
        """均匀采样关键点"""
        n = len(path)
        keypoints = []
        
        if n >= self.NUM_KEYPOINTS:
            indices = [int(i * (n - 1) / (self.NUM_KEYPOINTS - 1)) 
                      for i in range(self.NUM_KEYPOINTS)]
        else:
            indices = list(range(n))
            indices.extend([n - 1] * (self.NUM_KEYPOINTS - n))
        
        for idx in indices[:self.NUM_KEYPOINTS]:
            x, y, t = path[idx]
            speed = speeds[idx] if idx < len(speeds) else 0
            keypoints.append((x, y, t, speed))
        
        return keypoints
    
    def finish_collection(self):
        """完成收集"""
        avg_reaction = sum(self.reaction_times) / len(self.reaction_times) if self.reaction_times else 0
        
        messagebox.showinfo(
            "收集完成",
            f"🎉 数据收集完成！\n\n"
            f"收集数量: {self.sample_count} 组\n"
            f"距离分布:\n"
            f"  - 近距离 (<150px): {self.dist_stats['近']} 组\n"
            f"  - 中距离 (150-300px): {self.dist_stats['中']} 组\n"
            f"  - 远距离 (>300px): {self.dist_stats['远']} 组\n\n"
            f"平均反应时间: {avg_reaction:.0f} ms\n"
            f"保存位置: {self.csv_path}"
        )
        self.root.destroy()
    
    def on_key_press(self, event):
        """按键处理"""
        if event.keysym == "Escape":
            if self.sample_count > 0:
                if messagebox.askyesno("确认", 
                    f"已收集 {self.sample_count} 组数据，确定退出吗？"):
                    self.root.destroy()
            else:
                self.root.destroy()


if __name__ == "__main__":
    SpeedCurveCollector()
