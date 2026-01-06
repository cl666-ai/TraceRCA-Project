import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import os

# 输出目录
OUTPUT_DIR = 'results_visualization'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置通用字体和风格
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False 

def draw_topology_result():
    """生成图 5-1：带有根因标记的拓扑图"""
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # 1. 定义图结构 (模拟一个电商链路)
    G = nx.DiGraph()
    edges = [
        ('User', 'Frontend'),
        ('Frontend', 'Orders'),
        ('Frontend', 'Catalogue'),
        ('Orders', 'Stock'),
        ('Orders', 'Payment'), # Payment 是根因
        ('Stock', 'DB_Stock'),
        ('Payment', 'DB_Payment')
    ]
    G.add_edges_from(edges)
    
    # 2. 节点布局 (层级布局)
    pos = {
        'User': (0.5, 1.0),
        'Frontend': (0.5, 0.8),
        'Catalogue': (0.2, 0.6),
        'Orders': (0.8, 0.6),
        'Stock': (0.6, 0.4),
        'Payment': (1.0, 0.4),
        'DB_Stock': (0.6, 0.2),
        'DB_Payment': (1.0, 0.2)
    }
    
    # 3. 设置节点颜色 (关键步骤)
    # 绿色: 正常, 橙色: 受影响(Symptom), 红色: 根因(Root Cause)
    node_colors = []
    for node in G.nodes():
        if node == 'Payment':
            node_colors.append('#FF4500') # 红 (根因)
        elif node in ['Orders', 'Frontend', 'User']:
            node_colors.append('#FFA500') # 橙 (受影响)
        else:
            node_colors.append('#90EE90') # 绿 (正常)
            
    # 4. 绘制
    # 画边
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='gray', width=1.5, arrowsize=20, arrowstyle='-|>')
    # 画点
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2800, node_color=node_colors, edgecolors='black', linewidths=1.5)
    # 画标签
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_weight='bold')
    
    # 添加图例说明
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Normal Service', markerfacecolor='#90EE90', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Affected Service (Symptom)', markerfacecolor='#FFA500', markersize=10, markeredgecolor='black'),
        Line2D([0], [0], marker='o', color='w', label='Root Cause (Identified)', markerfacecolor='#FF4500', markersize=10, markeredgecolor='black')
    ]
    ax.legend(handles=legend_elements, loc='lower left', title='Node Status')
    
    ax.set_title("Service Dependency Graph & Root Cause Localization", fontsize=14, pad=15)
    ax.axis('off')
    
    save_path = f'{OUTPUT_DIR}/Fig_5_1_Topology_Result.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 拓扑图已生成: {save_path}")

def draw_timeseries_anomaly():
    """生成图 5-2：时序异常检测图"""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # 1. 模拟数据
    np.random.seed(42)
    time = np.arange(0, 100)
    # 正常阶段 (0-40)
    normal_data = np.random.normal(loc=50, scale=5, size=40)
    # 异常阶段 (40-100): 均值突增
    abnormal_data = np.random.normal(loc=120, scale=15, size=60)
    latency = np.concatenate([normal_data, abnormal_data])
    
    # 2. 计算动态阈值 (模拟 3-Sigma)
    mean_val = 50
    std_val = 5
    upper_threshold = mean_val + 3 * std_val
    lower_threshold = mean_val - 3 * std_val
    
    # 3. 绘图
    # 正常波动范围 (阴影)
    ax.fill_between(time, lower_threshold, upper_threshold, color='skyblue', alpha=0.2, label='Normal Range (3-Sigma)')
    
    # 实际曲线
    ax.plot(time, latency, color='#1f77b4', linewidth=2, label='Real-time Latency')
    
    # 异常标记 (红色背景)
    ax.axvspan(40, 100, color='red', alpha=0.1, label='Fault Duration')
    ax.axvline(x=40, color='red', linestyle='--', linewidth=1.5)
    ax.text(42, 140, 'Fault Injected', color='red', fontweight='bold')
    
    # 装饰
    ax.set_title("Root Cause Node (Payment) - Latency Anomaly Detection", fontsize=14)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Response Time (ms)")
    ax.legend(loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    save_path = f'{OUTPUT_DIR}/Fig_5_2_TimeSeries_Anomaly.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 时序图已生成: {save_path}")

if __name__ == '__main__':
    print("🚀 开始生成第 5 章可视化图表...")
    draw_topology_result()
    draw_timeseries_anomaly()
    print(f"\n🎉 完成！请在 {OUTPUT_DIR}/ 文件夹下载图片插入论文。")