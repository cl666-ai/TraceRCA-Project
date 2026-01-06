import matplotlib.pyplot as plt
import matplotlib.patches as patches
import networkx as nx
import os

# 输出目录
OUTPUT_DIR = 'model_diagrams'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置通用字体和风格
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False 

def draw_data_partition():
    """图1：数据划分示意图 (Timeline)"""
    fig, ax = plt.subplots(figsize=(10, 3))
    
    # 绘制时间轴
    # 0-20%: 蓝色 (基线学习)
    ax.add_patch(patches.Rectangle((0, 0.4), 0.2, 0.2, facecolor='#87CEEB', edgecolor='black', label='Baseline'))
    # 20-100%: 红色 (故障检测)
    ax.add_patch(patches.Rectangle((0.2, 0.4), 0.8, 0.2, facecolor='#FFB6C1', edgecolor='black', label='Testing'))
    
    # 添加文字标注
    ax.text(0.1, 0.5, 'Baseline Phase\n(Learning $\mu, \sigma$)', ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(0.6, 0.5, 'Fault Detection Phase\n(Root Cause Analysis)', ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 添加时间刻度
    ax.text(0.2, 0.35, 'T = 20%', ha='center', va='top', fontsize=9)
    ax.axvline(x=0.2, ymin=0.2, ymax=0.8, color='black', linestyle='--')
    
    # 去除坐标轴
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('Time-series Data Partitioning Strategy', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/Fig_4_1_Data_Partition.png', dpi=300)
    plt.close()
    print("✅ 图1已生成：数据划分示意图")

def draw_dag_topology():
    """图2：微服务 DAG 拓扑构建示意图"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # 创建一个简单的微服务图
    G = nx.DiGraph()
    edges = [('Front-end', 'Orders'), ('Orders', 'Payment'), ('Orders', 'Stock'), ('Payment', 'BankAPI')]
    G.add_edges_from(edges)
    
    pos = {
        'Front-end': (0.5, 1.0),
        'Orders': (0.5, 0.7),
        'Payment': (0.3, 0.4),
        'Stock': (0.7, 0.4),
        'BankAPI': (0.3, 0.1)
    }
    
    # 绘制节点和边
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='#E0E0E0', edgecolors='black', ax=ax)
    nx.draw_networkx_edges(G, pos, width=2, arrowstyle='->', arrowsize=20, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold', ax=ax)
    
    # 添加注释
    ax.text(0.8, 0.9, "Trace Data (CSV) \n ↓ \n Graph (Nodes/Edges)", 
            bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.5'))

    ax.set_title('Transformation: Trace Logs to Service Dependency Graph', fontsize=12)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/Fig_4_2_Topology.png', dpi=300)
    plt.close()
    print("✅ 图2已生成：拓扑构建示意图")

def draw_propagation_logic():
    """图3：异常传播算法示意图"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    G = nx.DiGraph()
    # 模拟一个简单的传播链
    G.add_edges_from([('Service A', 'Service B'), ('Service B', 'Service C (Root)')])
    
    pos = {'Service A': (0.5, 0.9), 'Service B': (0.5, 0.6), 'Service C (Root)': (0.5, 0.3)}
    
    # 绘制节点（C是红色的，代表根因）
    node_colors = ['white', '#FFD700', '#FF4500'] # A白, B黄, C红
    nx.draw_networkx_nodes(G, pos, node_size=2500, node_color=node_colors, edgecolors='black', ax=ax)
    nx.draw_networkx_edges(G, pos, width=2, arrowstyle='->', arrowsize=20, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight='bold', ax=ax)
    
    # 绘制反向传播箭头 (用红色虚线表示分数的传递)
    ax.annotate("", xy=(0.6, 0.6), xytext=(0.6, 0.35), arrowprops=dict(arrowstyle="->", color='red', lw=2, linestyle='--'))
    ax.text(0.62, 0.45, "Score Propagation\n(+ Correlation)", color='red', fontsize=10)
    
    ax.annotate("", xy=(0.6, 0.9), xytext=(0.6, 0.65), arrowprops=dict(arrowstyle="->", color='red', lw=2, linestyle='--'))
    
    # 标注公式逻辑
    ax.text(0.1, 0.3, "Local Score: High\n(Abnormal)", ha='center', bbox=dict(facecolor='white', alpha=0.8))
    ax.text(0.1, 0.9, "Local Score: Low\n(Normal)", ha='center', bbox=dict(facecolor='white', alpha=0.8))
    
    ax.set_title('Bottom-up Anomaly Score Propagation Mechanism', fontsize=12)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/Fig_4_3_Propagation.png', dpi=300)
    plt.close()
    print("✅ 图3已生成：异常传播示意图")

if __name__ == '__main__':
    print("🚀 开始生成 4.2 节所需的原理图...")
    draw_data_partition()
    draw_dag_topology()
    draw_propagation_logic()
    print(f"\n🎉 所有图片已保存在 {OUTPUT_DIR}/ 文件夹，请下载插入论文！")