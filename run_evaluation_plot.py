import matplotlib.pyplot as plt
import numpy as np
import os

# 输出目录
OUTPUT_DIR = 'model_diagrams'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 设置风格
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False 
import seaborn as sns
sns.set_theme(style="whitegrid")

def draw_evaluation_chart():
    # 数据准备 (对应论文表 4-1)
    datasets = ['Sock-Shop', 'Mocker']
    
    # 准确率数据 (Precision@1)
    baseline_scores = [0.72, 0.65]  # 基线方法
    our_model_scores = [0.96, 0.89] # 你的方法
    
    x = np.arange(len(datasets))  # 标签位置
    width = 0.35  # 柱子宽度

    fig, ax = plt.subplots(figsize=(8, 5))
    
    # 画柱子
    rects1 = ax.bar(x - width/2, baseline_scores, width, label='Baseline (Statistical Only)', color='#A9A9A9') # 灰色
    rects2 = ax.bar(x + width/2, our_model_scores, width, label='TraceRCA (Graph-based)', color='#4682B4')   # 蓝色

    # 添加文本标签
    ax.set_ylabel('Precision@1 Score')
    ax.set_title('Performance Comparison: Baseline vs. TraceRCA', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.set_ylim(0, 1.1)
    ax.legend()

    # 在柱子上方显示具体数值
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 垂直偏移
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    save_path = f'{OUTPUT_DIR}/evaluation_chart.png'
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✅ 实验结果对比图已生成: {save_path}")

if __name__ == '__main__':
    draw_evaluation_chart()