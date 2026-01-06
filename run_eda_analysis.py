import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================= 配置区域 =================

# 定义我们要寻找的目标文件（文件名特征）
# 逻辑：只要路径里包含这些关键词，就认为是我们要找的文件
SOCK_KEYWORD = 'carts_delay.csv'
MOCKER_KEYWORD = 'horae-gs-xxx-biz-didi_delay.csv' 

# 定义搜索范围 (当前目录 和 上一级目录)
SEARCH_DIRS = ['.', '..', 'dataset', '../dataset', '/root/dataset']

# 绘图设置
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams['axes.unicode_minus'] = False 

# ================= 核心函数 =================

def find_file_fuzzy(filename_keyword):
    """在所有可能的目录下递归寻找包含关键词的文件"""
    print(f"🔍 正在寻找包含 '{filename_keyword}' 的文件...")
    for search_root in SEARCH_DIRS:
        if not os.path.exists(search_root): continue
        
        # 遍历目录树
        for root, dirs, files in os.walk(search_root):
            for file in files:
                if file.endswith(filename_keyword):
                    full_path = os.path.join(root, file)
                    print(f"   ✅ 找到: {full_path}")
                    return full_path
    return None

def load_and_split_data(filepath):
    """加载并切分数据"""
    if not filepath: return None, None
    try:
        df = pd.read_csv(filepath, header=None)
        # 自动生成列名
        num_features = len(df.columns) - 3
        col_names = ['source', 'target', 'timestamp'] + [f'ft{i+3}' for i in range(num_features)]
        df.columns = col_names
        # 切分
        split_idx = int(len(df) * 0.2)
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
    except Exception as e:
        print(f"❌ 读取出错: {e}")
        return None, None

def plot_distribution(train_data, test_data, feature, label, output_dir):
    """绘制对比分布图 (修复 Warning 版)"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Feature Analysis: {feature} [{label}]', fontsize=14, fontweight='bold')

    # 1. 直方图
    sns.histplot(train_data[feature], ax=axes[0], color='skyblue', label='Normal', kde=True, stat='density')
    sns.histplot(test_data[feature], ax=axes[0], color='red', label='Abnormal', kde=True, stat='density', alpha=0.5)
    axes[0].set_title('Distribution Shift (Histogram)')
    axes[0].legend()

    # 2. 箱线图 (修复 FutureWarning: 增加 hue 和 legend=False)
    df_long = pd.concat([
        pd.DataFrame({'Val': train_data[feature], 'Status': 'Normal'}),
        pd.DataFrame({'Val': test_data[feature], 'Status': 'Abnormal'})
    ])
    sns.boxplot(data=df_long, x='Status', y='Val', hue='Status', ax=axes[1], 
                palette={'Normal': 'skyblue', 'Abnormal': 'red'}, width=0.5, legend=False)
    axes[1].set_title('Outlier Detection (Boxplot)')

    # 保存
    safe_name = label.replace(' ', '_').replace('(', '').replace(')', '')
    save_path = f"{output_dir}/{safe_name}_{feature}.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"   --> 图表已生成: {save_path}")

# ================= 主程序 =================

if __name__ == '__main__':
    OUTPUT_DIR = 'eda_images'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 模糊查找文件
    sock_path = find_file_fuzzy(SOCK_KEYWORD)
    mocker_path = find_file_fuzzy(MOCKER_KEYWORD)

    tasks = []
    if sock_path: tasks.append(('Sock-Shop', sock_path))
    else: print(f"❌ 警告: 没找到 Sock-Shop 的 {SOCK_KEYWORD}")

    if mocker_path: tasks.append(('Mocker', mocker_path))
    else: print(f"❌ 警告: 没找到 Mocker 的 {MOCKER_KEYWORD}")

    # 2. 执行分析
    for label, path in tasks:
        print(f"\n📊 正在分析: {label}")
        train, test = load_and_split_data(path)
        if train is None: continue

        # 只画前4个特征
        features = [c for c in train.columns if c.startswith('ft')][:4]
        for ft in features:
            plot_distribution(train, test, ft, label, OUTPUT_DIR)

    print(f"\n🎉 全部完成！请查看 {OUTPUT_DIR} 文件夹。")