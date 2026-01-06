import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ================= 配置区域 =================

# 目标文件关键词
SOCK_KEYWORD = 'carts_delay.csv'
MOCKER_KEYWORD = 'horae-gs-xxx-biz-didi_delay.csv' 

# 搜索路径
SEARCH_DIRS = ['.', '..', 'dataset', '../dataset', '/root/dataset']

# 输出目录
OUTPUT_DIR = 'multivariate_images'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 绘图设置
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams['axes.unicode_minus'] = False 

# ================= 核心函数 =================

def find_file_fuzzy(filename_keyword):
    """模糊查找文件路径"""
    print(f"🔍 正在寻找包含 '{filename_keyword}' 的文件...")
    for search_root in SEARCH_DIRS:
        if not os.path.exists(search_root): continue
        for root, dirs, files in os.walk(search_root):
            for file in files:
                if file.endswith(filename_keyword):
                    full_path = os.path.join(root, file)
                    print(f"   ✅ 找到: {full_path}")
                    return full_path
    return None

def load_data(filepath):
    """加载数据，清洗脏数据，并添加状态标签"""
    if not filepath: return None
    try:
        # 1. 读取 CSV
        df = pd.read_csv(filepath, header=None)
        
        # 2. 生成列名
        num_features = len(df.columns) - 3
        col_names = ['source', 'target', 'timestamp'] + [f'ft{i+3}' for i in range(num_features)]
        df.columns = col_names
        
        # ================== 关键修复：数据清洗 ==================
        # 找出所有特征列 (ft3, ft4...)
        feature_cols = [c for c in df.columns if c.startswith('ft')]
        
        # 强制转换为数值类型，遇到错误(如 '0.399.1') 设为 NaN
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
        # 填充 NaN 为 0，或者直接丢弃包含 NaN 的行
        # 为了保证画图不报错，这里我们用前向填充或0填充
        df[feature_cols] = df[feature_cols].fillna(0)
        # ======================================================

        # 3. 标记状态：前20%正常，后80%异常
        split_idx = int(len(df) * 0.2)
        df['Status'] = 'Abnormal'
        df.iloc[:split_idx, df.columns.get_loc('Status')] = 'Normal'
        
        return df
    except Exception as e:
        print(f"❌ 读取出错: {e}")
        return None

def plot_correlation_heatmap(df, label):
    """1. 绘制相关性热力图"""
    feature_cols = [c for c in df.columns if c.startswith('ft')]
    # 确保列存在且有方差（避免全0列导致相关性NaN）
    valid_cols = [c for c in feature_cols if df[c].std() > 0]
    
    if not valid_cols:
        print("   ⚠️ 没有有效的数值特征列，跳过热力图")
        return

    corr = df[valid_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap='coolwarm', center=0, square=True, linewidths=.5)
    plt.title(f'Feature Correlation Matrix - {label}', fontsize=15, fontweight='bold')
    
    save_path = f"{OUTPUT_DIR}/{label}_Correlation_Heatmap.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"   --> 热力图已保存: {save_path}")

def plot_scatter_relationship(df, label):
    """2. 绘制散点图 (展示 ft3 vs ft4 的关系)"""
    if 'ft3' not in df.columns or 'ft4' not in df.columns: return

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='ft3', y='ft4', hue='Status', style='Status', 
                    palette={'Normal': 'skyblue', 'Abnormal': 'red'}, alpha=0.6)
    
    plt.title(f'Bivariate Analysis: ft3 vs ft4 - {label}', fontsize=14, fontweight='bold')
    plt.xlabel('Feature 3 (Latency)')
    plt.ylabel('Feature 4 (Throughput/CPU)')
    
    save_path = f"{OUTPUT_DIR}/{label}_Scatter_ft3_ft4.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"   --> 散点图已保存: {save_path}")

def plot_grouped_barplot(df, label):
    """3. 绘制分组柱状图 (对比各特征均值)"""
    feature_cols = [c for c in df.columns if c.startswith('ft')][:8] 
    
    # 转换为长格式以便绘图
    df_long = pd.melt(df, id_vars=['Status'], value_vars=feature_cols, 
                      var_name='Feature', value_name='Value')
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_long, x='Feature', y='Value', hue='Status', 
                palette={'Normal': 'skyblue', 'Abnormal': 'lightcoral'}, ci=None)
    
    plt.title(f'Mean Value Comparison - {label}', fontsize=14, fontweight='bold')
    plt.ylabel('Mean Feature Value')
    
    save_path = f"{OUTPUT_DIR}/{label}_Grouped_Barplot.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"   --> 柱状图已保存: {save_path}")

# ================= 主程序 =================

if __name__ == '__main__':
    print(f"🚀 开始多变量关系分析 (含数据清洗)...")
    
    # 查找文件
    sock_path = find_file_fuzzy(SOCK_KEYWORD)
    mocker_path = find_file_fuzzy(MOCKER_KEYWORD)

    tasks = []
    if sock_path: tasks.append(('Sock-Shop', sock_path))
    if mocker_path: tasks.append(('Mocker', mocker_path))

    for label, path in tasks:
        print(f"\n📊 正在分析: {label}")
        
        df = load_data(path)
        if df is None: continue

        # 1. 相关性热力图
        plot_correlation_heatmap(df, label)
        
        # 2. 散点图 (ft3 vs ft4)
        plot_scatter_relationship(df, label)
        
        # 3. 分组柱状图 (均值对比)
        plot_grouped_barplot(df, label)

    print(f"\n🎉 分析完成！请查看 {OUTPUT_DIR} 文件夹。")