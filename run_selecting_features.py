import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
from pathlib import Path

# ================= 配置区域 =================
HISTORY_FILE = 'train/carts_delay.csv' 
INPUT_FILE = 'test/carts_delay.csv'
OUTPUT_FILE = 'selected_features.txt'
# ===========================================

def stderr_criteria(empirical, reference, threshold):
    empirical, reference = np.array(empirical), np.array(reference)
    if len(reference) == 0 or len(empirical) == 0: return False
    
    historical_mean, historical_std = np.mean(reference), np.std(reference)
    historical_std = np.maximum(historical_std, historical_mean * 0.01 + 0.01)
    
    ref_ratio = np.mean(np.abs(reference - historical_mean)) / historical_std
    emp_ratio = np.mean(np.abs(empirical - historical_mean)) / historical_std
    return (emp_ratio - ref_ratio) > threshold * ref_ratio + 1.0

def selecting_feature_main():
    history_path = Path(HISTORY_FILE)
    input_path = Path(INPUT_FILE)
    output_path = Path(OUTPUT_FILE)

    if not history_path.exists() or not input_path.exists():
        print(f"❌ 错误：找不到文件，请检查路径。")
        return

    print("正在加载数据 (模式: 无表头)...")
    try:
        # ========================================================
        # 核心修改：header=None 表示没有标题行
        # 我们手动指定前几列的含义
        # ========================================================
        history_df = pd.read_csv(history_path, header=None)
        input_df = pd.read_csv(input_path, header=None)

        # 定义列名映射字典
        # 假设数据格式是：0:source, 1:target, 2:timestamp, 3...:特征
        # 这是 TraceRCA 数据集的常见结构
        rename_map = {0: 'source', 1: 'target', 2: 'timestamp'}
        
        # 重命名列
        history_df.rename(columns=rename_map, inplace=True)
        input_df.rename(columns=rename_map, inplace=True)

        print("✅ 已手动修复列名，前几列识别为: source, target, timestamp")

    except Exception as e:
        print(f"❌ 读取数据失败: {e}")
        return

    # 识别特征列（排除掉我们要用的 source, target, timestamp）
    exclude_cols = ['source', 'target', 'timestamp']
    # 筛选出所有数值类型的列作为特征
    feature_names = [c for c in history_df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    
    print(f"✅ 自动识别到 {len(feature_names)} 个特征列")

    # 统一数据类型，防止索引报错
    for df in [history_df, input_df]:
        df['source'] = df['source'].astype(str)
        df['target'] = df['target'].astype(str)

    # 设置索引
    history_df = history_df.set_index(['source', 'target']).sort_index()
    input_df = input_df.set_index(['source', 'target']).sort_index()

    common_indices = np.intersect1d(input_df.index.unique(), history_df.index.unique())
    useful_features_dict = defaultdict(list)
    
    print(f"开始分析 {len(common_indices)} 条调用边...")

    fisher_threshold = 1.0
    
    with tqdm(total=len(common_indices) * len(feature_names)) as pbar:
        for (source, target) in common_indices:
            for feature in feature_names:
                try:
                    emp_vals = input_df.loc[(source, target), feature]
                    ref_vals = history_df.loc[(source, target), feature]
                    
                    if isinstance(emp_vals, pd.Series): emp_vals = emp_vals.values
                    else: emp_vals = np.array([emp_vals])
                        
                    if isinstance(ref_vals, pd.Series): ref_vals = ref_vals.values
                    else: ref_vals = np.array([ref_vals])

                    # 简单的排序后比较分布
                    empirical = np.sort(emp_vals)
                    reference = np.sort(ref_vals)

                    if stderr_criteria(empirical, reference, fisher_threshold):
                        useful_features_dict[(source, target)].append(feature)
                        
                except Exception:
                    pass
                pbar.update(1)

    print(f"分析完成，找到有用特征的边数: {len(useful_features_dict)}")
    with open(output_path, 'w+') as f:
        print(dict(useful_features_dict), file=f)
    print(f"✅ 结果已保存至: {output_path.absolute()}")

if __name__ == '__main__':
    selecting_feature_main()