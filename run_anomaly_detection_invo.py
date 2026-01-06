import pandas as pd
import numpy as np
import ast
from pathlib import Path
from tqdm import tqdm
import pickle

# ================= 配置区域 =================
TRAIN_FILE = 'train/carts_delay.csv'      # 历史正常数据 (用于计算均值方差)
TEST_FILE = 'test/carts_delay.csv'        # 待检测数据
FEATURE_FILE = 'selected_features.txt'    # 上一步生成的特征文件
OUTPUT_PKL = 'anomaly_result.pkl'         # 输出给下一步用的 (保留pkl格式)
OUTPUT_CSV = 'anomaly_result.csv'         # 输出给你看的
THRESHOLD = 3.0                           # 3-sigma 阈值
# ===========================================

def load_data(filepath):
    """读取 CSV 并处理表头"""
    print(f"正在读取: {filepath} ...")
    try:
        df = pd.read_csv(filepath, header=None)
        # 映射前几列
        rename_map = {0: 'source', 1: 'target', 2: 'timestamp'}
        df.rename(columns=rename_map, inplace=True)
        
        # 强制转换类型
        df['source'] = df['source'].astype(str)
        df['target'] = df['target'].astype(str)
        
        # 设置索引
        df = df.set_index(['source', 'target'], drop=False).sort_index()
        return df
    except Exception as e:
        print(f"❌ 读取失败 {filepath}: {e}")
        return None

def calculate_statistics(train_df, useful_features):
    """
    从训练集中计算每个调用边(source, target)的特征均值和标准差
    替代原代码中的 cache 文件
    """
    print("正在从训练集计算统计量 (Mean & Std)...")
    stats_cache = {}
    
    # 获取所有唯一的 source-target 对
    indices = train_df.index.unique()
    
    for idx in tqdm(indices):
        if idx not in useful_features:
            continue
            
        features = useful_features[idx]
        try:
            # 获取该组数据
            data = train_df.loc[idx, features]
            
            # 兼容性处理：如果只有一行数据，Series 转 DataFrame
            if isinstance(data, pd.Series):
                data = data.to_frame().T
                
            # 计算均值和方差
            # 增加 1e-6 防止方差为 0 导致除零错误
            mean_val = data.mean(axis=0).values
            std_val = data.std(axis=0).values
            std_val = np.maximum(std_val, 0.1) # 依照原代码逻辑，设定最小标准差
            
            stats_cache[idx] = {
                'mean': mean_val,
                'std': std_val,
                'features': features # 记录对应的特征顺序
            }
        except Exception as e:
            # print(f"计算统计量跳过 {idx}: {e}")
            pass
            
    return stats_cache

def anomaly_detection_3sigma(df, result_column, stats_cache, useful_features):
    """
    核心异常检测逻辑
    """
    print(f"开始执行 3-Sigma 异常检测 (结果列: {result_column})...")
    
    # 初始化结果列为 0 (正常)
    df[result_column] = 0.0
    
    indices = df.index.unique()
    
    for idx in tqdm(indices):
        # 如果这条边没有被选中的有用特征，或者训练集中没见过这条边
        if idx not in useful_features or idx not in stats_cache:
            continue
            
        features = useful_features[idx]
        cached_stat = stats_cache[idx]
        
        try:
            # 获取测试数据
            empirical = df.loc[idx, features]
            if isinstance(empirical, pd.Series):
                empirical = empirical.to_frame().T
            empirical_values = empirical.values
            
            mean = cached_stat['mean']
            std = cached_stat['std']
            
            # 3-Sigma 判定: |x - mean| > k * std
            # 只要有一个特征异常，就认为该次调用异常 (原代码逻辑: np.max)
            # 这里的计算是矩阵运算，对该 source-target 下的所有样本同时计算
            
            # 确保维度匹配
            if empirical_values.shape[1] != len(mean):
                continue

            z_scores = np.abs(empirical_values - mean) / std
            is_anomaly = z_scores > THRESHOLD
            
            # 汇总结果：每个样本如果任一特征异常，则标记为1
            final_predict = np.max(is_anomaly, axis=1).astype(int)
            
            # 赋值回 DataFrame
            df.loc[idx, result_column] = final_predict
            
        except Exception as e:
            # print(f"检测出错 {idx}: {e}")
            pass
            
    return df

def main():
    # 1. 加载特征文件
    if not Path(FEATURE_FILE).exists():
        print(f"❌ 找不到特征文件 {FEATURE_FILE}，请先运行 run_selecting_features.py")
        return
        
    print("加载有用特征列表...")
    with open(FEATURE_FILE, 'r') as f:
        content = f.read()
        # 使用 ast.literal_eval 安全地将字符串转为字典
        useful_features = ast.literal_eval(content)
    
    print(f"已加载 {len(useful_features)} 条边的特征配置")

    # 2. 加载数据
    train_df = load_data(TRAIN_FILE)
    test_df = load_data(TEST_FILE)
    
    if train_df is None or test_df is None:
        return

    # 3. 计算训练集统计量 (构建 Cache)
    stats_cache = calculate_statistics(train_df, useful_features)
    print(f"统计量计算完成，涵盖 {len(stats_cache)} 条调用边")

    # 4. 执行异常检测
    # 使用我们选出的特征进行检测
    test_df = anomaly_detection_3sigma(test_df, 'predict', stats_cache, useful_features)
    
    # 5. 统计结果
    anomaly_count = test_df['predict'].sum()
    total_count = len(test_df)
    print("-" * 30)
    print(f"检测完成！")
    print(f"总样本数: {total_count}")
    print(f"发现异常数: {int(anomaly_count)}")
    print(f"异常比例: {anomaly_count/total_count:.2%}")

    # 6. 保存结果
    # 保存 CSV 方便查看
    test_df.to_csv(OUTPUT_CSV)
    print(f"结果已保存 CSV: {OUTPUT_CSV}")
    
    # 保存 PKL 方便下一步程序读取
    # 下一步程序通常需要 DataFrame 对象
    with open(OUTPUT_PKL, 'wb+') as f:
        pickle.dump(test_df, f)
    print(f"结果已保存 PKL (供下一步使用): {OUTPUT_PKL}")

if __name__ == '__main__':
    main()