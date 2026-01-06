import os
import glob
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import sys

# ==================== 依赖检查 ====================
try:
    from mlxtend.frequent_patterns import fpgrowth
    from mlxtend.preprocessing import TransactionEncoder
except ImportError:
    print("❌ 缺少 mlxtend 库。请先运行: pip install mlxtend")
    sys.exit(1)

# ==================== ⚙️ 配置区域 (已修改) ====================

# 1. 选择你要跑的数据集
# DATASET_NAME = 'mocker'      # 跑 TrainTicket 时解开这行
DATASET_NAME = 'sock-shop'   # <--- 当前配置：跑 Sock-Shop

# 2. 自动生成路径 (请确保你的 dataset 文件夹下有 sock-shop 文件夹)
DATA_DIR = os.path.join('dataset', DATASET_NAME)
REPORT_FILE = f'final_report_{DATASET_NAME}.csv'

# 3. 算法参数
THRESHOLD = 3.0  # 异常检测阈值 (3-Sigma)

# ==================== 核心功能函数 ====================

def step1_load_and_preprocess(filepath):
    """预处理：读取CSV，修复列名，划分训练/测试集"""
    try:
        # 尝试读取，假设没有表头
        df = pd.read_csv(filepath, header=None)
        
        # 简单校验列数，防止读取空文件报错
        if df.shape[1] < 3:
            return None, None

        # 映射前几列: 0->source, 1->target, 2->timestamp
        rename_map = {0: 'source', 1: 'target', 2: 'timestamp'}
        df.rename(columns=rename_map, inplace=True)
        
        # 强制类型转换
        df['source'] = df['source'].astype(str)
        df['target'] = df['target'].astype(str)
        
        # 划分训练集(前20%)和测试集(后80%)
        # 注意：如果是时序数据，必须按时间切分，不能 shuffle
        split_idx = int(len(df) * 0.2)
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        return train_df, test_df
    except Exception as e:
        # print(f"  [Step 1 Error] {e}") # 调试时可打开
        return None, None

def step2_feature_selection(train_df, test_df):
    """特征选择：筛选训练集和测试集分布差异大的特征"""
    # 自动识别特征列（排除非数值列）
    exclude = ['source', 'target', 'timestamp']
    features = [c for c in train_df.columns if c not in exclude and np.issubdtype(train_df[c].dtype, np.number)]
    
    train_df = train_df.set_index(['source', 'target']).sort_index()
    test_df = test_df.set_index(['source', 'target']).sort_index()
    
    common_indices = np.intersect1d(test_df.index.unique(), train_df.index.unique())
    useful_features = defaultdict(list)
    
    # 简化的特征筛选逻辑 (Stderr Criteria)
    for idx in common_indices:
        for ft in features:
            try:
                # 获取数据，处理 Series/Scalar 差异
                ref = train_df.loc[idx, ft]
                emp = test_df.loc[idx, ft]
                
                if isinstance(ref, pd.Series): ref = ref.values
                else: ref = np.array([ref])
                if isinstance(emp, pd.Series): emp = emp.values
                else: emp = np.array([emp])

                # 简单的均值/标准差比较逻辑
                ref_mean, ref_std = np.mean(ref), np.std(ref)
                ref_std = max(ref_std, ref_mean * 0.01 + 0.01) # 避免除0
                
                ref_score = np.mean(np.abs(ref - ref_mean)) / ref_std
                emp_score = np.mean(np.abs(emp - ref_mean)) / ref_std
                
                if (emp_score - ref_score) > 1.0 * ref_score + 1.0:
                    useful_features[idx].append(ft)
            except:
                continue
    return dict(useful_features)

def step3_anomaly_detection(train_df, test_df, useful_features):
    """异常检测：3-Sigma"""
    train_df = train_df.set_index(['source', 'target']).sort_index()
    test_df = test_df.set_index(['source', 'target'], drop=False).sort_index() # drop=False保留列
    
    # 1. 计算统计量
    stats = {}
    for idx in train_df.index.unique():
        if idx not in useful_features: continue
        fts = useful_features[idx]
        try:
            data = train_df.loc[idx, fts]
            if isinstance(data, pd.Series): data = data.to_frame().T
            stats[idx] = {
                'mean': data.mean(axis=0).values,
                'std': np.maximum(data.std(axis=0).values, 0.1)
            }
        except: pass
        
    # 2. 预测
    test_df['predict'] = 0
    indices = test_df.index.unique()
    
    for idx in indices:
        if idx not in stats: continue
        try:
            fts = useful_features[idx]
            data = test_df.loc[idx, fts]
            if isinstance(data, pd.Series): data = data.to_frame().T
            
            mean, std = stats[idx]['mean'], stats[idx]['std']
            z_scores = np.abs(data.values - mean) / std
            
            # 只要有一个特征超标就算异常
            is_anomaly = np.max(z_scores > THRESHOLD, axis=1).astype(int)
            test_df.loc[idx, 'predict'] = is_anomaly
        except: pass
        
    return test_df

def step4_root_cause_analysis(df):
    """根因定位：关联规则挖掘 (Association Rule Mining)"""
    # 确保有 trace_id，没有则用索引
    if 'trace_id' not in df.columns:
        df['trace_id'] = df.index
        
    # 只需要异常数据参与挖掘
    # 筛选预测为 1 的行
    anomalies = df[df['predict'] == 1]
    
    if len(anomalies) == 0:
        return "Normal", 0.0

    # 将每行看作一个事务: [Source服务, Target服务]
    dataset = []
    for _, row in anomalies.iterrows():
        txn = [str(row['source']), str(row['target'])]
        # 过滤掉网关等干扰项 (根据实际情况调整)
        txn = [item for item in txn if item not in ['gateway', 'nan', 'user']]
        if txn:
            dataset.append(txn)
            
    if not dataset:
        return "No Valid Items", 0.0

    # FP-Growth 算法
    try:
        te = TransactionEncoder()
        te_ary = te.fit_transform(dataset)
        df_trans = pd.DataFrame(te_ary, columns=te.columns_)
        
        # 挖掘频繁项集
        frequent = fpgrowth(df_trans, min_support=0.1, use_colnames=True)
        
        if len(frequent) == 0:
            return "No Pattern", 0.0
            
        # 简单的打分：支持度越高，嫌疑越大
        # 优先找出长度为1的项（单个服务故障），按支持度排序
        frequent['length'] = frequent['itemsets'].apply(lambda x: len(x))
        single_items = frequent[frequent['length'] == 1].sort_values('support', ascending=False)
        
        if len(single_items) > 0:
            top_item = list(single_items.iloc[0]['itemsets'])[0]
            score = single_items.iloc[0]['support']
            return top_item, score
        else:
            # 如果都是组合项，取支持度最高的组合里的第一个
            top_item = list(frequent.sort_values('support', ascending=False).iloc[0]['itemsets'])[0]
            return top_item, frequent.iloc[0]['support']
    except Exception as e:
        return "Mining Error", 0.0

# ==================== 主程序 ====================

def main():
    print(f"🔧 当前配置数据集: {DATASET_NAME}")
    print(f"📂 数据目录: {DATA_DIR}")
    
    # 0. 检查路径
    if not os.path.exists(DATA_DIR):
        print(f"❌ 错误: 找不到目录 {DATA_DIR}")
        print(f"   请检查 dataset 文件夹下是否有 {DATASET_NAME} 文件夹。")
        sys.exit(1)

    # 1. 获取所有csv文件
    files = glob.glob(os.path.join(DATA_DIR, '*.csv'))
    # 排除子目录里的文件
    files = [f for f in files if os.path.isfile(f)]
    
    if len(files) == 0:
        print(f"❌ 错误: 在 {DATA_DIR} 下没找到 .csv 文件！")
        sys.exit(1)
        
    print(f"🚀 准备开始批量处理，共发现 {len(files)} 个实验文件...\n")
    
    results = []
    
    # 进度条循环
    for filepath in tqdm(files, desc="Processing"):
        filename = os.path.basename(filepath)
        
        # Step 1: 预处理
        train, test = step1_load_and_preprocess(filepath)
        if train is None: 
            # print(f"Skipping {filename} (Empty or Invalid)")
            continue
        
        # Step 2: 特征选择
        feats = step2_feature_selection(train, test)
        if not feats:
            results.append({'File': filename, 'RootCause': 'No Feats', 'Score': 0})
            continue
            
        # Step 3: 异常检测
        result_df = step3_anomaly_detection(train, test, feats)
        anomaly_count = result_df['predict'].sum()
        
        # Step 4: 根因定位
        if anomaly_count > 0:
            rc, score = step4_root_cause_analysis(result_df)
        else:
            rc, score = "Normal", 0.0
            
        results.append({
            'File': filename,
            'Anomalies': anomaly_count,
            'RootCause': rc,
            'Score': round(score, 4)
        })
        
    # 保存结果
    if len(results) > 0:
        res_df = pd.DataFrame(results)
        res_df.to_csv(REPORT_FILE, index=False)
        
        print("\n" + "="*50)
        print("✅ 批量实验完成！")
        print(f"📂 结果已保存至: {REPORT_FILE}")
        print("="*50)
        # 打印前20行预览
        print(res_df.head(20).to_string()) 
    else:
        print("\n⚠️ 警告: 没有产生任何结果，请检查数据文件格式。")

if __name__ == '__main__':
    main()