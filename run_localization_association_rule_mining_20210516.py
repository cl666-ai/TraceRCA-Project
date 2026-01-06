import time
from collections import defaultdict
import pickle
from functools import lru_cache, reduce
from pathlib import Path
from typing import List, FrozenSet
import numpy as np
import pandas as pd
import sys

# ================= 配置区域 =================
INPUT_FILE = 'anomaly_result.pkl'       # 输入文件
OUTPUT_FILE = 'root_cause_results.txt'  # 输出结果
PREDICT_COLUMN = 'predict'              # 标签列
MIN_SUPPORT = 0.01                      # 最小支持度
TOP_K_PATTERNS = 50                     # 分析模式数量
# ===========================================

# 检查依赖
try:
    from mlxtend.frequent_patterns import fpgrowth
    from mlxtend.preprocessing import TransactionEncoder
except ImportError:
    print("❌ 缺少 mlxtend 库。请先运行: pip install mlxtend")
    sys.exit(1)

class ItemsetHandler:
    def __init__(self, data: pd.DataFrame, **kwargs):
        print("正在构建事务项集 (Itemsets)...")
        trace_ids, itemsets = self.gen_itemsets(data, **kwargs)
        self.trace_ids = trace_ids
        self.itemsets = itemsets
        
        # 获取所有涉及的服务节点
        self.items = reduce(lambda a, b: a | b, map(lambda x: x[0], self.itemsets)) \
                     - kwargs.get("forbidden_names", frozenset())

        item2trace_id_sets = defaultdict(set)
        item2abnormal_trace_id_sets = defaultdict(set)
        
        for trace_id, (node_set, label) in zip(trace_ids, self.itemsets):
            for _item in node_set:
                item2trace_id_sets[_item].add(trace_id)
            if label:
                for _item in node_set:
                    item2abnormal_trace_id_sets[_item].add(trace_id)

        self._traces_containing_item = {key: frozenset(value) for key, value in item2trace_id_sets.items()}
        self._abnormal_traces_containing_item = {
            key: frozenset(value) for key, value in item2abnormal_trace_id_sets.items()
        }

        self.p_b = len(list(filter(lambda x: bool(x[1]), self.itemsets))) / len(self.itemsets)
        
        print("正在挖掘频繁模式 (FP-Growth)...")
        self.p_a_given_b, self.frequent_patterns = self._frequent_pattern_on_abnormal(**kwargs)
        self.p_b_given_a = self._get_confidence()

    def _frequent_pattern_on_abnormal(self, **kwargs):
        min_support_rate = kwargs.get("min_support_rate", 0.1)
        abnormal_itemsets = list(map(lambda x: x[0], filter(lambda x: bool(x[1]), self.itemsets)))
        
        if not abnormal_itemsets:
            print("⚠️ 警告: 没有发现异常Trace，无法挖掘模式。")
            return {}, []

        te = TransactionEncoder()
        # 核心修复：fit前确保数据都是字符串
        te_ary = te.fit_transform(abnormal_itemsets)
        df = pd.DataFrame(te_ary, columns=te.columns_)
        
        ret = fpgrowth(df, min_support=min_support_rate, use_colnames=True)
        p_a_given_b, frequent_itemsets = ret.support.values, ret.itemsets.values
        return {
            k: v for k, v in zip(frequent_itemsets, p_a_given_b)
        }, frequent_itemsets

    def _get_confidence(self):
        confidence = {}
        for itemset in self.frequent_patterns:
            all_idx = self.traces_containing_pattern(itemset)
            abnormal_idx = self.abnormal_traces_containing_pattern(itemset)
            if len(all_idx) > 0:
                confidence[itemset] = len(abnormal_idx) / len(all_idx)
            else:
                confidence[itemset] = 0.0
        return confidence

    def traces_containing_item(self, item: str):
        return self._traces_containing_item.get(item, frozenset())

    def abnormal_traces_containing_item(self, item: str):
        return self._abnormal_traces_containing_item.get(item, frozenset())

    @lru_cache(maxsize=None)
    def traces_containing_pattern(self, pattern: FrozenSet[str]):
        if not pattern: return frozenset()
        return reduce(lambda a, b: a & b, map(self.traces_containing_item, pattern))

    @lru_cache(maxsize=None)
    def abnormal_traces_containing_pattern(self, pattern: FrozenSet[str]):
        if not pattern: return frozenset()
        return reduce(lambda a, b: a | b, map(self.abnormal_traces_containing_item, pattern)) \
               & self.traces_containing_pattern(pattern)

    @staticmethod
    def gen_itemsets(data: pd.DataFrame, **kwargs):
        predict_column = kwargs.get("predict_column", "predict")
        source_column = kwargs.get("source_column", "source")
        target_column = kwargs.get("target_column", "target")
        trace_id_column = kwargs.get("trace_id_column", "trace_id")
        forbidden_names = kwargs.get("forbidden_names", frozenset())

        trace_group = data.groupby(trace_id_column)
        trace_predict_ans = trace_group[predict_column].max()
        
        node_sets = list(
            frozenset(a | b) - forbidden_names
            for a, b in zip(trace_group[target_column].apply(set), trace_group[source_column].apply(set))
        )
        node_sets = list(zip(node_sets, trace_predict_ans))
        return list(trace_group.groups.keys()), node_sets


class TraceRCA:
    def __call__(self, input_file: pd.DataFrame, **kwargs) -> List[str]:
        predict_column = kwargs.get("predict_column", "predict")
        k = kwargs.get("k", 100)

        # 确保预测列是布尔值
        input_file[predict_column] = input_file[predict_column].astype("bool")
        
        itemset_handler = ItemsetHandler(input_file, **kwargs)

        if len(itemset_handler.frequent_patterns) <= 0:
            print("❌ 未发现频繁模式，无法定位根因。")
            return []

        @lru_cache(maxsize=None)
        def jaccard_similarity(_itemset):
            p_a_given_b = itemset_handler.p_a_given_b[_itemset]
            p_b_given_a = itemset_handler.p_b_given_a[_itemset]
            denominator = 1 / np.maximum(p_a_given_b, 1e-4) + 1 / np.maximum(p_b_given_a, 1e-4) - 1
            return 1 / denominator

        pattern_scores = {
            pattern: jaccard_similarity(pattern) for pattern in itemset_handler.frequent_patterns
        }
        
        sorted_patterns = sorted(pattern_scores.keys(), key=lambda x: pattern_scores[x], reverse=True)
        top_patterns = sorted_patterns[:k]
        
        item_ret = defaultdict(lambda: {"score": -1, "pattern": frozenset()})
        
        for pattern in top_patterns:
            if len(pattern) == 0: continue
            score = pattern_scores[pattern]
            for item in pattern:
                if score > item_ret[item]["score"]:
                    item_ret[item] = {"score": score, "pattern": pattern}

        ret = sorted(
            itemset_handler.items,
            key=lambda _item: item_ret[_item]["score"],
            reverse=True,
        )
        
        print("\n" + "="*60)
        print(f"{'Ranking':<8} | {'Service Name (Encoded)':<25} | {'Root Cause Score':<15}")
        print("-" * 60)
        
        results_txt = []
        for i, item in enumerate(ret[:15]): 
            score = item_ret[item]['score']
            if score <= 0: continue
            print(f"Top {i+1:<4} | {str(item):<25} | {score:.4f}")
            results_txt.append(f"{item},{score}")
            
        print("="*60 + "\n")
        return results_txt


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        print(f"❌ 找不到文件 {INPUT_FILE}。请确保 run_anomaly_detection_invo.py 已成功运行。")
        return

    print(f"正在读取 {INPUT_FILE} ...")
    with open(input_path, 'rb') as f:
        df = pickle.load(f)

    print(f"数据加载成功，行数: {len(df)}")
    
    # 移除之前的错误重命名逻辑
    # 确保关键列存在且为字符串类型，防止 TypeError
    
    if 'source' in df.columns:
        df['source'] = df['source'].astype(str)
    if 'target' in df.columns:
        df['target'] = df['target'].astype(str)
        
    # 处理 Trace ID
    # 如果没有 trace_id 列，我们用索引生成一个假的 (每行一个Trace)
    # 这样虽然失去了Trace聚合能力，但能保证代码跑通并分析单次调用的频繁项
    if 'trace_id' not in df.columns:
        print("⚠️ 未检测到 trace_id 列，正在使用行索引作为虚拟 Trace ID...")
        df['trace_id'] = df.index
    
    print(f"列结构确认: {list(df.columns)}")

    tracerca = TraceRCA()
    
    # 运行算法
    results = tracerca(
        df,
        min_support_rate=MIN_SUPPORT,
        k=TOP_K_PATTERNS,
        predict_column=PREDICT_COLUMN,
        trace_id_column='trace_id',
        source_column='source',
        target_column='target',
        forbidden_names=frozenset({"gateway", "nan"}) 
    )

    with open(OUTPUT_FILE, 'w') as f:
        f.write('\n'.join(results))
    print(f"✅ 根因分析完成！结果已保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()