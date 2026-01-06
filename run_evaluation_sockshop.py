import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import sys

# ================= 配置区域 =================
REPORT_FILE = 'final_report.csv'

# ⚠️ 针对 Sock-Shop 的 ID 映射字典
# 注意：这里的 ID (0,1,2...) 取决于你的图构建顺序。
# 如果你运行后发现全是 Wrong_Prediction，需要去 final_report.csv 里看看 RootCause 是几号，
# 然后反推它是哪个服务。
# 下面是一个通用的 Sock-Shop 拓扑映射猜测：
ID_TO_NAME = {
    '0': 'front-end',
    '1': 'orders',
    '2': 'catalogue',
    '3': 'user',
    '4': 'carts',
    '5': 'shipping',
    '6': 'payment',
    '7': 'queue-master',
    '8': 'rabbitmq',
    # 如果你的图里有更多节点，继续添加...
}
# ===========================================

def main():
    print(f"正在读取 {REPORT_FILE} ...")
    try:
        df = pd.read_csv(REPORT_FILE)
    except FileNotFoundError:
        print("❌ 找不到 final_report.csv，请先运行 run_batch_all.py (记得把配置改成 sock-shop)")
        sys.exit(1)

    # 1. 提取真实标签 (Sock-Shop 的文件名通常很简单)
    # 比如 'carts_delay.csv' -> 'carts'
    def extract_service_name(filename):
        name = filename.replace('.csv', '')
        # 针对 sock-shop 的命名习惯，通常是 服务名_故障类型
        # 例如 carts_cpu, orders_delay
        if '_' in name:
            return name.rsplit('_', 1)[0]
        return name

    df['True_Service_Name'] = df['File'].apply(extract_service_name)
    
    # 2. 处理预测标签
    def clean_pred_id(val):
        val = str(val)
        if val.isdigit() or (val.replace('.','',1).isdigit()):
            return str(int(float(val))) 
        return 'Unknown'

    df['Pred_ID'] = df['RootCause'].apply(clean_pred_id)
    
    # 核心映射
    df['Pred_Service_Name'] = df['Pred_ID'].map(ID_TO_NAME).fillna('Wrong_Prediction')

    # 3. 打印对照表
    print("\n=== Sock-Shop 对照预览 (前15行) ===")
    print(df[['File', 'True_Service_Name', 'Pred_ID', 'Pred_Service_Name', 'Score']].head(15).to_string())

    # 4. 评估
    y_true = df['True_Service_Name']
    y_pred = df['Pred_Service_Name']

    print("\n" + "="*60)
    print("📊 整体评估结果 (Sock-Shop 数据集)")
    print("="*60)
    
    acc = accuracy_score(y_true, y_pred)
    print(f"总准确率 (Accuracy): {acc:.4f}")

    # 生成详细报告
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    
    print("\n📋 各服务详细指标:")
    print(report_df.sort_values(by='f1-score', ascending=False).head(15).to_string())

if __name__ == '__main__':
    main()