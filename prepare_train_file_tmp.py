import os
import pandas as pd
from pathlib import Path

# ================= 配置区域 =================
# 这里填写你想处理的具体数据文件的绝对路径
# 例如：处理 carts 服务的延迟故障数据
SOURCE_FILE_PATH = '/root/autodl-tmp/DGERCL/dataset/sock-shop/carts_delay.csv'

# 输出目录名称
TRAIN_DIR = 'train'
TEST_DIR = 'test'
# ===========================================

def main():
    # 1. 确保输出目录存在 (如果不存在则创建)
    if not os.path.exists(TRAIN_DIR):
        os.makedirs(TRAIN_DIR)
        print(f"已创建目录: {TRAIN_DIR}")
    
    if not os.path.exists(TEST_DIR):
        os.makedirs(TEST_DIR)
        print(f"已创建目录: {TEST_DIR}")

    # 2. 检查源文件是否存在
    source_path = Path(SOURCE_FILE_PATH)
    if not source_path.exists():
        print(f"❌ 错误: 找不到文件 {SOURCE_FILE_PATH}")
        print("请检查路径是否正确，或确认是否已挂载数据盘。")
        return

    print(f"正在读取数据: {source_path.name} ...")
    
    # 3. 使用 pandas 读取 CSV 文件
    try:
        df = pd.read_csv(source_path)
    except Exception as e:
        print(f"❌ 读取 CSV 失败: {e}")
        return

    total_len = len(df)
    print(f"数据读取成功，总行数: {total_len}")

    # 4. 按照原逻辑划分数据集 (前20%作为训练集)
    # 注意：通常训练集是80%，但我是严格按照你提供的原代码逻辑(train_length = total * 0.2)来写的
    train_length = int(total_len * 0.2)

    train_data = df.iloc[:train_length]
    test_data = df.iloc[train_length:]

    # 5. 保存到 train 和 test 文件夹
    # 保持原文件名，保存为 CSV 格式
    train_output_path = Path(TRAIN_DIR) / source_path.name
    test_output_path = Path(TEST_DIR) / source_path.name

    print(f"正在写入训练集 (行数 {len(train_data)})...")
    train_data.to_csv(train_output_path, index=False)
    
    print(f"正在写入测试集 (行数 {len(test_data)})...")
    test_data.to_csv(test_output_path, index=False)

    print("-" * 30)
    print("✅ 处理完成！")
    print(f"训练集位置: {train_output_path}")
    print(f"测试集位置: {test_output_path}")

if __name__ == '__main__':
    # 检查是否安装了 pandas
    try:
        import pandas
        main()
    except ImportError:
        print("缺少 pandas 库，正在尝试安装...")
        os.system("pip install pandas")
        print("安装完成，请重新运行脚本。")