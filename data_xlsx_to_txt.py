import pandas as pd
import re

# 读取Excel文件
file_path = r"G:\预诊AI\data\预诊数据集.xlsx"
df = pd.read_excel(file_path, header=None)  # 无表头读取

# 提取所有症状（第二列）
all_symptoms = set()

for cell in df.iloc[:, 1]:  # 遍历第二列
    if isinstance(cell, str):  # 确保是字符串类型
        # 按顿号分割，并去除首尾空格
        symptoms = [s.strip() for s in cell.split('、') if s.strip()]
        all_symptoms.update(symptoms)

# 转换为排序后的列表（可选）
sorted_symptoms = sorted(all_symptoms)

# 保存为纯文本文件
output_path = r"G:\预诊AI\data\症状列表.txt"
with open(output_path, 'w', encoding='utf-8') as f:
    f.write('，'.join(sorted_symptoms))

print(f"症状提取完成，共提取 {len(sorted_symptoms)} 个唯一症状。")
print(f"已保存至: {output_path}")