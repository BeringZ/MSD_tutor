import pandas as pd
import re


def extract_symptoms_to_dict(file_path):
    """
    从标准化数据集Excel文件中提取所有症状，构建字典
    字典格式：{症状: 索引列表}
    """
    # 读取Excel文件
    df = pd.read_excel(file_path)

    # 症状字典
    symptom_dict = {}

    # 遍历所有行
    for index, row in df.iterrows():
        # 使用iloc访问列，避免警告
        disease = str(row.iloc[0]) if len(row) > 0 else f"Disease_{index}"
        symptoms_str = str(row.iloc[1]) if len(row) > 1 else ""

        if pd.isna(symptoms_str) or symptoms_str == "nan":
            continue

        # 分割症状（使用中文分隔符）
        symptoms = re.split(r'[、,，;；\s]+', symptoms_str)

        # 清理症状
        symptoms = [s.strip() for s in symptoms if s.strip()]

        # 将症状添加到字典
        for symptom in symptoms:
            if symptom not in symptom_dict:
                symptom_dict[symptom] = []
            symptom_dict[symptom].append({
                'disease': disease,
                'row_index': index,
                'col_index': 1
            })

    return symptom_dict


def save_symptom_dict(symptom_dict, output_path):
    """
    保存症状字典到文件
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("症状字典（共{}个症状）:\n".format(len(symptom_dict)))
        f.write("=" * 50 + "\n\n")

        # 按症状字母顺序排序
        sorted_symptoms = sorted(symptom_dict.items(), key=lambda x: x[0])

        for symptom, records in sorted_symptoms:
            f.write(f"症状: {symptom}\n")
            f.write(f"  出现次数: {len(records)}\n")

            # 提取所有相关疾病
            diseases = set([r['disease'] for r in records])
            f.write(f"  相关疾病: {', '.join(list(diseases)[:5])}")
            if len(diseases) > 5:
                f.write(f" 等（共{len(diseases)}种疾病）")
            f.write("\n\n")


def get_symptom_statistics(symptom_dict):
    """
    获取症状统计信息
    """
    total_symptoms = len(symptom_dict)

    # 计算症状出现的总次数
    total_occurrences = sum(len(records) for records in symptom_dict.values())

    # 找出最常见的症状
    symptom_freq = [(symptom, len(records)) for symptom, records in symptom_dict.items()]
    symptom_freq_sorted = sorted(symptom_freq, key=lambda x: x[1], reverse=True)

    print("=" * 50)
    print("症状统计信息")
    print("=" * 50)
    print(f"总症状数量: {total_symptoms}")
    print(f"症状总出现次数: {total_occurrences}")
    print(f"平均每个症状出现的次数: {total_occurrences / total_symptoms:.2f}")

    print("\n最常见的10个症状:")
    for i, (symptom, count) in enumerate(symptom_freq_sorted[:10], 1):
        print(f"{i}. {symptom}: {count}次")

    print("\n最不常见的10个症状:")
    for i, (symptom, count) in enumerate(symptom_freq_sorted[-10:], 1):
        print(f"{i}. {symptom}: {count}次")

    return symptom_freq_sorted


# 主程序
if __name__ == "__main__":
    # 文件路径
    excel_file_path = r"G:\预诊AI\data\标准化结果_20260102_142815\标准化数据集.xlsx"

    # 提取症状字典
    print("正在提取症状...")
    symptom_dict = extract_symptoms_to_dict(excel_file_path)

    print(f"成功提取 {len(symptom_dict)} 个不同的症状")

    # 获取统计信息
    symptom_freq = get_symptom_statistics(symptom_dict)

    # 保存到文件
    output_file = r"G:\预诊AI\data\标准化结果_20260102_142815\症状字典.txt"
    save_symptom_dict(symptom_dict, output_file)
    print(f"\n症状字典已保存到: {output_file}")

    # 可选：将字典保存为JSON格式
    import json

    json_file = r"G:\预诊AI\data\标准化结果_20260102_142815\症状字典.json"

    # 转换格式以便JSON序列化
    json_dict = {}
    for symptom, records in symptom_dict.items():
        json_dict[symptom] = {
            'count': len(records),
            'diseases': list(set([r['disease'] for r in records]))
        }

    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_dict, f, ensure_ascii=False, indent=2)

    print(f"JSON格式的症状字典已保存到: {json_file}")

    # 可选：创建症状到索引的映射
    symptom_index_mapping = {}
    for idx, (symptom, _) in enumerate(sorted(symptom_dict.items()), 1):
        symptom_index_mapping[symptom] = idx

    mapping_file = r"G:\预诊AI\data\标准化结果_20260102_142815\症状索引映射.txt"
    with open(mapping_file, 'w', encoding='utf-8') as f:
        for symptom, idx in sorted(symptom_index_mapping.items(), key=lambda x: x[1]):
            f.write(f"{idx}: {symptom}\n")

    print(f"症状索引映射已保存到: {mapping_file}")