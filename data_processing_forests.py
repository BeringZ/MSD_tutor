import pandas as pd
import numpy as np
import re
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
import warnings
import json
import os
from collections import Counter
import time

warnings.filterwarnings('ignore')


# 1. 数据加载
def load_data(file_path):
    """加载Excel数据"""
    print(f"正在加载数据: {file_path}")
    try:
        df = pd.read_excel(file_path, header=None, engine='openpyxl')
        print(f"数据加载成功，形状: {df.shape}")
        return df
    except Exception as e:
        print(f"数据加载失败: {str(e)}")
        raise


# 2. 数据清洗和预处理 - 简化版本
def clean_and_preprocess(df):
    """清洗和预处理数据（已去除标准化部分）"""
    print("开始数据清洗和预处理...")

    diseases = []
    symptoms_list = []

    for idx, row in df.iterrows():
        if row[0] and pd.notna(row[0]):  # 疾病名称列
            disease = str(row[0]).strip()
            disease = re.sub(r'\s+', ' ', disease)  # 去除多余空格

            if disease and disease.lower() != 'nan':  # 确保疾病名称不为空
                diseases.append(disease)

                # 提取症状
                symptoms = []
                if len(row) > 1 and pd.notna(row[1]):  # 症状列
                    symptom_text = str(row[1])
                    # 使用中文分号、逗号、顿号分割症状
                    symptoms_raw = re.split(r'[；;，,、。.\s]+', symptom_text)
                    for s in symptoms_raw:
                        s_clean = s.strip()
                        # 过滤无效症状
                        if (s_clean and
                                s_clean.lower() != 'nan' and
                                len(s_clean) > 1 and  # 至少2个字符
                                not re.match(r'^\d+$', s_clean)):  # 不是纯数字
                            symptoms.append(s_clean)

                symptoms_list.append(list(set(symptoms)))  # 直接去重

    # 创建疾病-症状数据框
    data = pd.DataFrame({
        'disease': diseases,
        'symptoms': symptoms_list
    })

    print(f"清洗后疾病数量: {len(data)}")
    print(f"平均每个疾病的症状数: {data['symptoms'].apply(len).mean():.2f}")

    return data


# 3. 症状去重和统计 - 修改版本：去掉频率筛选
def process_symptoms(data):
    """处理症状并统计频率（不去掉低频症状）"""
    print("开始症状处理...")

    # 收集所有症状并统计频率
    all_symptoms_counter = Counter()
    for symptoms in data['symptoms']:
        all_symptoms_counter.update(symptoms)

    print(f"症状总数: {len(all_symptoms_counter)}")
    print(f"症状出现频率统计:")
    print(f"  只出现1次的症状: {sum(1 for _, count in all_symptoms_counter.items() if count == 1)}")
    print(f"  出现2-5次的症状: {sum(1 for _, count in all_symptoms_counter.items() if 2 <= count <= 5)}")
    print(f"  出现6-10次的症状: {sum(1 for _, count in all_symptoms_counter.items() if 6 <= count <= 10)}")
    print(f"  出现10次以上的症状: {sum(1 for _, count in all_symptoms_counter.items() if count > 10)}")

    # 不进行频率过滤，使用所有症状
    all_symptoms = list(all_symptoms_counter.keys())

    # 保持原样，不进行过滤
    data['filtered_symptoms'] = data['symptoms'].copy()

    # 不移除没有症状的疾病（理论上应该都有症状）
    print(f"处理症状后疾病数量: {len(data)}")

    return data, all_symptoms, all_symptoms_counter


# 4. 创建疾病编号和稀疏矩阵
def create_sparse_matrix(data, all_symptoms):
    """创建0-1稀疏矩阵"""
    print("创建稀疏矩阵...")

    # 为疾病编号
    disease_encoder = LabelEncoder()
    data['disease_id'] = disease_encoder.fit_transform(data['disease'])

    # 为症状编号
    symptom_encoder = LabelEncoder()
    symptom_encoder.fit(all_symptoms)

    # 创建稀疏矩阵
    n_diseases = len(data)
    n_symptoms = len(all_symptoms)

    # 初始化稀疏矩阵
    sparse_matrix = np.zeros((n_diseases, n_symptoms), dtype=int)

    # 填充矩阵
    symptom_to_idx = {symptom: idx for idx, symptom in enumerate(all_symptoms)}

    for i, row in data.iterrows():
        for symptom in row['filtered_symptoms']:
            if symptom in symptom_to_idx:
                sparse_matrix[i, symptom_to_idx[symptom]] = 1

    # 转换为稀疏矩阵格式
    sparse_csr = sparse.csr_matrix(sparse_matrix)

    print(f"稀疏矩阵创建完成: {sparse_csr.shape}")
    print(f"非零元素比例: {sparse_csr.nnz / (n_diseases * n_symptoms) * 100:.2f}%")

    return sparse_csr, data, symptom_encoder, disease_encoder


# 5. 使用随机森林进行症状重要性评分
def score_symptoms_with_rf(sparse_matrix, data, symptom_encoder):
    """使用随机森林评估症状重要性"""
    print("使用随机森林评估症状重要性...")

    # 准备特征和目标
    X = sparse_matrix
    y = data['disease_id'].values

    # 训练随机森林
    rf = RandomForestClassifier(
        n_estimators=200,  # 增加树的数量以提高稳定性
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2
    )

    rf.fit(X, y)

    # 获取特征重要性
    feature_importances = rf.feature_importances_

    # 创建症状重要性数据框
    symptom_importance_df = pd.DataFrame({
        'symptom': symptom_encoder.classes_,
        'importance': feature_importances,
        'symptom_id': range(len(feature_importances))
    })

    # 按重要性排序
    symptom_importance_df = symptom_importance_df.sort_values('importance', ascending=False).reset_index(drop=True)

    return symptom_importance_df, rf


# 6. 基于累积重要性曲线的智能选择方法
def select_by_cumulative_importance(symptom_importance_df, target_cumulative=0.95, output_dir='.'):
    """基于累积重要性选择症状"""
    print(f"基于累积重要性曲线选择症状，目标累积重要性: {target_cumulative}")

    # 确保重要性已排序
    symptom_importance_df = symptom_importance_df.sort_values('importance', ascending=False).copy()

    # 计算累积重要性
    total_importance = symptom_importance_df['importance'].sum()
    symptom_importance_df['cumulative_importance'] = symptom_importance_df['importance'].cumsum()
    symptom_importance_df['cumulative_percentage'] = symptom_importance_df['cumulative_importance'] / total_importance

    # 找到达到目标累积重要性的最小症状数
    above_target = symptom_importance_df[symptom_importance_df['cumulative_percentage'] >= target_cumulative]

    if len(above_target) > 0:
        n_select = above_target.index[0] + 1  # +1因为索引从0开始
    else:
        n_select = len(symptom_importance_df)

    # 设置合理的边界
    n_total = len(symptom_importance_df)
    min_select = max(20, int(n_total * 0.05))  # 至少20个或5%
    max_select = min(500, int(n_total * 0.5))  # 最多500个或50%

    n_select = max(min_select, min(n_select, max_select))
    selected_symptoms = symptom_importance_df.head(n_select).copy()

    # 计算实际累积重要性
    actual_cumulative = symptom_importance_df['cumulative_percentage'].iloc[n_select - 1]

    print(f"选择 {n_select} 个症状，达到 {actual_cumulative:.2%} 的累积重要性")
    print(f"占总症状数的比例: {n_select / n_total:.2%}")

    # 保存累积重要性分析结果
    cumulative_df = symptom_importance_df[['symptom', 'importance', 'cumulative_percentage']].copy()
    cumulative_df.to_csv(
        os.path.join(output_dir, 'cumulative_importance_analysis.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 绘制累积重要性曲线
    fig = visualize_cumulative_importance_curve(symptom_importance_df, n_select,
                                                target_cumulative, actual_cumulative,
                                                output_dir)

    return selected_symptoms, cumulative_df, fig


def visualize_cumulative_importance_curve(symptom_importance_df, n_select,
                                          target_cumulative, actual_cumulative,
                                          output_dir):
    """可视化累积重要性曲线"""
    print("生成累积重要性曲线图...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 子图1：累积重要性曲线
    x = range(1, len(symptom_importance_df) + 1)
    y = symptom_importance_df['cumulative_percentage'].values

    ax1.plot(x, y, 'b-', linewidth=2, alpha=0.7)
    ax1.axvline(x=n_select, color='r', linestyle='--', linewidth=2,
                label=f'选择点: {n_select}个症状')
    ax1.axhline(y=target_cumulative, color='g', linestyle='--', linewidth=1.5,
                label=f'目标: {target_cumulative:.0%}')
    ax1.axhline(y=actual_cumulative, color='orange', linestyle=':', linewidth=1.5,
                label=f'实际: {actual_cumulative:.2%}')

    ax1.fill_between(x, 0, y, alpha=0.3)
    ax1.set_xlabel('症状数量（按重要性排序）', fontsize=12)
    ax1.set_ylabel('累积重要性比例', fontsize=12)
    ax1.set_title('累积重要性曲线', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 添加标注
    ax1.annotate(f'{n_select}个症状\n达到{actual_cumulative:.2%}重要性',
                 xy=(n_select, actual_cumulative),
                 xytext=(n_select * 1.1, actual_cumulative * 0.8),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=10, bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.5))

    # 子图2：重要性随排名变化
    importance_values = symptom_importance_df['importance'].values
    ax2.plot(x, importance_values, 'g-', linewidth=1.5, alpha=0.7)
    ax2.axvline(x=n_select, color='r', linestyle='--', linewidth=2,
                label=f'选择点: {n_select}个症状')
    ax2.set_xlabel('症状排名', fontsize=12)
    ax2.set_ylabel('重要性分数', fontsize=12)
    ax2.set_title('症状重要性随排名变化', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')  # 对数坐标更好显示变化
    ax2.legend()

    plt.tight_layout()

    # 保存图表
    plot_path = os.path.join(output_dir, 'cumulative_importance_curve.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"累积重要性曲线图已保存: {plot_path}")

    # 额外：保存高分辨率版本
    plot_path_highres = os.path.join(output_dir, 'cumulative_importance_curve_highres.png')
    plt.savefig(plot_path_highres, dpi=600, bbox_inches='tight')

    return fig


# 7. 精简数据集
def reduce_dataset(data, selected_symptoms):
    """精简数据集，只保留选择的症状"""
    print("精简数据集...")

    selected_symptom_set = set(selected_symptoms['symptom'])

    # 创建精简后的症状列表
    data['selected_symptoms'] = data['filtered_symptoms'].apply(
        lambda x: [s for s in x if s in selected_symptom_set]
    )

    # 移除精简后没有症状的疾病
    initial_count = len(data)
    reduced_data = data[data['selected_symptoms'].apply(len) > 0].copy()
    reduced_data = reduced_data.reset_index(drop=True)

    print(f"精简后疾病数量: {len(reduced_data)} (移除了 {initial_count - len(reduced_data)} 个疾病)")
    print(f"平均每个疾病的精简后症状数: {reduced_data['selected_symptoms'].apply(len).mean():.2f}")

    return reduced_data


# 8. 保存处理结果
def save_results(output_dir, data, reduced_data, symptom_importance_df,
                 selected_symptoms, symptom_encoder, disease_encoder,
                 all_symptoms_counter, cumulative_df=None):
    """保存所有处理结果"""
    print("保存处理结果...")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. 保存症状重要性评分
    symptom_importance_df.to_csv(
        os.path.join(output_dir, 'symptom_importance_scores.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 2. 保存选择的症状
    selected_symptoms.to_csv(
        os.path.join(output_dir, 'selected_symptoms.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 3. 保存累积重要性分析结果
    if cumulative_df is not None:
        cumulative_df.to_csv(
            os.path.join(output_dir, 'cumulative_importance_analysis.csv'),
            index=False,
            encoding='utf-8-sig'
        )

    # 4. 保存精简后的数据集
    processed_data = reduced_data[['disease', 'selected_symptoms']].copy()
    processed_data.to_csv(
        os.path.join(output_dir, 'processed_dataset.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 5. 保存症状txt文件
    save_symptoms_txt(output_dir, selected_symptoms)

    # 6. 保存疾病-症状映射
    disease_symptom_df = data[['disease', 'filtered_symptoms']].copy()
    disease_symptom_df.to_csv(
        os.path.join(output_dir, 'disease_symptom_mapping.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 7. 保存症状编号映射
    symptom_id_mapping = pd.DataFrame({
        'symptom_id': range(len(symptom_encoder.classes_)),
        'symptom': symptom_encoder.classes_
    })
    symptom_id_mapping.to_csv(
        os.path.join(output_dir, 'symptom_id_mapping.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 8. 保存疾病编号映射
    disease_id_mapping = pd.DataFrame({
        'disease_id': range(len(disease_encoder.classes_)),
        'disease': disease_encoder.classes_
    })
    disease_id_mapping.to_csv(
        os.path.join(output_dir, 'disease_id_mapping.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 9. 保存症状统计信息
    symptom_stats = pd.DataFrame(
        list(all_symptoms_counter.items()),
        columns=['symptom', 'frequency']
    ).sort_values('frequency', ascending=False)
    symptom_stats.to_csv(
        os.path.join(output_dir, 'symptom_frequency_stats.csv'),
        index=False,
        encoding='utf-8-sig'
    )

    # 10. 保存处理摘要
    total_symptoms = len(symptom_encoder.classes_)
    selected_count = len(selected_symptoms)

    summary = {
        'total_diseases': len(data),
        'total_symptoms': total_symptoms,
        'selected_symptoms_count': selected_count,
        'reduced_dataset_diseases': len(reduced_data),
        'average_symptoms_per_disease_before': data['filtered_symptoms'].apply(len).mean(),
        'average_symptoms_per_disease_after': reduced_data['selected_symptoms'].apply(len).mean(),
        'reduction_ratio': (total_symptoms - selected_count) / total_symptoms,  # 被筛选掉的比例
        'retention_ratio': selected_count / total_symptoms,  # 保留的比例
        'importance_statistics': {
            'mean': float(symptom_importance_df['importance'].mean()),
            'std': float(symptom_importance_df['importance'].std()),
            'max': float(symptom_importance_df['importance'].max()),
            'min': float(symptom_importance_df['importance'].min()),
            'percentile_75': float(np.percentile(symptom_importance_df['importance'], 75)),
            'percentile_90': float(np.percentile(symptom_importance_df['importance'], 90))
        },
        'cumulative_importance_info': {
            'target_cumulative': 0.95,
            'actual_cumulative': float(
                cumulative_df['cumulative_percentage'].iloc[selected_count - 1]) if cumulative_df is not None else 0,
            'selected_by_cumulative': True if cumulative_df is not None else False
        }
    }

    with open(os.path.join(output_dir, 'processing_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"所有结果已保存到: {output_dir}")

    return summary


def save_symptoms_txt(output_dir, selected_symptoms):
    """将选择的症状保存为txt文件"""
    txt_path = os.path.join(output_dir, 'selected_symptoms.txt')

    # 按重要性排序的症状列表
    sorted_symptoms = selected_symptoms['symptom'].tolist()

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("基于累积重要性曲线筛选出的重要症状列表\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"总症状数: {len(sorted_symptoms)}\n\n")
        f.write("排名 | 症状名称                    | 重要性分数   | 累积重要性比例\n")
        f.write("-" * 70 + "\n")

        for i, symptom in enumerate(sorted_symptoms, 1):
            # 获取重要性分数和累积重要性
            row = selected_symptoms[selected_symptoms['symptom'] == symptom].iloc[0]
            importance = row['importance']
            cumulative = row.get('cumulative_percentage', 0)
            f.write(f"{i:4d} | {symptom:<25} | {importance:10.6f} | {cumulative:8.2%}\n")

    print(f"症状txt文件已保存: {txt_path}")

    # 同时保存一个纯症状列表（每行一个症状）
    pure_txt_path = os.path.join(output_dir, 'symptoms_list.txt')
    with open(pure_txt_path, 'w', encoding='utf-8') as f:
        for symptom in sorted_symptoms:
            f.write(f"{symptom}\n")

    print(f"纯症状列表已保存: {pure_txt_path}")


# 9. 可视化症状重要性
def visualize_symptom_importance(symptom_importance_df, selected_symptoms=None, top_k=40, output_dir='.'):
    """可视化症状重要性"""
    print("生成症状重要性图表...")

    plt.figure(figsize=(16, 12))

    # 选择前K个症状显示
    top_k = min(top_k, len(symptom_importance_df))
    top_symptoms = symptom_importance_df.head(top_k)

    # 创建颜色映射
    if selected_symptoms is not None:
        selected_set = set(selected_symptoms['symptom'])
        colors = ['#ff6b6b' if symptom in selected_set else '#4d96ff'
                  for symptom in top_symptoms['symptom']]
    else:
        colors = '#4d96ff'

    # 绘制条形图
    bars = plt.barh(range(len(top_symptoms)), top_symptoms['importance'],
                    color=colors, edgecolor='black', linewidth=0.5)
    plt.yticks(range(len(top_symptoms)), top_symptoms['symptom'], fontsize=9)
    plt.xlabel('重要性分数', fontsize=12)
    plt.title('症状重要性评分（随机森林）', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()  # 最重要的在顶部

    # 添加网格
    plt.grid(axis='x', alpha=0.3, linestyle='--')

    # 添加重要性值标签
    for i, (importance, bar) in enumerate(zip(top_symptoms['importance'], bars)):
        plt.text(importance, i, f'{importance:.4f}',
                 va='center', ha='left', fontsize=8)

    # 添加图例
    if selected_symptoms is not None:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#ff6b6b', edgecolor='black', label='被选择的症状'),
            Patch(facecolor='#4d96ff', edgecolor='black', label='未被选择的症状')
        ]
        plt.legend(handles=legend_elements, loc='lower right')

    plt.tight_layout()

    # 保存图表
    plot_path = os.path.join(output_dir, 'symptom_importance_plot.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"症状重要性图表已保存: {plot_path}")

    # 额外：绘制重要性分布图
    plt.figure(figsize=(12, 6))
    importance_values = symptom_importance_df['importance']
    plt.hist(importance_values, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('重要性分数', fontsize=12)
    plt.ylabel('频数', fontsize=12)
    plt.title('症状重要性分布', fontsize=14, fontweight='bold')

    # 添加统计信息
    mean_imp = importance_values.mean()
    median_imp = importance_values.median()
    plt.axvline(x=mean_imp, color='r', linestyle='--', label=f'平均值: {mean_imp:.6f}')
    plt.axvline(x=median_imp, color='g', linestyle='--', label=f'中位数: {median_imp:.6f}')

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    distribution_path = os.path.join(output_dir, 'importance_distribution.png')
    plt.savefig(distribution_path, dpi=300, bbox_inches='tight')
    print(f"重要性分布图已保存: {distribution_path}")

    return plt


# 10. 主流程
def main_pipeline(file_path, output_dir='processed_results'):
    """主处理流程"""
    print("=" * 60)
    print("开始疾病症状数据处理流程")
    print("=" * 60)

    start_time = time.time()

    # 1. 加载数据
    df = load_data(file_path)

    # 2. 清洗和预处理
    data = clean_and_preprocess(df)

    # 3. 处理症状并统计（修改：去掉min_freq参数）
    data, all_symptoms, all_symptoms_counter = process_symptoms(data)

    # 4. 创建稀疏矩阵
    sparse_matrix, data, symptom_encoder, disease_encoder = create_sparse_matrix(data, all_symptoms)

    # 5. 使用随机森林评估症状重要性
    symptom_importance_df, rf_model = score_symptoms_with_rf(sparse_matrix, data, symptom_encoder)

    # 6. 基于累积重要性曲线选择症状（新增智能选择方法）
    selected_symptoms, cumulative_df, cumulative_fig = select_by_cumulative_importance(
        symptom_importance_df, target_cumulative=0.95, output_dir=output_dir
    )

    # 7. 精简数据集
    reduced_data = reduce_dataset(data, selected_symptoms)

    # 8. 保存结果
    summary = save_results(
        output_dir, data, reduced_data, symptom_importance_df,
        selected_symptoms, symptom_encoder, disease_encoder,
        all_symptoms_counter, cumulative_df
    )

    # 9. 可视化
    plt = visualize_symptom_importance(
        symptom_importance_df,
        selected_symptoms,
        top_k=40,
        output_dir=output_dir
    )

    elapsed_time = time.time() - start_time

    # 10. 显示处理摘要
    print("\n" + "=" * 60)
    print("处理完成！摘要信息：")
    print("=" * 60)
    print(f"  总处理时间: {elapsed_time:.2f}秒")
    print(f"  疾病总数: {summary['total_diseases']}")
    print(f"  症状总数: {summary['total_symptoms']}")
    print(f"  选择的症状数: {summary['selected_symptoms_count']}")
    print(
        f"  保留比例: {summary['retention_ratio']:.2%} ({summary['selected_symptoms_count']}/{summary['total_symptoms']})")
    print(f"  筛选掉的比例: {summary['reduction_ratio']:.2%}")
    print(f"  精简后疾病数: {summary['reduced_dataset_diseases']}")
    print(f"  平均症状数（精简前）: {summary['average_symptoms_per_disease_before']:.2f}")
    print(f"  平均症状数（精简后）: {summary['average_symptoms_per_disease_after']:.2f}")

    # 显示累积重要性信息
    if summary['cumulative_importance_info']['selected_by_cumulative']:
        cum_info = summary['cumulative_importance_info']
        print(f"\n累积重要性选择信息:")
        print(f"  目标累积重要性: {cum_info['target_cumulative']:.0%}")
        print(f"  实际达到的累积重要性: {cum_info['actual_cumulative']:.2%}")
        print(f"  选择方法: 累积重要性曲线法")

    # 显示重要性统计
    print(f"\n重要性统计:")
    imp_stats = summary['importance_statistics']
    print(f"  平均值: {imp_stats['mean']:.6f}")
    print(f"  标准差: {imp_stats['std']:.6f}")
    print(f"  最大值: {imp_stats['max']:.6f}")
    print(f"  最小值: {imp_stats['min']:.6f}")
    print(f"  第75百分位数: {imp_stats['percentile_75']:.6f}")
    print(f"  第90百分位数: {imp_stats['percentile_90']:.6f}")

    print(f"\n输出文件保存在: {output_dir}")
    print("主要文件:")
    print("  1. processed_dataset.csv - 精简后的数据集")
    print("  2. selected_symptoms.csv - 选择的症状及编号")
    print("  3. selected_symptoms.txt - 症状列表（带重要性分数和累积重要性）")
    print("  4. symptoms_list.txt - 纯症状列表（每行一个）")
    print("  5. symptom_importance_scores.csv - 所有症状评分")
    print("  6. cumulative_importance_analysis.csv - 累积重要性分析")
    print("  7. cumulative_importance_curve.png - 累积重要性曲线图")
    print("  8. symptom_importance_plot.png - 症状重要性图表")
    print("  9. importance_distribution.png - 重要性分布图")
    print(" 10. disease_id_mapping.csv - 疾病编号映射")
    print(" 11. symptom_id_mapping.csv - 症状编号映射")
    print(" 12. processing_summary.json - 处理摘要")

    # 显示前20个重要症状（带累积重要性）
    print(f"\n前20个重要症状（带累积重要性）:")
    print("-" * 80)
    print("排名 | 症状名称                    | 重要性分数   | 累积重要性比例")
    print("-" * 80)

    for i, row in selected_symptoms.head(20).iterrows():
        cumulative = row.get('cumulative_percentage', 0)
        print(f"{i + 1:4d} | {row['symptom']:<25} | {row['importance']:10.6f} | {cumulative:8.2%}")

    # 返回处理结果
    output_data = {
        'original_data': data,
        'reduced_data': reduced_data,
        'sparse_matrix': sparse_matrix,
        'symptom_importance': symptom_importance_df,
        'selected_symptoms': selected_symptoms,
        'rf_model': rf_model,
        'symptom_encoder': symptom_encoder,
        'disease_encoder': disease_encoder,
        'cumulative_df': cumulative_df,
        'summary': summary
    }

    return output_data, plt, cumulative_fig


# 11. 运行主流程
if __name__ == "__main__":
    file_path = "G:\预诊AI\data\标准化结果_20260102_142815\标准化数据集.xlsx"
    output_dir = "G:/预诊AI/processed_results"

    try:
        # 运行主流程
        output_data, plot, cumulative_plot = main_pipeline(file_path, output_dir)

        # 显示图表
        plt.show()
        cumulative_plot.show()

        print("\n所有处理已完成！")

    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
        print("请检查文件路径是否正确。")
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        import traceback

        traceback.print_exc()