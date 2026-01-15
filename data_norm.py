import pandas as pd
import json
import re
from typing import Dict, List, Set, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')
from collections import defaultdict, Counter
import difflib
import os
from datetime import datetime


class ComprehensiveSymptomStandardizer:
    def __init__(self, mapping_file_path: str):
        """
        初始化综合症状标准化器

        Args:
            mapping_file_path: 标准化映射JSON文件路径
        """
        print("=" * 80)
        print("综合症状标准化系统")
        print("=" * 80)

        with open(mapping_file_path, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)

        # 构建多级映射
        self._build_comprehensive_mappings(mapping_data)

        print(f"✓ 加载了 {len(self.original_to_standard)} 条症状映射规则")
        print(f"✓ 标准症状数量: {len(self.standard_to_original)}")
        print(f"✓ 关键词数量: {len(self.keyword_to_standards)}")
        print("-" * 80)

    def _build_comprehensive_mappings(self, mapping_data: dict):
        """构建综合映射关系"""
        # 标准症状 -> 原始症状列表
        self.standard_to_original = {}

        # 原始症状 -> 标准症状（精确映射）
        self.original_to_standard = {}

        # 关键词 -> 标准症状
        self.keyword_to_standards = defaultdict(list)

        # 症状别名 -> 标准症状
        self.alias_to_standard = {}

        # 构建基础映射
        symptom_count = 0
        for key, value_list in mapping_data['mapping'].items():
            # 清理键名
            standard_symptom = key.replace('assistant\n', '').strip()
            self.standard_to_original[standard_symptom] = []

            for original_symptom in value_list:
                cleaned_original = original_symptom.strip()
                self.original_to_standard[cleaned_original] = standard_symptom
                self.standard_to_original[standard_symptom].append(cleaned_original)
                symptom_count += 1

                # 提取所有可能的变体
                self._extract_and_store_variants(cleaned_original, standard_symptom)

        print(f"  处理了 {symptom_count} 个原始症状描述")

        # 构建同义词词典
        self._build_extended_synonyms()

        # 统计映射质量
        self._analyze_mapping_quality()

    def _extract_and_store_variants(self, symptom: str, standard: str):
        """提取和存储症状变体"""
        # 1. 关键词提取
        keywords = self._extract_keywords(symptom)
        for keyword in keywords:
            if keyword and len(keyword) >= 2:
                self.keyword_to_standards[keyword].append(standard)

        # 2. 常见变体提取
        variants = self._generate_variants(symptom)
        for variant in variants:
            if variant != symptom and variant not in self.alias_to_standard:
                self.alias_to_standard[variant] = standard

    def _extract_keywords(self, symptom: str) -> List[str]:
        """从症状中提取关键词"""
        # 移除标点符号
        cleaned = re.sub(r'[、，；,。（）()/\[\]【】]', ' ', symptom)

        # 分割成词
        words = re.findall(r'[\u4e00-\u9fff]+', cleaned)

        # 过滤无意义的词
        stop_words = {'的', '和', '与', '或', '及', '等', '以及', '或者'}
        keywords = [word for word in words if word not in stop_words and len(word) >= 2]

        # 添加组合关键词
        if len(words) >= 2:
            for i in range(len(words) - 1):
                combo = words[i] + words[i + 1]
                if len(combo) >= 4:  # 至少4个字
                    keywords.append(combo)

        return list(set(keywords))  # 去重

    def _generate_variants(self, symptom: str) -> List[str]:
        """生成症状的常见变体"""
        variants = [symptom]

        # 常见替换模式
        replacements = {
            '疼痛': ['痛', '疼', '酸痛', '胀痛', '刺痛'],
            '不适': ['不舒服', '难受', '不舒'],
            '肿胀': ['肿大', '浮肿', '水肿'],
            '发热': ['发烧', '高热'],
            '咳嗽': ['咳', '干咳'],
            '头晕': ['头昏', '眩晕'],
            '恶心': ['想吐', '反胃'],
            '呕吐': ['吐'],
            '腹泻': ['拉肚子', '泻肚'],
            '便秘': ['大便困难', '排便困难'],
        }

        # 生成变体
        for target, replacement_list in replacements.items():
            if target in symptom:
                for replacement in replacement_list:
                    variant = symptom.replace(target, replacement)
                    variants.append(variant)

        return list(set(variants))

    def _build_extended_synonyms(self):
        """构建扩展同义词表"""
        # 基本同义词
        self.synonyms = {
            "腰": ["腰部", "腰侧", "腰肋", "下腰", "后背", "腰椎"],
            "背": ["背部", "后背", "脊背"],
            "胸": ["胸部", "胸口", "胸腔"],
            "腹": ["腹部", "肚子", "腹腔"],
            "头": ["头部", "脑袋", "头颅"],
            "颈": ["颈部", "脖子", "脖颈"],
            "肩": ["肩膀", "肩部"],
            "腿": ["腿部", "下肢"],
            "臂": ["手臂", "胳膊", "上肢"],
            "手": ["手掌", "手部"],
            "足": ["脚", "脚部", "足部"],
            "关节": ["骨节", "关节点"],
        }

        # 症状同义词
        symptom_synonyms = {
            "疼痛": ["痛", "疼", "酸痛", "胀痛", "刺痛", "剧痛", "隐痛"],
            "不适": ["不舒服", "难受", "不舒", "不舒适"],
            "肿胀": ["肿大", "浮肿", "水肿", "膨胀"],
            "发热": ["发烧", "高热", "高烧", "体温高"],
            "咳嗽": ["咳", "干咳", "呛咳"],
            "头晕": ["头昏", "眩晕", "昏眩", "目眩"],
            "恶心": ["想吐", "反胃", "作呕", "呕心"],
            "呕吐": ["吐", "呕", "反胃"],
            "腹泻": ["拉肚子", "泻肚", "便稀", "水泻"],
            "便秘": ["大便困难", "排便困难", "大便干结"],
            "疲劳": ["乏力", "疲倦", "无力", "累", "困乏"],
            "瘙痒": ["痒", "发痒", "刺痒", "痒感"],
            "麻木": ["麻痹", "发麻", "木感"],
            "红肿": ["发红肿胀", "红肿胀痛"],
            "出血": ["流血", "出血", "渗血"],
        }

        self.synonyms.update(symptom_synonyms)

        # 构建反向同义词映射
        self.reverse_synonyms = defaultdict(list)
        for std_word, syn_list in self.synonyms.items():
            for syn in syn_list:
                self.reverse_synonyms[syn].append(std_word)

    def _analyze_mapping_quality(self):
        """分析映射质量"""
        # 统计映射长度分布
        lengths = [len(s) for s in self.original_to_standard.keys()]

        print(f"  症状长度分布:")
        print(f"    平均长度: {sum(lengths) / len(lengths):.1f}字")
        print(f"    最短症状: {min(lengths)}字")
        print(f"    最长症状: {max(lengths)}字")

        # 统计常见症状
        keyword_freq = Counter()
        for keyword in self.keyword_to_standards:
            keyword_freq[keyword] += 1

        print(f"  最常见的关键词:")
        for keyword, freq in keyword_freq.most_common(10):
            print(f"    {keyword}: {freq}次")

    def standardize_symptom_text(self, symptom_text: str, verbose: bool = False) -> str:
        """
        标准化症状文本

        Args:
            symptom_text: 原始症状文本
            verbose: 是否显示详细过程

        Returns:
            标准化后的症状文本
        """
        if not symptom_text or pd.isna(symptom_text):
            return symptom_text

        original_text = symptom_text

        # 分割症状
        symptoms = self._intelligent_symptom_split(symptom_text)

        if verbose:
            print(f"原始文本: {original_text}")
            print(f"分割后: {symptoms}")

        # 标准化每个症状
        standardized_symptoms = []
        standardization_details = []

        for symptom in symptoms:
            std_result, details = self._standardize_single_symptom_with_details(symptom)
            standardized_symptoms.append(std_result)
            standardization_details.append(details)

        # 去重并保持顺序
        unique_symptoms = []
        seen = set()
        for symptom in standardized_symptoms:
            if symptom and symptom not in seen:
                seen.add(symptom)
                unique_symptoms.append(symptom)

        result = '、'.join(unique_symptoms) if unique_symptoms else original_text

        if verbose and original_text != result:
            print(f"标准化结果: {result}")
            print("标准化详情:")
            for detail in standardization_details:
                print(f"  {detail}")

        return result

    def _intelligent_symptom_split(self, text: str) -> List[str]:
        """
        智能分割症状文本

        Args:
            text: 症状文本

        Returns:
            分割后的症状列表
        """
        if not text:
            return []

        # 使用正则表达式进行智能分割
        # 保留括号内的内容不被分割
        pattern = r'[、，；,；]\s*(?![^（）]*）)'

        # 分割
        parts = re.split(pattern, text)

        # 清理
        symptoms = []
        for part in parts:
            cleaned = part.strip()
            if cleaned and re.search(r'[\u4e00-\u9fff]', cleaned):
                symptoms.append(cleaned)

        return symptoms

    def _standardize_single_symptom_with_details(self, symptom: str) -> Tuple[str, str]:
        """
        标准化单个症状并返回详细信息

        Args:
            symptom: 单个症状文本

        Returns:
            Tuple[标准化后的症状, 详细信息]
        """
        symptom = symptom.strip()
        if not symptom:
            return "", "空症状"

        # 记录匹配过程
        match_history = []

        # 1. 完全匹配
        if symptom in self.original_to_standard:
            result = self.original_to_standard[symptom]
            match_history.append(f"完全匹配: {symptom} -> {result}")
            return result, " | ".join(match_history)

        # 2. 别名匹配
        if symptom in self.alias_to_standard:
            result = self.alias_to_standard[symptom]
            match_history.append(f"别名匹配: {symptom} -> {result}")
            return result, " | ".join(match_history)

        # 3. 长度优先匹配
        for original in sorted(self.original_to_standard.keys(), key=len, reverse=True):
            if original in symptom:
                result = self.original_to_standard[original]
                match_history.append(f"包含匹配: {symptom} 包含 {original} -> {result}")
                return result, " | ".join(match_history)

        # 4. 被包含匹配
        for original, standard in self.original_to_standard.items():
            if symptom in original:
                match_history.append(f"被包含匹配: {symptom} 被包含于 {original} -> {standard}")
                return standard, " | ".join(match_history)

        # 5. 同义词替换后匹配
        normalized = self._normalize_with_synonyms(symptom)
        if normalized != symptom:
            if normalized in self.original_to_standard:
                result = self.original_to_standard[normalized]
                match_history.append(f"同义词匹配: {symptom} -> {normalized} -> {result}")
                return result, " | ".join(match_history)

        # 6. 关键词匹配
        keyword_matches = self._match_by_keywords_with_scores(symptom)
        if keyword_matches:
            best_match = max(keyword_matches, key=lambda x: x[1])[0]
            match_history.append(f"关键词匹配: {symptom} -> {best_match} (分数: {keyword_matches[0][1]})")
            return best_match, " | ".join(match_history)

        # 7. 相似度匹配
        similar_matches = self._find_similar_symptoms_with_scores(symptom, threshold=0.5)
        if similar_matches:
            best_original, best_score = similar_matches[0]
            result = self.original_to_standard[best_original]
            match_history.append(f"相似度匹配: {symptom} ~ {best_original} -> {result} (相似度: {best_score:.2f})")
            return result, " | ".join(match_history)

        # 8. 无法匹配
        match_history.append(f"无法匹配: {symptom}")
        return symptom, " | ".join(match_history)

    def _normalize_with_synonyms(self, symptom: str) -> str:
        """使用同义词表规范化症状"""
        normalized = symptom

        # 替换同义词
        for syn_word, std_words in self.reverse_synonyms.items():
            if syn_word in normalized:
                normalized = normalized.replace(syn_word, std_words[0])

        return normalized

    def _match_by_keywords_with_scores(self, symptom: str) -> List[Tuple[str, float]]:
        """通过关键词匹配并返回分数"""
        symptom_keywords = self._extract_keywords(symptom)

        if not symptom_keywords:
            return []

        # 计算匹配分数
        score_dict = defaultdict(float)

        for keyword in symptom_keywords:
            if keyword in self.keyword_to_standards:
                for standard in self.keyword_to_standards[keyword]:
                    # 分数基于关键词长度和匹配次数
                    score = len(keyword) / len(symptom) * 2
                    score_dict[standard] += score

        # 转换为列表并排序
        scored_matches = [(std, score) for std, score in score_dict.items()]
        scored_matches.sort(key=lambda x: x[1], reverse=True)

        return scored_matches

    def _find_similar_symptoms_with_scores(self, symptom: str, threshold: float = 0.5) -> List[Tuple[str, float]]:
        """查找相似症状并返回分数"""
        similar = []

        for original in self.original_to_standard.keys():
            similarity = difflib.SequenceMatcher(None, symptom, original).ratio()
            if similarity >= threshold:
                similar.append((original, similarity))

        # 按相似度排序
        similar.sort(key=lambda x: x[1], reverse=True)

        return similar

    def process_complete_dataset(self, excel_file_path: str, output_dir: str = None):
        """
        处理完整数据集

        Args:
            excel_file_path: Excel文件路径
            output_dir: 输出目录

        Returns:
            处理结果字典
        """
        print("\n" + "=" * 80)
        print("开始处理完整数据集")
        print("=" * 80)

        # 创建输出目录
        if output_dir is None:
            output_dir = os.path.dirname(excel_file_path)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_base = os.path.join(output_dir, f"标准化结果_{timestamp}")
        os.makedirs(output_base, exist_ok=True)

        # 加载数据
        print("加载数据集...")
        try:
            df = pd.read_excel(excel_file_path, header=None)
            print(f"✓ 数据集加载成功，形状: {df.shape}")
        except Exception as e:
            print(f"✗ 加载数据集失败: {e}")
            return None

        # 分析数据集结构
        print("\n分析数据集结构...")
        disease_col_idx = 0  # A列：疾病名称
        symptom_col_idx = 1  # B列：症状描述

        total_rows = len(df)
        rows_with_symptoms = df[symptom_col_idx].notna().sum()

        print(f"总行数: {total_rows}")
        print(f"有症状的行数: {rows_with_symptoms} ({rows_with_symptoms / total_rows * 100:.1f}%)")

        # 测试前几行
        print("\n测试前5行标准化效果:")
        test_results = []
        for i in range(min(5, len(df))):
            disease = df.iloc[i, disease_col_idx] if pd.notna(df.iloc[i, disease_col_idx]) else f"行{i + 1}"
            original_symptoms = df.iloc[i, symptom_col_idx] if pd.notna(df.iloc[i, symptom_col_idx]) else ""

            if original_symptoms:
                standardized = self.standardize_symptom_text(original_symptoms)
                changed = original_symptoms != standardized

                test_results.append({
                    'index': i,
                    'disease': disease,
                    'original': original_symptoms,
                    'standardized': standardized,
                    'changed': changed
                })

                if changed:
                    print(f"✓ 行{i + 1} ({disease}):")
                    print(f"  原始: {original_symptoms[:100]}...")
                    print(f"  标准化: {standardized[:100]}...")
                else:
                    print(f"○ 行{i + 1} ({disease}): 未变化")

        # 处理整个数据集
        print(f"\n开始标准化整个数据集 ({total_rows} 行)...")

        # 创建结果数据框
        df_result = df.copy()

        # 添加统计列
        df_result[2] = ""  # C列：标准化后症状
        df_result[3] = ""  # D列：是否变化
        df_result[4] = ""  # E列：变化详情

        # 统计信息
        stats = {
            'total_rows': total_rows,
            'rows_processed': 0,
            'rows_changed': 0,
            'rows_unchanged': 0,
            'symptoms_processed': 0,
            'symptoms_changed': 0,
            'start_time': datetime.now()
        }

        # 详细记录
        details = []
        changed_examples = []
        unchanged_problematic = []

        # 处理每一行
        for idx in range(total_rows):
            if idx % 100 == 0 and idx > 0:
                print(f"  已处理 {idx}/{total_rows} 行 ({idx / total_rows * 100:.1f}%)")

            disease = df.iloc[idx, disease_col_idx] if pd.notna(df.iloc[idx, disease_col_idx]) else ""
            original_text = df.iloc[idx, symptom_col_idx] if pd.notna(df.iloc[idx, symptom_col_idx]) else ""

            # 记录原始数据
            df_result.iat[idx, 0] = disease
            df_result.iat[idx, 1] = original_text

            if original_text:
                stats['rows_processed'] += 1

                # 标准化
                standardized_text = self.standardize_symptom_text(original_text)

                # 记录结果
                df_result.iat[idx, 2] = standardized_text
                changed = original_text != standardized_text
                df_result.iat[idx, 3] = "是" if changed else "否"

                # 统计
                if changed:
                    stats['rows_changed'] += 1

                    # 记录变化示例（最多50个）
                    if len(changed_examples) < 50:
                        changed_examples.append({
                            'row': idx + 1,
                            'disease': disease,
                            'original': original_text[:200],
                            'standardized': standardized_text[:200]
                        })
                else:
                    stats['rows_unchanged'] += 1

                    # 记录有症状但未变化的行（最多20个）
                    if len(unchanged_problematic) < 20:
                        unchanged_problematic.append({
                            'row': idx + 1,
                            'disease': disease,
                            'symptoms': original_text
                        })

                # 症状级统计
                orig_symptoms = self._intelligent_symptom_split(original_text)
                std_symptoms = self._intelligent_symptom_split(standardized_text)

                stats['symptoms_processed'] += len(orig_symptoms)
                stats['symptoms_changed'] += len([s for s in orig_symptoms if s not in std_symptoms])

        # 计算时间
        stats['end_time'] = datetime.now()
        stats['processing_time'] = (stats['end_time'] - stats['start_time']).total_seconds()

        # 计算比例
        if stats['rows_processed'] > 0:
            stats['change_rate_rows'] = stats['rows_changed'] / stats['rows_processed'] * 100
            stats['avg_symptoms_per_row'] = stats['symptoms_processed'] / stats['rows_processed']
        else:
            stats['change_rate_rows'] = 0
            stats['avg_symptoms_per_row'] = 0

        if stats['symptoms_processed'] > 0:
            stats['change_rate_symptoms'] = stats['symptoms_changed'] / stats['symptoms_processed'] * 100
        else:
            stats['change_rate_symptoms'] = 0

        # 保存结果
        print("\n保存处理结果...")

        # 1. 保存完整的标准化数据
        output_excel_path = os.path.join(output_base, "标准化数据集.xlsx")
        df_result.to_excel(output_excel_path, index=False, header=False)
        print(f"✓ 标准化数据集已保存: {output_excel_path}")

        # 2. 生成统计报告
        report_path = os.path.join(output_base, "标准化统计报告.txt")
        self._generate_comprehensive_report(stats, changed_examples, unchanged_problematic, report_path)

        # 3. 生成映射分析报告
        analysis_path = os.path.join(output_base, "映射分析报告.txt")
        self._generate_mapping_analysis_report(df, df_result, analysis_path)

        # 4. 生成CSV格式的详细结果
        csv_path = os.path.join(output_base, "详细结果.csv")
        self._save_detailed_csv(df, df_result, csv_path)

        # 5. 生成问题症状列表
        problem_path = os.path.join(output_base, "未标准化症状列表.txt")
        self._save_problem_symptoms(df, problem_path)

        print("\n" + "=" * 80)
        print("处理完成！")
        print("=" * 80)
        print(f"总行数: {stats['total_rows']}")
        print(f"处理行数: {stats['rows_processed']}")
        print(f"变化行数: {stats['rows_changed']} ({stats['change_rate_rows']:.1f}%)")
        print(f"平均每行症状数: {stats['avg_symptoms_per_row']:.1f}")
        print(f"症状变化率: {stats['change_rate_symptoms']:.1f}%")
        print(f"处理时间: {stats['processing_time']:.1f}秒")
        print(f"输出目录: {output_base}")
        print("=" * 80)

        return {
            'stats': stats,
            'output_dir': output_base,
            'changed_examples': changed_examples[:10],  # 只返回前10个示例
            'df_result': df_result
        }

    def _generate_comprehensive_report(self, stats, changed_examples, unchanged_problematic, report_path):
        """生成综合统计报告"""
        report_lines = []

        report_lines.append("=" * 100)
        report_lines.append("症状标准化综合统计报告")
        report_lines.append("=" * 100)
        report_lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")

        # 总体统计
        report_lines.append("一、总体统计")
        report_lines.append("-" * 50)
        report_lines.append(f"总行数: {stats['total_rows']}")
        report_lines.append(f"有症状的行数: {stats['rows_processed']}")
        report_lines.append(f"发生变化行数: {stats['rows_changed']} ({stats['change_rate_rows']:.1f}%)")
        report_lines.append(f"未变化行数: {stats['rows_unchanged']}")
        report_lines.append(f"处理症状总数: {stats['symptoms_processed']}")
        report_lines.append(f"症状变化数: {stats['symptoms_changed']} ({stats['change_rate_symptoms']:.1f}%)")
        report_lines.append(f"平均每行症状数: {stats['avg_symptoms_per_row']:.1f}")
        report_lines.append(f"处理时间: {stats['processing_time']:.1f}秒")
        report_lines.append("")

        # 变化示例
        report_lines.append("二、标准化成功示例")
        report_lines.append("-" * 50)
        if changed_examples:
            for i, example in enumerate(changed_examples[:20], 1):
                report_lines.append(f"{i:2d}. 行{example['row']} - {example['disease']}")
                report_lines.append(f"     原始: {example['original']}")
                report_lines.append(f"     标准化: {example['standardized']}")
                report_lines.append("")
        else:
            report_lines.append("无变化示例")
            report_lines.append("")

        # 未变化示例（需要关注的）
        report_lines.append("三、未标准化示例（需要检查）")
        report_lines.append("-" * 50)
        if unchanged_problematic:
            for i, example in enumerate(unchanged_problematic[:10], 1):
                report_lines.append(f"{i:2d}. 行{example['row']} - {example['disease']}")
                report_lines.append(f"     症状: {example['symptoms']}")

                # 分析每个症状
                symptoms = self._intelligent_symptom_split(example['symptoms'])
                for symptom in symptoms:
                    if symptom not in self.original_to_standard:
                        # 查找可能映射
                        suggestions = self._find_potential_mappings(symptom)
                        if suggestions:
                            report_lines.append(f"        '{symptom}' 建议映射:")
                            for sugg in suggestions[:2]:
                                report_lines.append(f"          - {sugg}")
                report_lines.append("")
        else:
            report_lines.append("无未标准化示例")
            report_lines.append("")

        # 性能分析
        report_lines.append("四、性能分析")
        report_lines.append("-" * 50)
        report_lines.append(f"处理速度: {stats['total_rows'] / stats['processing_time']:.1f} 行/秒")
        report_lines.append(f"症状处理速度: {stats['symptoms_processed'] / stats['processing_time']:.1f} 症状/秒")
        report_lines.append("")

        # 建议
        report_lines.append("五、改进建议")
        report_lines.append("-" * 50)
        if stats['change_rate_rows'] < 50:
            report_lines.append("⚠ 标准化率较低，建议:")
            report_lines.append("  1. 检查映射表是否完整")
            report_lines.append("  2. 添加更多同义词")
            report_lines.append("  3. 优化症状分割逻辑")
        elif stats['change_rate_rows'] < 80:
            report_lines.append("✓ 标准化率良好，建议:")
            report_lines.append("  1. 针对未标准化的症状优化映射")
            report_lines.append("  2. 检查是否有过度标准化")
        else:
            report_lines.append("✓ 标准化率优秀！")
            report_lines.append("  建议进一步验证标准化准确性")
        report_lines.append("")

        # 保存报告
        report_text = '\n'.join(report_lines)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"✓ 统计报告已生成: {report_path}")

        # 打印摘要到控制台
        print("\n报告摘要:")
        print(f"  标准化率: {stats['change_rate_rows']:.1f}%")
        print(f"  症状变化率: {stats['change_rate_symptoms']:.1f}%")
        print(f"  详细报告: {report_path}")

    def _generate_mapping_analysis_report(self, df_original, df_standardized, analysis_path):
        """生成映射分析报告"""
        # 收集所有症状
        all_original_symptoms = set()
        all_standardized_symptoms = set()

        for idx in range(len(df_original)):
            original_text = df_original.iloc[idx, 1] if pd.notna(df_original.iloc[idx, 1]) else ""
            standardized_text = df_standardized.iloc[idx, 2] if pd.notna(df_standardized.iloc[idx, 2]) else ""

            if original_text:
                orig_symptoms = self._intelligent_symptom_split(original_text)
                std_symptoms = self._intelligent_symptom_split(standardized_text)

                all_original_symptoms.update(orig_symptoms)
                all_standardized_symptoms.update(std_symptoms)

        # 分析映射覆盖率
        mapped_symptoms = []
        unmapped_symptoms = []

        for symptom in all_original_symptoms:
            if symptom in self.original_to_standard:
                mapped_symptoms.append(symptom)
            else:
                unmapped_symptoms.append(symptom)

        # 生成报告
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("映射覆盖分析报告")
        report_lines.append("=" * 80)
        report_lines.append("")

        report_lines.append("一、症状统计")
        report_lines.append(f"原始症状总数: {len(all_original_symptoms)}")
        report_lines.append(f"标准化症状总数: {len(all_standardized_symptoms)}")
        report_lines.append(
            f"已映射症状数: {len(mapped_symptoms)} ({len(mapped_symptoms) / len(all_original_symptoms) * 100:.1f}%)")
        report_lines.append(
            f"未映射症状数: {len(unmapped_symptoms)} ({len(unmapped_symptoms) / len(all_original_symptoms) * 100:.1f}%)")
        report_lines.append("")

        # 最常见症状
        original_counter = Counter()
        for idx in range(len(df_original)):
            original_text = df_original.iloc[idx, 1] if pd.notna(df_original.iloc[idx, 1]) else ""
            if original_text:
                symptoms = self._intelligent_symptom_split(original_text)
                original_counter.update(symptoms)

        report_lines.append("二、最常见原始症状 (Top 20)")
        report_lines.append("-" * 40)
        for symptom, count in original_counter.most_common(20):
            mapped = symptom in self.original_to_standard
            status = "✓" if mapped else "✗"
            report_lines.append(f"{status} {symptom}: {count}次")
        report_lines.append("")

        # 最常见标准化症状
        standardized_counter = Counter()
        for idx in range(len(df_standardized)):
            standardized_text = df_standardized.iloc[idx, 2] if pd.notna(df_standardized.iloc[idx, 2]) else ""
            if standardized_text:
                symptoms = self._intelligent_symptom_split(standardized_text)
                standardized_counter.update(symptoms)

        report_lines.append("三、最常见标准化症状 (Top 20)")
        report_lines.append("-" * 40)
        for symptom, count in standardized_counter.most_common(20):
            report_lines.append(f"{symptom}: {count}次")
        report_lines.append("")

        # 未映射症状示例
        if unmapped_symptoms:
            report_lines.append("四、常见未映射症状 (需要添加到映射表)")
            report_lines.append("-" * 40)

            # 按频率排序
            unmapped_with_freq = []
            for symptom in unmapped_symptoms:
                freq = original_counter.get(symptom, 0)
                unmapped_with_freq.append((symptom, freq))

            unmapped_with_freq.sort(key=lambda x: x[1], reverse=True)

            for i, (symptom, freq) in enumerate(unmapped_with_freq[:20], 1):
                report_lines.append(f"{i:2d}. {symptom}: {freq}次")
                # 提供建议映射
                suggestions = self._find_potential_mappings(symptom)
                if suggestions:
                    report_lines.append(f"     建议: {suggestions[0]}")

        # 保存报告
        report_text = '\n'.join(report_lines)
        with open(analysis_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"✓ 映射分析报告已生成: {analysis_path}")

    def _save_detailed_csv(self, df_original, df_standardized, csv_path):
        """保存详细CSV结果"""
        data = []

        for idx in range(len(df_original)):
            disease = df_original.iloc[idx, 0] if pd.notna(df_original.iloc[idx, 0]) else ""
            original = df_original.iloc[idx, 1] if pd.notna(df_original.iloc[idx, 1]) else ""
            standardized = df_standardized.iloc[idx, 2] if pd.notna(df_standardized.iloc[idx, 2]) else ""

            if original:
                changed = original != standardized

                # 分割症状进行分析
                orig_symptoms = self._intelligent_symptom_split(original)
                std_symptoms = self._intelligent_symptom_split(standardized)

                for orig_symptom in orig_symptoms:
                    row_data = {
                        '疾病': disease,
                        '原始症状': orig_symptom,
                        '是否在映射表中': '是' if orig_symptom in self.original_to_standard else '否',
                        '映射到的标准症状': self.original_to_standard.get(orig_symptom, ''),
                        '最终标准化症状': '',
                        '是否变化': changed
                    }

                    # 查找对应的标准化症状
                    for std_symptom in std_symptoms:
                        if orig_symptom == std_symptom or orig_symptom in self.original_to_standard.get(std_symptom,
                                                                                                        ''):
                            row_data['最终标准化症状'] = std_symptom
                            break

                    data.append(row_data)

        if data:
            df_csv = pd.DataFrame(data)
            df_csv.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"✓ 详细结果CSV已保存: {csv_path}")

    def _save_problem_symptoms(self, df, problem_path):
        """保存问题症状列表"""
        problem_symptoms = set()

        for idx in range(len(df)):
            original_text = df.iloc[idx, 1] if pd.notna(df.iloc[idx, 1]) else ""
            if original_text:
                symptoms = self._intelligent_symptom_split(original_text)
                for symptom in symptoms:
                    if symptom not in self.original_to_standard:
                        # 尝试标准化，如果还是原样，说明是问题症状
                        standardized = self.standardize_symptom_text(symptom)
                        if standardized == symptom:
                            problem_symptoms.add(symptom)

        if problem_symptoms:
            with open(problem_path, 'w', encoding='utf-8') as f:
                f.write("以下症状需要添加到映射表中:\n")
                f.write("=" * 50 + "\n")
                for i, symptom in enumerate(sorted(problem_symptoms), 1):
                    f.write(f"{i:3d}. {symptom}\n")

            print(f"✓ 问题症状列表已保存: {problem_path}")
            print(f"  发现 {len(problem_symptoms)} 个需要添加的症状")
        else:
            with open(problem_path, 'w', encoding='utf-8') as f:
                f.write("未发现问题症状，所有症状都已成功映射！\n")

            print(f"✓ 问题症状列表已保存: {problem_path}")
            print(f"  未发现问题症状")

    def _find_potential_mappings(self, symptom: str) -> List[str]:
        """查找可能的映射"""
        suggestions = []

        # 检查是否包含已知症状
        for original, standard in self.original_to_standard.items():
            if symptom in original or original in symptom:
                suggestions.append(f"{standard}")

        # 检查相似症状
        similar = self._find_similar_symptoms_with_scores(symptom, threshold=0.5)
        for orig, score in similar[:3]:
            suggestions.append(f"{self.original_to_standard[orig]} (相似度: {score:.2f})")

        # 去重
        seen = set()
        unique_suggestions = []
        for sugg in suggestions:
            if sugg not in seen:
                seen.add(sugg)
                unique_suggestions.append(sugg)

        return unique_suggestions


def main():
    # 文件路径
    excel_file_path = r"G:\预诊AI\data\预诊数据集.xlsx"
    mapping_file_path = r"G:\预诊AI\data\症状标准化映射_完整.json"

    print("综合症状标准化系统")
    print("版本: 2.0")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    try:
        # 1. 初始化标准化器
        print("初始化标准化器...")
        standardizer = ComprehensiveSymptomStandardizer(mapping_file_path)

        # 2. 快速测试
        print("\n执行快速测试...")
        test_cases = [
            ("腰部疼痛", "应该映射到'腰痛'"),
            ("发热、咳嗽", "应该保持'发热、咳嗽'"),
            ("头痛头晕", "应该分割为'头痛、头晕'"),
            ("恶心呕吐", "应该映射为'恶心、呕吐'"),
            ("关节疼痛肿胀", "应该映射为'关节疼痛、肿胀'"),
        ]

        print("测试用例验证:")
        print("-" * 40)
        for original, expected_note in test_cases:
            result = standardizer.standardize_symptom_text(original)
            print(f"原始: {original}")
            print(f"结果: {result}")
            print(f"说明: {expected_note}")
            print(f"状态: {'✓' if original != result else '○'}")
            print("-" * 40)

        # 3. 处理完整数据集
        print("\n开始处理完整数据集...")
        result = standardizer.process_complete_dataset(excel_file_path)

        if result:
            print("\n处理摘要:")
            print(f"输出目录: {result['output_dir']}")
            print(f"总处理时间: {result['stats']['processing_time']:.1f}秒")

            # 显示一些示例
            if result['changed_examples']:
                print("\n标准化示例:")
                for i, example in enumerate(result['changed_examples'][:3], 1):
                    print(f"{i}. 行{example['row']} - {example['disease']}")
                    print(f"   原始: {example['original'][:80]}...")
                    print(f"   标准化: {example['standardized'][:80]}...")

        print("\n" + "=" * 80)
        print("所有处理完成！")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)

    except FileNotFoundError as e:
        print(f"\n✗ 文件未找到: {e}")
        print("请检查文件路径:")
        print(f"  Excel文件: {excel_file_path}")
        print(f"  映射文件: {mapping_file_path}")
    except Exception as e:
        print(f"\n✗ 处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()