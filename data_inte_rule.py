import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import time
import os
from tqdm import tqdm

# 1. 尝试正确的模型类
model_path = r"G:\预诊AI\Qwen2.5-VL-3B-Instruct"

# 对于 Qwen2.5-VL，应该使用 Qwen2_5_VLForConditionalGeneration
try:
    from transformers import Qwen2_5_VLForConditionalGeneration

    model_class = Qwen2_5_VLForConditionalGeneration
    print("使用 Qwen2_5_VLForConditionalGeneration")
except ImportError:
    # 如果找不到特定类，尝试使用通用的 AutoModelForCausalLM
    from transformers import AutoModelForCausalLM

    model_class = AutoModelForCausalLM
    print("使用 AutoModelForCausalLM")

# 2. 加载模型和分词器
print("加载模型和分词器...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = model_class.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()
print("模型加载完成")

# 3. 读取症状列表
print("读取症状列表...")
symptoms_file = r"G:\预诊AI\data\症状列表.txt"
with open(symptoms_file, "r", encoding="utf-8") as f:
    content = f.read().strip()
    symptoms = [s.strip() for s in content.split("，") if s.strip()]

print(f"总共有 {len(symptoms)} 个症状需要处理")


# 4. 定义处理函数
def standardize_symptom(symptom):
    prompt = f"""你是一个医学专家，请将以下医学症状标准化为一个标准的医学症状名称。
请直接给出最标准的名称，不要解释或添加其他内容。

原始症状：{symptom}

标准症状："""

    # 准备输入
    messages = [
        {"role": "user", "content": prompt}
    ]

    # 应用聊天模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # 对输入进行分词
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # 生成响应
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=30,
            temperature=0.1,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )

    # 解码响应
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 提取标准化症状
    if "标准症状：" in response:
        standard = response.split("标准症状：")[-1].strip()
    else:
        # 如果没有找到标签，尝试找到最后的有意义的内容
        lines = response.strip().split("\n")
        standard = lines[-1].strip() if lines else symptom

    # 清理
    standard = standard.strip("。，！？\"'")

    return standard


# 5. 处理所有症状
print(f"\n开始处理所有 {len(symptoms)} 个症状...")

# 创建进度条
progress_bar = tqdm(total=len(symptoms), desc="处理进度", unit="症状")

mapping = {}
failed_symptoms = []
batch_size = 100  # 每100个症状打印一次结果

for i, symptom in enumerate(symptoms):
    try:
        # 处理症状
        standard = standardize_symptom(symptom)

        # 添加到映射
        if standard not in mapping:
            mapping[standard] = []
        mapping[standard].append(symptom)

        # 更新进度条
        progress_bar.update(1)
        progress_bar.set_postfix({
            "已处理": f"{i + 1}/{len(symptoms)}",
            "标准症状数": len(mapping)
        })

        # 每处理100个症状打印一次中间结果
        if (i + 1) % batch_size == 0:
            print(f"\n{'=' * 60}")
            print(f"已处理 {i + 1} 个症状，当前有 {len(mapping)} 个标准症状")
            print(f"最近处理的10个症状：")
            recent_standard = list(mapping.items())[-10:] if len(mapping) >= 10 else list(mapping.items())
            for std, syns in recent_standard:
                print(f"  {std}: {len(syns)}个同义词")
            print(f"{'=' * 60}\n")

            # 每批保存一次中间结果，防止程序中断
            temp_output_file = r"G:\预诊AI\data\症状标准化映射_临时.json"
            with open(temp_output_file, "w", encoding="utf-8") as f:
                json.dump({
                    "mapping": mapping,
                    "failed": failed_symptoms,
                    "processed_count": i + 1
                }, f, ensure_ascii=False, indent=2)

        # 避免请求过快
        time.sleep(0.1)

    except Exception as e:
        failed_symptoms.append({
            "symptom": symptom,
            "error": str(e)
        })
        progress_bar.update(1)
        progress_bar.set_postfix({
            "已处理": f"{i + 1}/{len(symptoms)}",
            "失败": len(failed_symptoms)
        })

progress_bar.close()

# 6. 保存最终结果
print(f"\n{'=' * 60}")
print("处理完成！")
print(f"成功处理: {len(symptoms) - len(failed_symptoms)} 个症状")
print(f"处理失败: {len(failed_symptoms)} 个症状")
print(f"生成标准症状: {len(mapping)} 个")
print(f"{'=' * 60}")

# 保存完整的映射结果
output_file = r"G:\预诊AI\data\症状标准化映射_完整.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump({
        "total_symptoms": len(symptoms),
        "standardized_count": len(mapping),
        "failed_count": len(failed_symptoms),
        "mapping": mapping,
        "failed_symptoms": failed_symptoms
    }, f, ensure_ascii=False, indent=2)

print(f"\n完整映射已保存至: {output_file}")

# 保存简化版的映射（仅标准症状和同义词）
simple_output_file = r"G:\预诊AI\data\症状标准化映射_简化.json"
with open(simple_output_file, "w", encoding="utf-8") as f:
    json.dump(mapping, f, ensure_ascii=False, indent=2)

print(f"简化版映射已保存至: {simple_output_file}")

# 7. 打印统计信息
print(f"\n{'=' * 60}")
print("统计信息：")
print(f"{'=' * 60}")

# 按同义词数量排序
sorted_mapping = sorted(mapping.items(), key=lambda x: len(x[1]), reverse=True)

print(f"\n前20个最常见的标准症状：")
for i, (std, syns) in enumerate(sorted_mapping[:20]):
    print(f"{i + 1:2d}. {std:<20} ({len(syns)}个同义词)")

print(f"\n前20个最不常见的标准症状：")
for i, (std, syns) in enumerate(sorted_mapping[-20:] if len(sorted_mapping) >= 20 else sorted_mapping):
    print(f"{i + 1:2d}. {std:<20} ({len(syns)}个同义词)")

# 8. 打印失败的症状（如果有）
if failed_symptoms:
    print(f"\n{'=' * 60}")
    print(f"处理失败的 {len(failed_symptoms)} 个症状：")
    print(f"{'=' * 60}")

    for i, fail in enumerate(failed_symptoms[:20]):  # 只显示前20个失败的症状
        print(f"{i + 1:2d}. {fail['symptom']}")
        print(f"     错误: {fail['error']}")

    if len(failed_symptoms) > 20:
        print(f"... 还有 {len(failed_symptoms) - 20} 个失败的症状")

# 9. 生成映射规则文件（便于人工查看）
rules_file = r"G:\预诊AI\data\症状映射规则.txt"
with open(rules_file, "w", encoding="utf-8") as f:
    f.write("症状标准化映射规则\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"总症状数: {len(symptoms)}\n")
    f.write(f"标准症状数: {len(mapping)}\n")
    f.write(f"失败数: {len(failed_symptoms)}\n\n")
    f.write("映射规则:\n")
    f.write("-" * 60 + "\n")

    for i, (std, syns) in enumerate(sorted_mapping, 1):
        f.write(f"\n{i}. 标准症状: {std}\n")
        f.write(f"   同义词 ({len(syns)}个):\n")

        # 每行显示5个同义词
        for j in range(0, len(syns), 5):
            f.write(f"      {', '.join(syns[j:j + 5])}\n")

print(f"\n映射规则文档已保存至: {rules_file}")
print(f"{'=' * 60}")
print("所有处理完成！")