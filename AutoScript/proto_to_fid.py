import os
import re


def extract_name_and_note(file_path):
    """从 XML/文本文件中提取每个 <data> 标签的 name 和 note 属性"""
    if not os.path.exists(file_path):
        print(f"[错误] 文件不存在: {file_path}")
        return []

    # 正则表达式：分别匹配 name="..." 和 note="..." 里面的内容
    # 兼容单引号或双引号包裹的属性值
    pattern = re.compile(r'<data\b[^>]*?\bname=["\'](.*?)["\'][^>]*?\bnote=["\'](.*?)["\']', re.DOTALL)

    # 备用正则（防止属性顺序颠倒，比如 note 在 name 前面）
    # 如果上面没匹配到，可以用更通用的属性提取方式
    results = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line or not line.startswith("<data"):
                continue

            # 提取 name
            name_match = re.search(r'\bname=["\'](.*?)["\']', line)
            # 提取 note
            note_match = re.search(r'\bnote=["\'](.*?)["\']', line)

            if name_match and note_match:
                name_val = name_match.group(1)
                note_val = note_match.group(1)
                results.append({"name": name_val, "note": note_val})
            else:
                print(f"[警告] 第 {line_num} 行未能完整提取 name 或 note: {line}")

    return results


# ================= 使用示例 =================
if __name__ == "__main__":
    # 假设你的文件名为 data.txt 或 input.txt
    target_file = "./input/data.txt"

    extracted_data = extract_name_and_note(target_file)

    # print(f"共提取到 {len(extracted_data)} 条数据：\n")
    # print(f"{'NAME':<35} | {'NOTE'}")
    # print("-" * 60)
    # for item in extracted_data:
    #     print(f"{item['name']:<35} | {item['note']}")

    for item in extracted_data:
        name = item["name"]
        note = item["note"]
        print(f'<data data_name="{name}" data_type="int16" value="0" unit="" info_en="" info="{note}" method=""/>')

    # 如果你想把提取结果保存为新的 txt 或 csv 格式
    # with open("extracted_output.txt", "w", encoding="utf-8") as out:
    #     for item in extracted_data:
    #         out.write(f'{item["name"]}\t{item["note"]}\n')