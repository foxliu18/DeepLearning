import os
import re

# 匹配 C++ 字符串字面量（包含普通字符串、转义引号 \"、u8/L/u/U 前缀、R"(...)" 原始字符串）
CPP_STRING_PATTERN = re.compile(
    r'(?:u8|u|U|L)?'  # 可选前缀
    r'(?:'
    r'"((?:\\.|[^"\\])*)"|'  # 普通双引号字符串
    r'R"([^(]*)\((.*?)\)\2"'  # C++11 Raw String
    r")",
    re.DOTALL,
)

# 匹配中文字符
CHINESE_PATTERN = re.compile(r"[\u4e00-\u9fa5]")


def read_file_safe(file_path):
    """自动适配编码读取文件（utf-8-sig 能自动处理带 BOM 的 txt，gbk 等）"""
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030", "latin-1"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, LookupError):
            continue
    return None


def load_ignore_list(ignore_txt_path):
    """加载忽略列表文件，返回一个集合 (Set)

    同时存储【带引号】和【不带引号】的版本，确保各种匹配都能成功。
    """
    ignore_set = set()
    if not os.path.exists(ignore_txt_path):
        print(f"[提示] 未找到忽略列表文件: {ignore_txt_path} (将不使用过滤)")
        return ignore_set

    lines = read_file_safe(ignore_txt_path)
    if lines:
        for line in lines:
            cleaned = line.strip()
            # 跳过空行或注释行 (# 开头的行)
            if not cleaned or cleaned.startswith("#"):
                continue

            # 1. 存入原始读取的文本
            ignore_set.add(cleaned)

            # 2. 去除可能存在的首尾引号 (例如 "正常" -> 正常)
            unquoted = cleaned.strip('"\'')
            ignore_set.add(unquoted)

            # 3. 加上双引号的版本 (例如 正常 -> "正常")
            quoted = f'"{unquoted}"'
            ignore_set.add(quoted)

    print(
        f"[提示] 成功加载忽略词: {len(lines) if lines else 0} 行，生成清洗后过滤规则: {len(ignore_set)} 条"
    )
    return ignore_set


def extract_from_file(file_path, ignore_set):
    """提取单个文件中的所有带引号中文字符串（已过滤忽略列表）"""
    lines = read_file_safe(file_path)
    if lines is None:
        print(f"[跳过] 无法读取文件: {file_path}")
        return []

    results = []
    for line in lines:
        for match in CPP_STRING_PATTERN.finditer(line):
            full_match = match.group(0)  # 带引号的完整字符串，如 "正常"
            content = match.group(1) if match.group(1) is not None else match.group(3)  # 不带引号的内容，如 正常

            # 1. 必须包含中文
            if content and CHINESE_PATTERN.search(content):
                # 2. 检查是否在忽略列表中
                # 比对：1. 完整匹配(带引号)  2. 内部文字匹配(不带引号)
                if full_match in ignore_set or content in ignore_set:
                    continue  # 命中忽略，跳过

                results.append(full_match)

    return results


def process_cpp_chinese(input_path, output_txt_path, ignore_txt_path):
    """处理输入路径（文件或目录），过滤忽略词，去重并导出为 TXT"""
    # 1. 加载忽略列表
    ignore_set = load_ignore_list(ignore_txt_path)

    raw_matches = []

    # 2. 扫描文件/目录
    if os.path.isfile(input_path):
        raw_matches.extend(extract_from_file(input_path, ignore_set))
    elif os.path.isdir(input_path):
        extensions = (".cpp", ".c", ".h", ".hpp", ".cc", ".cxx")
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(extensions):
                    full_path = os.path.join(root, file)
                    raw_matches.extend(extract_from_file(full_path, ignore_set))
    else:
        print(f"[错误] 路径不存在: {input_path}")
        return

    # 3. 去重并保持原有顺序
    unique_matches = list(dict.fromkeys(raw_matches))

    # 4. 写入 txt 文件
    with open(output_txt_path, "w", encoding="utf-8") as f:
        for item in unique_matches:
            f.write(item + "\n")

    print("=" * 40)
    print(f"过滤后剩余匹配: {len(unique_matches)} 条唯一记录")
    print(f"结果已成功导出至: {os.path.abspath(output_txt_path)}")
    print("=" * 40)


# ================= 配置与运行 =================
if __name__ == "__main__":
    # 待扫描的 C++ 项目文件夹或单文件
    TARGET_PATH = r"./wnd"

    # 忽略列表文件路径
    IGNORE_FILE = r"input/name.txt"

    # 输出的 txt 文件路径
    OUTPUT_FILE = r"input/filtered_chinese_strings.txt"

    process_cpp_chinese(TARGET_PATH, OUTPUT_FILE, IGNORE_FILE)