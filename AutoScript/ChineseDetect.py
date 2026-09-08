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
    """自动适配编码读取文件（utf-8, gbk 等）"""
    for enc in ["utf-8", "gbk", "gb18030", "latin-1"]:
        try:
            with open(file_path, "r", encoding=enc) as f:
                return f.readlines()
        except (UnicodeDecodeError, LookupError):
            continue
    return None


def extract_from_file(file_path):
    """提取单个文件中的所有带引号中文字符串"""
    lines = read_file_safe(file_path)
    if lines is None:
        print(f"[跳过] 无法读取文件: {file_path}")
        return []

    results = []
    for line in lines:
        for match in CPP_STRING_PATTERN.finditer(line):
            content = match.group(1) if match.group(1) is not None else match.group(3)
            # 只要包含中文就提取
            if content and CHINESE_PATTERN.search(content):
                # match.group(0) 是包含引号的完整字符串，如 "错误信息"
                results.append(match.group(0))
    return results


def process_cpp_chinese(input_path, output_txt_path):
    """处理输入路径（文件或目录），去重并导出为 TXT"""
    raw_matches = []

    # 1. 扫描文件/目录
    if os.path.isfile(input_path):
        raw_matches.extend(extract_from_file(input_path))
    elif os.path.isdir(input_path):
        extensions = (".cpp", ".c", ".h", ".hpp", ".cc", ".cxx")
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(extensions):
                    full_path = os.path.join(root, file)
                    raw_matches.extend(extract_from_file(full_path))
    else:
        print(f"[错误] 路径不存在: {input_path}")
        return

    # 2. 去重并保持原有顺序
    unique_matches = list(dict.fromkeys(raw_matches))

    # 3. 写入 txt 文件
    with open(output_txt_path, "w", encoding="utf-8") as f:
        for item in unique_matches:
            f.write(item + "\n")

    print("=" * 40)
    print(f"扫描总计匹配到: {len(raw_matches)} 处中文字符串")
    print(f"去重后剩余:     {len(unique_matches)} 条唯一记录")
    print(f"结果已成功导出至: {os.path.abspath(output_txt_path)}")
    print("=" * 40)


# ================= 配置与运行 =================
if __name__ == "__main__":
    # 待扫描的目标：可以是【单个 C++ 文件】或【整个项目文件夹】
    TARGET_PATH = r"./wnd"  # 例如: r"D:\MyCppProject\src" 或 r"main.cpp"

    # 输出的 txt 文件路径
    OUTPUT_FILE = r"unique_chinese_strings.txt"

    process_cpp_chinese(TARGET_PATH, OUTPUT_FILE)