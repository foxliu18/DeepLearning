import html
import os


def txt_to_xml(input_txt_path, output_xml_path):
    """读取中英对照 txt 并生成 XML 文件

    格式: <item id="中文" text="英文" note="" />
    """
    if not os.path.exists(input_txt_path):
        print(f"[错误] 输入文件不存在: {input_txt_path}")
        return

    xml_lines = []
    # 添加标准 XML 声明和根节点（如果不需要根节点可删除这两行）
    xml_lines.append('<?xml version="1.0" encoding="utf-8"?>')
    xml_lines.append("<items>")

    valid_count = 0

    with open(input_txt_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # 跳过空行

            # 按第一个空格/制表符切分：前面是中文，后面全是英文（英文内部允许有空格）
            parts = line.split(maxsplit=1)

            if len(parts) == 2:
                cn, en = parts[0].strip(), parts[1].strip()

                # 对 XML 属性中的特殊字符进行安全转义（如 " 变成 &quot;）
                cn_esc = html.escape(cn, quote=True)
                en_esc = html.escape(en, quote=True)

                # 按要求的格式构造标签（属性间用 tab \t 分隔）
                tag = f'\t<item id="{cn_esc}"\ttext="{en_esc}"\tnote="" />'
                xml_lines.append(tag)
                valid_count += 1
            else:
                print(f"[警告] 第 {line_num} 行格式不符，已跳过: {line}")

    xml_lines.append("</items>")

    # 写入 XML 文件
    with open(output_xml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(xml_lines) + "\n")

    print(f"转换成功！共生成 {valid_count} 条 XML 标签。")
    print(f"输出文件保存在: {os.path.abspath(output_xml_path)}")


# ================= 使用配置 =================
if __name__ == "__main__":
    # 输入的中英文对照 txt 路径
    INPUT_TXT = "chinese_eng_strings.txt"

    # 输出的 xml 路径
    OUTPUT_XML = "translation.xml"

    txt_to_xml(INPUT_TXT, OUTPUT_XML)