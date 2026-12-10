import xml.etree.ElementTree as ET
import pandas as pd


def parse_fault_xml(xml_file_path, excel_file_path):
    try:
        # 1. 解析 XML 文件
        tree = ET.parse(xml_file_path)
        root = tree.getroot()

        data = []

        # 2. 查找所有的 'fault' 标签
        # './/fault' 表示在整个 XML 结构中递归查找名为 fault 的标签
        for fault in root.findall('.//fault'):
            # 使用 .get() 方法获取属性值
            f_name = fault.get('fault_name')
            f_level = fault.get('fault_level')
            f_sys = fault.get('sys')
            f_note = fault.get('name')

            # 将提取到的数据放入字典
            data.append({
                'system': f_sys,
                'code': f_note,
                'fault_name': f_name,
                'fault_level': f_level
            })

        # 3. 将数据转换为 DataFrame
        df = pd.DataFrame(data)

        # 4. 写入 Excel
        df.to_excel(excel_file_path, index=False, engine='openpyxl')

        print(f"解析成功！共提取 {len(data)} 条数据，已保存至: {excel_file_path}")

    except Exception as e:
        print(f"发生错误: {e}")


# --- 调用执行 ---
# 假设你的文件名是 data.txt
parse_fault_xml('fault_list_fc.xml', '故障信息列表.xlsx')