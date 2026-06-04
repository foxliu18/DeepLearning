from PyQt6 import uic
from PyQt6.QtWidgets import QWidget

from payload_gen.ui.FrameAnalyse_ui import Ui_FrameAnalyse


class FrameAnalyseController(QWidget):
    def __init__(self, xml_parse):
        super().__init__()
        self.ui = Ui_FrameAnalyse()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi('./ui/FrameAnalyse.ui', baseinstance=self)
        self.setWindowTitle("帧分解")
        self.ui.pushButton.clicked.connect(self.analyse_data)

        self.xml = xml_parse
    def read_by_line(self):
        cursor = self.ui.input_textEdit.textCursor()
        cursor.movePosition(cursor.Start)  # 移动到文档开头

        while True:
            cursor.movePosition(cursor.EndOfLine, cursor.KeepAnchor)  # 选中当前行
            line_text = cursor.selectedText()  # 获取选中文本
            print(line_text)  # 处理当前行

            if cursor.atEnd():  # 如果到达文档末尾
                break

            cursor.movePosition(cursor.Down)  # 移动到下一行
            cursor.movePosition(cursor.StartOfLine)  # 移动到行首

    def analyse_data(self):
        self.ui.output_textEdit.clear()
        data = self.ui.input_textEdit.toPlainText()
        data = data.split(" ")
        frame_size = len(data)
        header_ptr = 0
        header = ' '.join(i for i in data[0:11])
        self.ui.output_textEdit.append(header)
        header_ptr = header_ptr + 11  ## 数据读取指针
        while header_ptr < frame_size - 2: ## 读取数据包直到读取所有数据
            package_id = '0x' + data[header_ptr]
            package_i = self.xml.find_package_by_id(package_id) ## 获取数据包
            if package_i is not None:
                package_len = int(data[header_ptr + 1], 16) ## 数据包长度
                package_data = data[header_ptr+2:header_ptr+package_len+2] ## 截取数据包数据
                self.ui.output_textEdit.append('-'*32)
                self.ui.output_textEdit.append(package_i.note + " 长度: " + str(int(data[header_ptr+1], 16)))
                package_header = ' '.join(i for i in data[header_ptr:header_ptr+2]) ## 数据包ID 和 数据包长度
                self.ui.output_textEdit.append(package_header)
                msg_id_list = self.xml.find_all_message_id_by_package_id(package_id) ## 获取数据包下的所有 message id
                msg_id = '0x' + package_data[0].upper()
                if int(msg_id, 0) in msg_id_list: ## 判断数据包第一字节是否为message id
                    msg = self.xml.get_msg_from_package(package_id, msg_id) ## 获取与数据包对应的 message 结构
                    ## 有 message id
                    self.ui.output_textEdit.append(msg.note)
                    self.ui.output_textEdit.append(package_data[0].upper())
                    if package_len > 1:
                        pt_len = 0
                        while (pt_len + 10) < package_len: ## 十个字节一行输出
                            out_str = ' '.join(i for i in package_data[pt_len+1:pt_len+11])
                            self.ui.output_textEdit.append(out_str)
                            pt_len += 10
                        if pt_len + 1 != package_len:
                            out_str = ' '.join(i for i in package_data[pt_len+1:])
                            self.ui.output_textEdit.append(out_str)
                else:
                    '''没有 message id, 直接打印信息'''
                    pt_len = 0
                    while (pt_len + 10) < package_len:
                        out_str = ' '.join(i for i in package_data[pt_len:pt_len+10])
                        self.ui.output_textEdit.append(out_str)
                        pt_len += 10
                    if pt_len != package_len:
                        out_str = ' '.join(i for i in package_data[pt_len:])
                        self.ui.output_textEdit.append(out_str)

                header_ptr += (package_len+2)
            else:
                self.ui.output_textEdit.append(data[header_ptr])
                header_ptr += 1
        self.ui.output_textEdit.append('-' * 32)
        out_str = ' '.join(i for i in data[header_ptr:])
        self.ui.output_textEdit.append(out_str)
