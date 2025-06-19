from PyQt5.QtWidgets import QWidget

from payload_gen.ui.FrameAnalyse_ui import Ui_FrameAnalyse


class FrameAnalyseController(QWidget):
    def __init__(self, xml_parse):
        super().__init__()
        self.ui = Ui_FrameAnalyse()
        self.ui.setupUi(self)
        self.setWindowTitle("帧分解")
        self.ui.pushButton.clicked.connect(self.analyse_data)

        self.xml = xml_parse

    def analyse_data(self):
        self.ui.output_textEdit.clear()
        data = self.ui.input_textEdit.toPlainText()
        data = data.split(" ")
        frame_size = len(data)
        header_ptr = 0
        header = ' '.join(i for i in data[0:11])
        self.ui.output_textEdit.append(header)
        header_ptr = header_ptr + 11
        while header_ptr < frame_size - 2:
            package_id = '0x' + data[header_ptr]
            package_i = self.xml.find_package_by_id(package_id)
            if package_i is not None:
                package_len = int(data[header_ptr + 1], 16)
                package_data = data[header_ptr+2:header_ptr+package_len+2]
                self.ui.output_textEdit.append('-'*32)
                self.ui.output_textEdit.append(package_i.note)
                package_header = ' '.join(i for i in data[header_ptr:header_ptr+2])
                self.ui.output_textEdit.append(package_header)
                msg_id_list = self.xml.find_all_message_id_by_package_id(package_id)
                msg_id = '0x' + package_data[0].upper()
                if msg_id in msg_id_list:
                    msg = self.xml.get_msg_from_package(package_id, msg_id)
                    ## 有 message id
                    self.ui.output_textEdit.append(msg.note)
                    self.ui.output_textEdit.append(msg_id)
                    msg_data = package_data[1:]
                    if package_len > 1:
                        pt_len = 0
                        while (pt_len + 10) < package_len:
                            out_str = ' '.join(i for i in msg_data[pt_len:pt_len+10])
                            self.ui.output_textEdit.append(out_str)
                            pt_len += 10
                        out_str = ' '.join(i for i in data[pt_len+1:])
                        self.ui.output_textEdit.append(out_str)
                else:
                    '''没有 message id, 直接打印信息'''
                    pt_len = 0
                    while (pt_len + 10) < package_len:
                        out_str = ' '.join(i for i in package_data[pt_len:pt_len+10])
                        self.ui.output_textEdit.append(out_str)
                        pt_len += 10
                    out_str = ' '.join(i for i in package_data[pt_len:])
                    self.ui.output_textEdit.append(out_str)

                header_ptr += (package_len+2)
            else:
                header_ptr += 1


