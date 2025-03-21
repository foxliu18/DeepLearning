from PyQt5.QtWidgets import QMainWindow, QListWidgetItem, QFileDialog

from payload_gen.widget.InputWidget import InputWidget
from payload_gen.ui.MainWindow_ui import Ui_MainWindow
from payload_gen.utils.MulticastTool import MulticastTool
from payload_gen.utils.XMLParse import XMLParse


class MainController(QMainWindow):
    def __init__(self):
        super().__init__()
        self.checked_package = None
        self.checked_message = None
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.multicast = None
        self.group_ip = ''
        self.group_port = 0
        self.bind_port = 0
        self.itemList = []

        self.filePath = ''

        self.xml_parser = None

        self.__init_widget__()

    def __init_widget__(self):
        self.ui.group_ip_lineEdit.setText("225.0.0.22")
        self.ui.group_port_lineEdit.setText("6062")
        self.ui.local_port_lineEdit.setText("6064")

        self.ui.pushButton.clicked.connect(self.send_msg)
        self.ui.conn_pBtn.clicked.connect(self.initMulticast)
        self.ui.action_add_file.triggered.connect(self.open_file_dialog)
        self.ui.msg_id_comboBox.currentTextChanged.connect(self.change_msg)
        self.ui.package_comboBox.currentTextChanged.connect(self.change_package)

    def send_msg(self):
        if self.multicast is None:
            self.ui.state_textBrowser.append("Multicast not initialized")
            return
        byteArray = self.get_byte_msg_to_send()

        self.multicast.send_message(byteArray)
        byte_str = ' '.join(format(byte, '02x') for byte in byteArray).upper()
        self.ui.state_textBrowser.append(byte_str)

    def initMulticast(self):
        self.group_ip = self.ui.group_ip_lineEdit.text()
        self.group_port = int(self.ui.group_port_lineEdit.text())
        self.bind_port = int(self.ui.local_port_lineEdit.text())
        self.multicast = MulticastTool(self.group_ip, self.group_port, self.bind_port)
        if self.multicast is None:
            self.ui.state_textBrowser.append("Multicast initialize failed")
            return
        self.multicast.setup_send()

    def closeEvent(self, event):
        if self.multicast is not None:
            self.multicast.stop_receiving()

    def get_byte_msg_to_send(self):
        byteArray = bytearray()
        byteArray.extend(self.group_port.to_bytes(2, byteorder='little'))
        byteArray.extend(self.bind_port.to_bytes(2, byteorder='little'))
        return byteArray

    def open_file_dialog(self):
        # 打开文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择文件",
            "",  # 起始目录 (空字符串表示当前目录)
            "所有文件 (*.*);;文本文件 (*.txt);;Python 文件 (*.py)"  # 文件类型过滤器
        )

        if file_path:
            self.filePath = file_path
            self.ui.state_textBrowser.append("打开文件: " + file_path)
            self.setWindowTitle(file_path)
        else:
            self.ui.state_textBrowser.append("文件不存在")

        ## 解析xml文件
        self.xml_parser = XMLParse(file_path)
        self.xml_parser.parse_xml()
        packages = self.xml_parser.get_all_package()
        self.checked_package = packages[0]
        self.ui.package_comboBox.clear()
        for package in packages:
            self.ui.package_comboBox.addItem(package.id + "_" + package.note)


    def fill_package_ui(self, package_node):
        self.ui.package_comboBox.setCurrentText(package_node.id + "_" + package_node.note)
        if len(package_node.message_list) > 0:
            self.ui.msg_id_comboBox.clear()
            for message in package_node.message_list:
                if message.id == "":
                    self.ui.msg_id_comboBox.addItem(message.note)
                else:
                    self.ui.msg_id_comboBox.addItem(message.id + "_" + message.note)
        self.ui.msg_id_comboBox.setCurrentText(package_node.message_list[0].id)
        self.ui.msg_size_lineEdit.setText(package_node.message_list[0].size)
        self.create_input_widget(package_node.message_list[0])

    def create_input_widget(self, message):
        if message is None:
            return
        for data in message.data_list:
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = InputWidget(data)  # 创建自定义的输入框组件
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
            self.itemList.append(item)

    def change_msg(self, current_id):
        if current_id is None or len(current_id) == 0:
            self.ui.state_textBrowser.append("Message not found")
            return
        self.checked_message = None
        self.ui.listWidget.clear()
        for message in self.checked_package.message_list:
            if current_id == (message.id + "_"+ message.note) or current_id == message.note:
                self.ui.msg_size_lineEdit.setText(message.size)
                self.create_input_widget(message)
                self.checked_message = message
                break

    def change_package(self, package_id_note):
        if package_id_note is None or len(package_id_note) == 0:
            return
        pkg_id_list = package_id_note.split("_")
        self.checked_package = self.xml_parser.find_package_by_id(pkg_id_list[0])
        self.ui.msg_id_comboBox.clear()
        if self.checked_package is None:
            self.ui.listWidget.clear()
            self.ui.msg_size_lineEdit.setText("")
            self.ui.state_textBrowser.append("Package not found")
            return

        for msg in self.checked_package.message_list:
            if msg.id == "":
                self.ui.msg_id_comboBox.addItem(msg.note)
                self.ui.msg_id_comboBox.setCurrentText(self.checked_package.message_list[0].note)
            else:
                self.ui.msg_id_comboBox.addItem(msg.id + "_" + msg.note)
                self.ui.msg_id_comboBox.setCurrentText(self.checked_package.message_list[0].id + "_" +self.checked_package.message_list[0].note)