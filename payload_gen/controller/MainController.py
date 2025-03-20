import threading

from PyQt5.QtWidgets import QMainWindow, QListWidgetItem, QFileDialog
from pyexpat.errors import messages

from payload_gen.ui.MainWindow_ui import Ui_MainWindow

from payload_gen.utils.XMLParse import XMLParse
from payload_gen.utils.MulticastTool import MulticastTool
from payload_gen.controller.InputWidget import InputWidget
from payload_gen.controller.PackageSelectDialog import PackageSelectDialog


class MainController(QMainWindow):
    def __init__(self):
        super().__init__()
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

    def send_msg(self):
        if self.multicast is None:
            print("Multicast not initialized")
            return
        byteArray = self.get_byte_msg_to_send()

        self.multicast.send_message(byteArray)

    def initMulticast(self):
        self.group_ip = self.ui.group_ip_lineEdit.text()
        self.group_port = int(self.ui.group_port_lineEdit.text())
        self.bind_port = int(self.ui.local_port_lineEdit.text())
        self.multicast = MulticastTool(self.group_ip, self.group_port, self.bind_port)
        if self.multicast is None:
            print("Multicast initialize failed")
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

    def add_item_to_list(self):
        item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
        widget = InputWidget()  # 创建自定义的输入框组件
        item.setSizeHint(widget.sizeHint())  # 设置行高
        self.ui.listWidget.addItem(item)  # 添加项
        self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
        self.itemList.append(item)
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
        else:
            self.ui.state_textBrowser.append("文件不存在")

        ## 解析xml文件
        self.xml_parser = XMLParse(file_path)
        self.xml_parser.parse_xml()
        packages = self.xml_parser.get_all_package()

        dialog = PackageSelectDialog(packages)
        dialog.packageSelected.connect(self.receive_checked_package )
        dialog.exec_()


    def receive_checked_package(self, package_node):
        """
        接受dialog返回选的package，根据选中的package获取message中的变量，
        根据获取data标签制作ListWidget内容
        """
        if package_node is None:
            return
        self.ui.listWidget.clear()
        self.xml_parser.find_all_variable_from_message()
        self.fill_package_ui(package_node)
        messages_info = self.xml_parser.package_dict[package_node.id].message_list


    def fill_package_ui(self, package_node):
        self.ui.package_id_lineEdit.setText(package_node.id)
        self.ui.package_note_lineEdit.setText(package_node.note)
        self.ui.msg_id_lineEdit.setText(package_node.message_list[0].id)
        self.ui.msg_size_lineEdit.setText(package_node.message_list[0].size)
        self.create_input_widget(package_node.message_list[0])

    def create_input_widget(self, message):

        for data in message.data_list:
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = InputWidget(data)  # 创建自定义的输入框组件
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
            self.itemList.append(item)