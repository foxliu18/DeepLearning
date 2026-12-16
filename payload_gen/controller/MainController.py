import functools
import ipaddress
import os
import threading

import pandas as pd
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QMainWindow, QListWidgetItem, QFileDialog

from controller.FrameAnalyseController import FrameAnalyseController
from controller.FrameConfigController import FrameConfigController
from entity.NodeEntity import DataNode, PackageNode
from ui.MainWindow_ui import Ui_MainWindow
from utils import ConfigUtil
from utils.FrameStruct import data_frame_construct
from utils import MulticastTool
from utils import XMLParse
from widget.InputWidget import InputWidget


def catch_errors(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception as e:
            self.ui.state_textBrowser.append(f"⚠️ 警告：函数执行出错 -> {e}")
            # 这里可以写日志到文件
            return None  # 或者返回默认值

    return wrapper

class MainController(QMainWindow):
    def __init__(self):
        super().__init__()
        self.bind_ip = None
        self.configUtil = ConfigUtil()
        self.ini_config_dict = None
        self.checked_package = None
        self.checked_message = None
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi('./ui/MainWindow.ui', baseinstance=self)
        self.multicast = None
        self.group_ip = ''
        self.group_port = 0
        self.bind_port = 0
        self.itemList = []
        self.frame_count = 0
        self.timer = QTimer()
        self.send_interval = 0
        self.filePath = ''
        self.xml_parser = None
        self.frame_analyser = None
        self.linked_state = False  # 链接状态
        self.rec_state = False # 接收数据状态
        self.__init_widget__()

    def __init_widget__(self):
        ini_config_dict = self.configUtil.read_ini_config()
        self.ini_config_dict = ini_config_dict
        if ini_config_dict is not None:
            if ini_config_dict["ip"] is not None:
                self.ui.group_ip_lineEdit.setText(ini_config_dict["ip"])
            else:
                self.ui.group_ip_lineEdit.setText("225.0.0.22")

            if ini_config_dict["local_port"] is not None:
                self.ui.local_port_lineEdit.setText(str(ini_config_dict["local_port"]))
            else:
                self.ui.local_port_lineEdit.setText("6064")

            if ini_config_dict["host_port"] is not None:
                self.ui.group_port_lineEdit.setText(str(ini_config_dict["host_port"]))
            else:
                self.ui.group_port_lineEdit.setText("6062")
        else:
            self.ui.group_ip_lineEdit.setText("226.0.0.22")
            self.ui.local_port_lineEdit.setText("7001")
            self.ui.group_port_lineEdit.setText("7008")
            ini_config_dict = {"ip": "226.0.0.22", "local_port": "7001",
                               "host_port": "7008"}
            self.configUtil.write_ini_config(ini_config_dict)


        self.ui.send_pBtn.clicked.connect(self.send_msg)
        ## 默认是带状态的click信号，参函数需要接收该bool参数，不带状态的按键是固定false，可以checked的会根据按键选中状态返回
        self.ui.conn_pBtn.clicked[()].connect(self.link_multicast)
        # self.ui.conn_pBtn.clicked.connect(self.initMulticast)
        self.ui.action_add_file.triggered.connect(self.open_file_dialog)
        self.ui.f_action.triggered.connect(self.frame_config)
        self.ui.rece_action.triggered.connect(self.rec_data_func)
        self.ui.action_name_out.triggered.connect(self.parameters_out)
        self.ui.action_cmd_out.triggered.connect(self.cmd_out)
        self.ui.actionzu.triggered.connect(self.open_frame_analyse)
        self.ui.msg_id_comboBox.currentTextChanged.connect(self.change_msg)
        self.ui.package_comboBox.currentTextChanged.connect(self.change_package)
        self.timer.timeout.connect(self.send_msg)
        self.ui.auto_send_checkBox.stateChanged.connect(self.is_auto_send)
        self.ui.state_textBrowser.setMouseTracking(True)
        self.ui.add_pushButton.clicked.connect(self.add_blank_item)
        self.ui.minu_pushButton.clicked.connect(self.minus_item)
        self.ui.state_textBrowser.installEventFilter(self)

        self.ui.send_pBtn.setEnabled(False)

    def rec_data_func(self):
        if self.rec_state:
            self.rec_state = False
        else:
            self.rec_state = True



    def cmd_out(self):
        names_list = []
        note_list = []
        out_type_list = []

        if self.xml_parser is None:
            return

        packages = self.xml_parser.get_all_package()
        for package in packages:
            if package.rw == "w":
                names_list.append(" ")
                note_list.append(package.note)
                out_type_list.append(" ")
                for message in package.message_list:
                    for data in message.data_list:
                        names_list.append(data.name)
                        note_list.append(data.note)
                        out_type_list.append(data.out_type)
        try:
            data_frame = pd.DataFrame({'note': note_list, 'names': names_list, 'out_type': out_type_list})
            data_frame.to_excel(f"output_names.xlsx", index=False, engine='openpyxl')
            self.ui.state_textBrowser.append(f"指令名导出完成")
        except Exception as e:
            self.ui.state_textBrowser.append(f"{e}")



    def parameters_out(self):
        names_list = []
        note_list = []
        out_type_list = []

        if self.xml_parser is None:
            return

        packages = self.xml_parser.get_all_package()
        for package in packages:
            if package.rw == "r":
                names_list.append(" ")
                note_list.append(package.note)
                out_type_list.append(" ")
                for message in package.message_list:
                    for data in message.data_list:
                        names_list.append(data.name)
                        note_list.append(data.note)
                        out_type_list.append(data.out_type)
        try:
            data_frame = pd.DataFrame({'note': note_list, 'names': names_list, 'out_type': out_type_list})
            data_frame.to_excel(f"output_names.xlsx", index=False, engine='openpyxl')
            self.ui.state_textBrowser.append(f"变量名导出完成")
        except Exception as e:
            self.ui.state_textBrowser.append(f"{e}")


    def open_frame_analyse(self):
        if self.xml_parser is None:
            self.ui.state_textBrowser.append("Please select a proto file first")
            return
        self.frame_analyser = FrameAnalyseController(self.xml_parser)
        self.frame_analyser.show()


    def delete_item(self, item):
        row = self.ui.listWidget.row(item)
        self.ui.listWidget.takeItem(row)
    def minus_item(self):
        for item in self.ui.listWidget.selectedItems():
            self.ui.listWidget.takeItem(self.ui.listWidget.row(item))

    def add_blank_item(self):
        item = QListWidgetItem()  # 创建列表项
        data = DataNode()
        data.type = "data"
        data.begin_byte = "0"
        data.len_bit = '0'
        if self.checked_package is None:
            self.checked_package = PackageNode()
        widget = InputWidget(item, data)  # 创建自定义的输入框组件
        widget.input_error.connect(self.error_handler)
        widget.delete_requested.connect(self.delete_item)
        item.setSizeHint(widget.sizeHint())  # 设置行高
        for itemChecked in self.ui.listWidget.selectedItems():
            index =  self.ui.listWidget.row(itemChecked)
            self.ui.listWidget.insertItem(index, item)
            self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
            self.itemList.append(item)
            return

        self.ui.listWidget.addItem(item)  # 添加项
        self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
        self.itemList.append(item)

    def  mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.ui.state_textBrowser.clear()

    @catch_errors
    def is_auto_send(self, state):
        """
        连续发送按键选中，设定连续发送间隔时间
        :param state:
        """
        ini_frame_dict = self.configUtil.read_ini_frame_config()
        if ini_frame_dict['time_interval'] == '' or ini_frame_dict['time_interval'] == 0:
            self.send_interval = 1000
        else:
            try:
                self.send_interval = int(ini_frame_dict["time_interval"])
            except ValueError as e:
                self.send_interval = 1000
        if state == 0:
            """
            按键未选中
            """
            self.timer.stop()
            self.ui.group_ip_lineEdit.setEnabled(True)
            self.ui.local_port_lineEdit.setEnabled(True)
            self.ui.group_port_lineEdit.setEnabled(True)
            self.ui.send_pBtn.setDisabled(False)
            self.ui.conn_pBtn.setDisabled(False)
        elif state == 2:
            """
            按键选中
            """
            self.ui.group_ip_lineEdit.setEnabled(False)
            self.ui.local_port_lineEdit.setEnabled(False)
            self.ui.group_port_lineEdit.setEnabled(False)

    @catch_errors
    def send_msg(self,*args):
        """
        发送消息按键处理函数
        :param args:
        :return:
        """
        # if self.multicast is None:
        #     if not self.initMulticast():
        #         self.ui.state_textBrowser.append("Multicast not initialized, try to click the link button again")
        #         return
        byteArray: bytearray | None = self.get_byte_msg_to_send()
        if byteArray is None:
            self.ui.state_textBrowser.append("Frame Data is None")
            return

        try:
            self.multicast.send_message(byteArray)
        except ValueError as e:
            self.ui.state_textBrowser.append(f"{e}")
            return
        except RuntimeError as e:
            self.ui.state_textBrowser.append(f"{e}")
            return
        except Exception as e:
            self.ui.state_textBrowser.append(f"{e}")
            return

        byte_str = str(self.frame_count) + ':' +str(len(byteArray)) + ' ['+ ' '.join(format(byte, '02x') for byte in byteArray).upper() +']'
        self.ui.state_textBrowser.append(byte_str)
        self.frame_count += 1
        self.frame_count &= 0xFFFFFFFF
        if self.ui.auto_send_checkBox.isChecked():
            self.timer.start(self.send_interval)
            self.ui.send_pBtn.setDisabled(True)
            self.ui.conn_pBtn.setDisabled(True)
        else:
            self.timer.stop()
            self.ui.send_pBtn.setDisabled(False)
            self.ui.conn_pBtn.setDisabled(False)

    @catch_errors
    def link_multicast(self):
        if not self.linked_state:  # 未连接状态
            if self.initMulticast():
                self.ui.state_textBrowser.append("link success")
                self.ui.group_ip_lineEdit.setEnabled(False)
                self.ui.local_port_lineEdit.setEnabled(False)
                self.ui.group_port_lineEdit.setEnabled(False)
                self.ui.conn_pBtn.setText("断开")
                self.linked_state = True
                self.ui.send_pBtn.setEnabled(True)

        else: # 连接状态
            self.ui.group_ip_lineEdit.setEnabled(True)
            self.ui.local_port_lineEdit.setEnabled(True)
            self.ui.group_port_lineEdit.setEnabled(True)
            self.multicast = None
            self.ui.conn_pBtn.setText("连接")
            self.linked_state = False
            self.ui.send_pBtn.setEnabled(False)


    @catch_errors
    def initMulticast(self, *args):
        """
        初始化组播工具, 点击链接按键执行，发送按键不会新建multicast
        :return:
        """
        ## 更新发送数据配置
        self.ini_config_dict = self.configUtil.read_ini_config()
        try:
            self.group_ip = self.ui.group_ip_lineEdit.text()
            self.bind_ip = self.ini_config_dict["bind_ip"]
            ipaddress.ip_address(self.group_ip)
            self.group_port = int(self.ui.group_port_lineEdit.text())
            self.bind_port = int(self.ui.local_port_lineEdit.text())
        except ValueError as e:
            self.ui.state_textBrowser.append("Invalid socket setting")
            return False
        self.multicast = MulticastTool(self.group_ip, self.group_port, self.bind_ip,self.bind_port)
        if self.multicast is None:
            self.ui.state_textBrowser.append("Multicast initialize failed")
            return False
        self.multicast.setup_send()
        if self.multicast.running :
            pass
        else:
            self.multicast.setup_receive()
        ini_config_dict = {"ip": self.group_ip, "bind_ip": self.bind_ip,"local_port": self.bind_port, "host_port": self.group_port}
        self.configUtil.write_ini_config(ini_config_dict)
        return True

    @catch_errors
    def frame_config(self, *arg):
        """
        打开帧结构设置界面
        :param arg:
        """
        frameConfig = FrameConfigController()
        frameConfig.setWindowTitle("帧结构设置")
        result = frameConfig.exec()


    def closeEvent(self, event):
        if self.multicast is not None:
            self.multicast.stop_receiving()

    def get_byte_msg_to_send(self):
        """
        获取用于发送的字节数组
        :return:
        """
        res_data_list = self.get_data_from_widget_list()
        if len(res_data_list) == 0:
            return None
        try:
            ## 指令回报帧数据
            if self.checked_message is not None:
                if self.checked_message.report == "true" and self.checked_message.report_node is not None and self.checked_message.report_node != "":
                   param = "report" ## 带回报结构
                elif self.checked_message.report == "true" and self.checked_message.data_list[0].type == "code":
                   param = "code"  ## 开关指令
                elif self.checked_message.report == "true" and self.checked_message.data_list[0].type == "struct":
                    param = "command"  ## 组合
                elif self.checked_message.report == "true" and self.checked_message.data_list[0].type == "data":
                    param = "command" ## 书局型开关

                else:
                    param = self.checked_package.unpack
            else: ## 其他遥测数据
               param = self.checked_package.unpack
            byteArray  = data_frame_construct(res_data_list,
                                          self.ui.package_comboBox.currentText(),
                                          int(self.ui.msg_size_lineEdit.text()),
                                          self.ui.msg_id_comboBox.currentText(),
                                          self.ui.msg_id_comboBox.currentData(),
                                          self.frame_count,
                                          param)
        except Exception as e :
            self.ui.state_textBrowser.append(f"{e}")
            return None
        return byteArray


    def open_file_dialog(self) -> None:
        """
        打开选择proto文件窗口
        :return:
        """
        root_file = "D:/gc_system/services"
        if not os.path.exists(root_file):
            root_file = "../data/proto"
        # 打开文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择文件",
            root_file,  # 起始目录 (空字符串表示当前目录)
            "proto文件 (*.proto);; 所有文件 (*.*);;文本文件 (*.txt);;Python 文件 (*.py)"  # 文件类型过滤器
        )

        if file_path and file_path.endswith(".proto"):
            self.filePath = file_path
            self.ui.state_textBrowser.append("找到文件 -> " + file_path)
            self.setWindowTitle(file_path)
        elif not file_path.endswith(".proto"):
            self.ui.state_textBrowser.append("文件格式错误 -> " + file_path)
            return
        else:
            self.ui.state_textBrowser.append("文件不存在")
            return
        try:
            self.xml_parser = XMLParse(self.filePath)
            self.ui.state_textBrowser.append(f"文件解析成功")
        except Exception as e:
            self.ui.state_textBrowser.append(f"文件解析错误 -> {e}")
            return
        t = threading.Thread(target=self.__parse_xml, args=(self.__parse_callback,), kwargs={})
        t.start()

    @catch_errors
    def __parse_xml(self, callback):
        ## 解析xml文件
        self.xml_parser.parse_xml()
        callback()

    @catch_errors
    def __parse_callback(self):
        packages = self.xml_parser.get_all_package()
        if len(packages) == 0:
            return
        self.checked_package = packages[0]
        self.ui.package_comboBox.clear()
        for package in packages:
            if package.rw == "r" :
                self.ui.package_comboBox.addItem(package.id + "_" + package.note, package.id)
            elif package.rw == "w" and package.loop == "3":
                self.ui.package_comboBox.addItem(package.id + "_" + package.note, package.id)
                # for message in package.message_list:
                #     if message.report_node!= "" and len(message.report_node.data_list) > 0:
                #         self.ui.package_comboBox.addItem(package.id + "_" + package.note, package.id)
                #         break

        self.ui.package_comboBox.setCurrentIndex(0)

    def fill_package_ui(self, package_node):
        """填充package message 的下拉选项"""
        self.ui.package_comboBox.setCurrentText(package_node.id + "_" + package_node.note)
        if len(package_node.message_list) > 0:
            self.ui.msg_id_comboBox.clear()
            for message in package_node.message_list:
                if message.id == "":
                    self.ui.msg_id_comboBox.addItem(message.note, message.id)
                else:
                    self.ui.msg_id_comboBox.addItem(message.id + "_" + message.note, message.id)
        self.ui.msg_id_comboBox.setCurrentText(package_node.message_list[0].id)
        self.ui.msg_size_lineEdit.setText(package_node.message_list[0].size)
        self.create_input_widget(package_node.message_list[0])

    def create_input_widget(self, message):
        if message is None:
            return
        if message.report == "true" and message.report_node != "": ## 指令回报消息数据
            msg_data_list = message.report_node.data_list
        else: ## 遥测数据
            msg_data_list = message.data_list

        for data in msg_data_list:
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = InputWidget(item, data)  # 创建自定义的输入框组件
            widget.input_error.connect(self.error_handler)
            widget.delete_requested.connect(self.delete_item)
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
            self.itemList.append(item)


    def error_handler(self, error_msg):
        self.ui.state_textBrowser.append(error_msg)

    def get_data_from_widget_list(self):
        res_data_list = []
        for i in range(self.ui.listWidget.count()):
            item = self.ui.listWidget.item(i)
            widget = self.ui.listWidget.itemWidget(item)
            try:
                data_list = widget.get_data_value()
            except Exception as e :
                self.ui.state_textBrowser.append(f"{e}")
            for data in data_list:
                res_data_list.append(data)
                # print(data)
        return res_data_list

    def change_msg(self, current_text):
        """ message 选择框变动"""
        if current_text is None or len(current_text) == 0:
            return
        self.ui.msg_size_lineEdit.setText("0")
        self.checked_message = None
        self.ui.listWidget.clear()
        for message in self.checked_package.message_list:
            if (current_text == (message.id + "_" + message.note) ## 多message遥测
                    or current_text == message.note  ## 单message遥测
                    or current_text == (message.id + "_" + message.command +"_"+message.note)  ## report 中带有command字段
                    or(
                            len(message.data_list[0].cmd_data_list ) != 0
                            and current_text == (message.id + "_" + message.data_list[0].cmd_data_list[0].note +"_"+ message.data_list[0].cmd_data_list[0].out_data )
                    )
                    or (message.type == 'command' and current_text == ( message.data_list[0].cmd_data_list[0].note +"_"+ message.data_list[0].cmd_data_list[0].out_data))
            ):
                self.ui.msg_size_lineEdit.setText(message.size)
                self.create_input_widget(message)
                self.checked_message = message
                if message.report == "true" and message.report_node != "":
                    self.ui.msg_size_lineEdit.setText(message.report_node.size)
                break

    def change_package(self, package_id_note):
        """
        根据给定的包标识符笔记更新用户界面和内部状态。

        此函数首先检查提供的包标识符笔记是否为空。如果不为空，它将解析包标识符，
        使用XML解析器查找相应的包，并更新用户界面组合框以显示该包中的消息。

        参数:
        - package_id_note: 包含包标识符和可能的额外笔记的字符串，用下划线分隔。

        返回:
        无返回值。
        """
        # 检查输入的包标识符笔记是否为空
        if package_id_note is None or len(package_id_note) == 0:
            return

        # 分解包标识符和笔记
        pkg_id_list = package_id_note.split("_")

        # 使用XML解析器根据包标识符查找包
        self.checked_package = self.xml_parser.find_package_by_id(package_id_note)
        if self.checked_package is None:
            self.checked_package = self.xml_parser.find_package_by_id(pkg_id_list[0])

        # 清空消息标识符组合框以准备新的填充
        self.ui.msg_id_comboBox.clear()

        # 如果未找到指定的包，则清空列表小部件，重置消息大小输入，并在文本浏览器中追加信息
        if self.checked_package is None:
            self.ui.listWidget.clear()
            self.ui.msg_size_lineEdit.setText("")
            self.ui.state_textBrowser.append("Package not found")
            return

        # 遍历找到的包中的所有消息
        for msg in self.checked_package.message_list:
            # 如果消息标识符为空，则仅使用消息笔记添加到组合框
            if msg.id == "":
                if msg.type == "command": ## 开关指令
                    self.ui.msg_id_comboBox.addItem(msg.data_list[0].cmd_data_list[0].note + "_" + msg.data_list[0].cmd_data_list[0].out_data, 0)
                else:
                    self.ui.msg_id_comboBox.addItem(msg.note, 0)
                    self.ui.msg_id_comboBox.setCurrentText(self.checked_package.message_list[0].note)
            else:
                # 如果消息标识符非空，则组合消息标识符和笔记后添加到组合框
                if msg.command == "" and msg.data_list[0].type != "code":
                    self.ui.msg_id_comboBox.addItem(msg.id + "_" + msg.note, msg.id)
                elif msg.data_list[0].type == "code":
                    self.ui.msg_id_comboBox.addItem(msg.id + "_" + msg.data_list[0].cmd_data_list[0].note + "_" + msg.data_list[0].cmd_data_list[0].out_data, msg.id)
                else:
                    self.ui.msg_id_comboBox.addItem(msg.id + "_" + msg.command + "_"+ msg.note, msg.id)
                self.ui.msg_id_comboBox.setCurrentText(
                    self.checked_package.message_list[0].id + "_" + self.checked_package.message_list[0].note)
