from PyQt5 import QtWidgets
from PyQt5 import uic
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QListWidgetItem

from payload_gen.ui.ItemWidget_ui import Ui_Item_Form
from payload_gen.widget.SubDataItemWidget import SubDataItemWidget


class InputWidget(QtWidgets.QWidget):
    input_error = pyqtSignal(str)
    delete_requested = pyqtSignal(QListWidgetItem)
    def __init__(self, item, data_node, parent=None):
        super().__init__(parent)
        self.ui = Ui_Item_Form()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi("./ui/ItemWidget.ui", self)
        # self.show()

        self.item = item

        self.ui.data_name_label.setText(data_node.name)
        self.ui.data_note_label.setText(data_node.note)
        self.ui.data_type_comboBox.addItems(["data", "struct", "enum", "string", "code"])
        self.ui.data_type_comboBox.setCurrentText(data_node.type)
        self.ui.intype_lineEdit.setText(data_node.in_type)
        self.ui.outtype_lineEdit.setText(data_node.out_type)
        self.ui.k1_lineEdit.setText(data_node.k1)
        self.ui.k2_lineEdit.setText(data_node.k2)

        self.ui.delete_pushButton.clicked.connect(lambda : self.delete_requested.emit(self.item))

        self.data_node = data_node
        self.__init_list_widget()


    def __init_list_widget(self):
        if (self.data_node.type == "data" or self.data_node.type == "enum" or self.data_node.type == "string"
                or self.data_node.type == "code"):
            self.init_data_view()
        elif self.data_node.type == "struct":
            self.init_struct_view()

        self.ui.data_type_comboBox.currentTextChanged.connect(self.data_type_change)

    def error_handle(self, error_msg):
        self.input_error.emit(error_msg)

    def data_type_change(self, data_type):
        if self.data_node.type == "struct":
            if data_type == "data":
                self.change_data_view()
            else:
                self.ui.data_type_comboBox.setCurrentText("struct")
                self.ui.listWidget.clear()
                self.init_struct_view()
        elif self.data_node.type == "data":
            self.ui.data_type_comboBox.setCurrentText("data")
            return
        elif self.data_node.type == "code":
            self.ui.data_type_comboBox.setCurrentText("code")
            self.init_data_view()
            return
        elif  self.data_node.type == "enum":
            if data_type == "data":
                self.change_data_view()
            else:
                self.ui.data_type_comboBox.setCurrentText("enum")
                self.ui.listWidget.clear()
                self.init_data_view()
        elif  self.data_node.type == "string":
            if data_type == "data":
                self.change_data_view()
            else:
                self.ui.data_type_comboBox.setCurrentText("string")
                self.ui.listWidget.clear()
                self.init_data_view()

    def init_data_view(self):
        item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
        widget = SubDataItemWidget(self.data_node)  # 创建自定义的输入框组件
        widget.error_signal.connect(self.error_handle)
        item.setSizeHint(widget.sizeHint())  # 设置行高
        self.ui.listWidget.addItem(item)  # 添加项
        self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件

    def init_struct_view(self):
        for struct_data_node in self.data_node.struct_data_node_list:
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = SubDataItemWidget(struct_data_node,  "struct")  # 创建自定义的输入框组件
            widget.error_signal.connect(self.error_handle)
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)
        self.ui.widget.setMaximumHeight(300)
    def change_data_view(self):
        if self.data_node.type == "struct":
            self.ui.listWidget.clear()
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = SubDataItemWidget(self.data_node)  # 创建自定义的输入框组件
            widget.error_signal.connect(self.error_handle)
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件
        else:
            item = self.ui.listWidget.item(0)
            widget = self.ui.listWidget.itemWidget(item)
            widget.change_to_data()


    def get_data_value(self):
        data_value_list = []
        item = self.ui.listWidget.item(0)
        widget = self.ui.listWidget.itemWidget(item)

        if widget is None:
            return data_value_list

        if self.data_node.type == "struct":
            for i in range(self.ui.listWidget.count()):
                item = self.ui.listWidget.item(i)
                widget = self.ui.listWidget.itemWidget(item)
                try:
                    res_data_tuple = widget.get_data_value("data")
                except ValueError as e:
                    raise
                if res_data_tuple[4]: ## 判断是否是0x开头的16进制输入, 16进制输入不参与k1 k2计算
                    ret_data_tuple = (res_data_tuple[0], res_data_tuple[1], res_data_tuple[2], res_data_tuple[3])
                else:
                    ret_data_value = res_data_tuple[0]
                    if self.ui.k1_lineEdit.text() != "" and self.ui.k2_lineEdit.text() != "":
                        try:
                            ret_data_value = int(res_data_tuple[0]
                                                * float(self.ui.k2_lineEdit.text()) / float(self.ui.k1_lineEdit.text()))
                        except ValueError as e:
                            self.input_error.emit(f"输入数据有误-> {e}")
                            ret_data_value = 0
                    ret_data_tuple = (round(ret_data_value), res_data_tuple[1], res_data_tuple[2],  res_data_tuple[3])
                data_value_list.append(ret_data_tuple)
        else:
            try:
                res_data_tuple = widget.get_data_value(self.ui.data_type_comboBox.currentText())
            except Exception as e:
                raise
            if res_data_tuple[4]:## 判断是否是0x开头的16进制输入

                    ret_data_tuple = (res_data_tuple[0], res_data_tuple[1], res_data_tuple[2], res_data_tuple[3])
            else:
                ret_data_value = res_data_tuple[0]
                if isinstance(ret_data_value, str):
                    ret_data_tuple = (ret_data_value, res_data_tuple[1], res_data_tuple[2], res_data_tuple[3])
                else:
                    if self.ui.k1_lineEdit.text() != "" and self.ui.k2_lineEdit.text() != "":
                        try:
                            ret_data_value = int(res_data_tuple[0]
                                                * float(self.ui.k2_lineEdit.text()) / float(self.ui.k1_lineEdit.text()))
                        except ValueError as e:
                            self.input_error.emit(f"输入数据有误-> {e}")
                            ret_data_value = 0
                    ret_data_tuple = (round(ret_data_value), res_data_tuple[1], res_data_tuple[2], res_data_tuple[3])
            data_value_list.append(ret_data_tuple)
        return data_value_list

