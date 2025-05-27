from PyQt5.QtWidgets import QListWidgetItem

from payload_gen.ui.ItemWidget_ui import Ui_Item_Form
from payload_gen.widget.SubDataItemWidget import SubDataItemWidget
from PyQt5 import QtWidgets


class InputWidget(QtWidgets.QWidget):
    def __init__(self, data_node, parent=None):
        super().__init__(parent)
        self.ui = Ui_Item_Form()
        self.ui.setupUi(self)

        self.ui.data_name_label.setText(data_node.name)
        self.ui.data_note_label.setText(data_node.note)
        self.ui.data_type_comboBox.addItems(["data", "struct", "enum"])
        self.ui.data_type_comboBox.setCurrentText(data_node.type)
        self.ui.intype_lineEdit.setText(data_node.in_type)
        self.ui.outtype_lineEdit.setText(data_node.out_type)
        self.ui.k1_lineEdit.setText(data_node.k1)
        self.ui.k2_lineEdit.setText(data_node.k2)

        self.data_node = data_node
        self.__init_list_widget()


    def __init_list_widget(self):
        if self.data_node.type == "data":
            self.init_data_view()
        elif self.data_node.type == "struct":
            self.init_struct_view()
        elif self.data_node.type == "enum":
            self.init_data_view()

        self.ui.data_type_comboBox.currentTextChanged.connect(self.data_type_change)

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
        elif  self.data_node.type == "enum":
            if data_type == "data":
                self.change_data_view()
            else:
                self.ui.data_type_comboBox.setCurrentText("enum")
                self.ui.listWidget.clear()
                self.init_data_view()

    def init_data_view(self):
        item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
        widget = SubDataItemWidget(self.data_node)  # 创建自定义的输入框组件
        item.setSizeHint(widget.sizeHint())  # 设置行高
        self.ui.listWidget.addItem(item)  # 添加项
        self.ui.listWidget.setItemWidget(item, widget)  # 设置项的自定义组件

    def init_struct_view(self):
        for struct_data_node in self.data_node.struct_data_node_list:

            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = SubDataItemWidget(struct_data_node,  "struct")  # 创建自定义的输入框组件
            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.listWidget.addItem(item)  # 添加项
            self.ui.listWidget.setItemWidget(item, widget)
        self.ui.widget.setMaximumHeight(300)
    def change_data_view(self):
        if self.data_node.type == "struct":
            self.ui.listWidget.clear()
            item = QListWidgetItem(self.ui.listWidget)  # 创建列表项
            widget = SubDataItemWidget(self.data_node)  # 创建自定义的输入框组件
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
        if self.data_node.type == "struct":
            for i in range(self.ui.listWidget.count()):
                item = self.ui.listWidget.item(i)
                widget = self.ui.listWidget.itemWidget(item)
                data_value_list.append(widget.get_data_value("data"))
        else:
            data_value_list.append(widget.get_data_value(self.ui.data_type_comboBox.currentText()))
        return data_value_list

