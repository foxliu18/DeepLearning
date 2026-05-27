from PyQt5 import QtWidgets, uic
from PyQt5.QtCore import pyqtSignal

from payload_gen.ui.SubDataItem_ui import Ui_SubDataWidget


class SubDataItemWidget(QtWidgets.QWidget):
    error_signal = pyqtSignal(str)
    def __init__(self, data_node, widget_type="data", parent=None):
        super().__init__(parent)
        self.type = widget_type
        self.ui = Ui_SubDataWidget()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi('./ui/SubDataItem.ui', baseinstance=self)
        self.data_node = data_node
        self.__init_widget__()

    def __init_widget__(self):
        rect = self.ui.value_lineEdit.geometry()
        if self.data_node.type == 'enum':
            self.ui.value_lineEdit.hide()
            self.ui.value_comboBox.setGeometry(rect)
            self.ui.value_label.setText(self.data_node.note)
            for sub_data in self.data_node.sub_data_list:
                self.ui.value_comboBox.addItem(sub_data.note, userData=sub_data.in_data)
            self.ui.begin_byte_lineEdit.setText(self.data_node.sub_data_list[0].begin_byte)
            if self.data_node.sub_data_list[0].begin_bit == "":
                self.ui.begin_bit_lineEdit.setText("0")
            else:
                self.ui.begin_bit_lineEdit.setText(self.data_node.sub_data_list[0].begin_bit)
            self.ui.len_bit_lineEdit.setText(self.data_node.sub_data_list[0].len_bit)
        elif self.data_node.type == 'code':
            self.ui.value_comboBox.hide()
            self.ui.value_lineEdit.setText(self.data_node.cmd_data_list[0].out_data)
            self.ui.begin_byte_lineEdit.setText("0")
            self.ui.begin_bit_lineEdit.setText("0")
            self.ui.len_bit_lineEdit.setText("8")
        else:
            if self.type == "struct":
                self.ui.value_label.setText(self.data_node.note)
            self.ui.value_comboBox.hide()
            self.ui.begin_byte_lineEdit.setText(self.data_node.begin_byte)
            self.ui.begin_bit_lineEdit.setText(self.data_node.begin_bit)
            self.ui.len_bit_lineEdit.setText(self.data_node.len_bit)

    def change_to_data(self):
        self.ui.value_lineEdit.show()
        self.ui.value_comboBox.hide()

    def  get_data_value(self,data_type):
        """
        返回输入的值
        """
        if self.ui.value_lineEdit.text() == "":
            input_data = 0
        else:
            input_data = self.ui.value_lineEdit.text()
        isHexData = False
        res_data = 0
        if data_type == 'enum':
            res_data = int(self.ui.value_comboBox.currentData(), 0)
        elif data_type == 'string':
            res_data = self.ui.value_lineEdit.text()
        else:
            try:
                if  self.ui.value_lineEdit.text().startswith("0x"):
                    res_data = input_data
                    isHexData = True
                else:
                    res_data = float(input_data)
            except ValueError as e:
                self.error_signal.emit(f"输入错误->{e}")
                print(f"{e}")


        if self.ui.begin_bit_lineEdit.text() == "":
            begin_bit = "0"
        else:
            begin_bit = self.ui.begin_bit_lineEdit.text()
        return res_data,  self.ui.begin_byte_lineEdit.text(), begin_bit, self.ui.len_bit_lineEdit.text(), isHexData