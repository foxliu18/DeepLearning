from payload_gen.ui.ItemWidget_ui import Ui_Item_Form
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


