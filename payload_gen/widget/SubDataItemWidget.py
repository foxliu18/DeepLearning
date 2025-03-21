from PyQt5 import QtWidgets
from payload_gen.ui.SubDataItem_ui import Ui_SubDataWidget

class SubDataItemWidget(QtWidgets.QWidget):
    def __init__(self, data_node, parent=None):
        super().__init__(parent)
        self.ui = Ui_SubDataWidget()
        self.data_node = data_node
        self.ui.setupUi(self)
        self.__init_widget__()

    def __init_widget__(self):
        rect = self.ui.value_lineEdit.geometry()
        if self.data_node.type == 'enum':

            self.ui.value_lineEdit.hide()
            self.ui.value_comboBox.setGeometry(rect)
            self.ui.value_label.setText(self.data_node.note)
            for sub_data in self.data_node.sub_data_list:
                self.ui.value_comboBox.addItem(sub_data.note)

        else:
            self.ui.value_comboBox.hide()
