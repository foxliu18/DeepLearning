from payload_gen.ui.ItemWidget_ui import Ui_Item_Form
from PyQt5 import QtWidgets


class InputWidget(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_Item_Form()
        self.ui.setupUi(self)


