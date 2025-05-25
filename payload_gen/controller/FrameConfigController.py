from PyQt5.QtWidgets import QWidget, QDialog

from payload_gen.ui.FrameConfig_ui import Ui_FrameConfigWidget


class FrameConfigController(QDialog):
    def __init__(self):
        super().__init__()
        self.ui = Ui_FrameConfigWidget()
        self.ui.setupUi(self)

