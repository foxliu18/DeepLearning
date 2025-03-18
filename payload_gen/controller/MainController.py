from PyQt5.QtWidgets import QMainWindow
from payload_gen.utils.MulticastTool import MulticastTool

from payload_gen.ui.MainWindow_ui import Ui_MainWindow
class MainController(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.multicast = None
        self.group_ip = ''
        self.group_port = 0
        self.bind_port = 0
        self.ui.group_ip_lineEdit.setText("225.0.0.22")
        self.ui.group_port_lineEdit.setText("6062")
        self.ui.local_port_lineEdit.setText("6064")

        self.ui.pushButton.clicked.connect(self.send_msg)
        self.ui.conn_pBtn.clicked.connect(self.initMulticast)

    def send_msg(self):
        if self.multicast is None:
            print("Multicast not initialized")
            return
        self.multicast.send_message("hello msg")

    def initMulticast(self):
        self.group_ip = self.ui.group_ip_lineEdit.text()
        self.group_port = int(self.ui.group_port_lineEdit.text())
        self.bind_port = int(self.ui.local_port_lineEdit.text())
        self.multicast = MulticastTool(self.group_ip, self.group_port, self.bind_port)
        self.multicast.setup_send()

    def closeEvent(self, event):
        if self.multicast is not None:
            self.multicast.stop_receiving()


