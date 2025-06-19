import os
import sys

from PyQt5.QtGui import QFontDatabase

os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
from PyQt5 import QtWidgets
from payload_gen.controller.MainController import MainController
if __name__ == '__main__':
    import os

    font_path = os.path.join(os.path.dirname(__file__), "./res/fonts/SourceCodePro-Regular.ttf")
    font_id = QFontDatabase.addApplicationFont(font_path)

    app = QtWidgets.QApplication(sys.argv)  # 创建一个QApplication，即将开发的软件app
    mainWindow = MainController()
    mainWindow.show()

    sys.exit(app.exec_())
