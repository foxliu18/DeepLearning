import sys

from PyQt5 import QtWidgets
from payload_gen.controller.MainController import MainController
if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)  # 创建一个QApplication，即将开发的软件app
    mainWindow = MainController()
    mainWindow.show()
    # file_name = 'D:/work/gc_system_video/bin/payload_cy8.proto'
    # xml_parser = XMLParse(file_name)
    # xml_parser.parse_xml("任控周期自检")
    # xml_parser.findAllVariable('message')
    # xml_parser.variableInfo()

    sys.exit(app.exec_())
