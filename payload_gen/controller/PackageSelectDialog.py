from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QDialog, QWidget, QCheckBox, QLabel, QHBoxLayout, QListWidgetItem, QRadioButton

from payload_gen.entity.NodeEntity import PackageNode
from payload_gen.ui.packageSelt_ui import Ui_select_Dialog

class PackageInfoWidget(QWidget):
    def __init__(self, package_item):
        super().__init__()
        self.package = package_item
        self.chk_box = QCheckBox(self)
        self.chk_box.setMaximumWidth(50)
        self.package_label = QLabel(self)
        self.package_label.setText(package_item.note)
        self.package_rw = QLabel(self)
        self.package_rw.setText(package_item.rw)
        self.package_rw.setMaximumWidth(20)
        layout = QHBoxLayout(self)  # 水平布局
        self.chk_box.setDisabled(True)
        layout.addWidget(self.chk_box)
        layout.addWidget(self.package_label)
        layout.addWidget(self.package_rw)
        self.setLayout(layout)


class PackageSelectDialog(QDialog):
    # 定义一个信号
    packageSelected = pyqtSignal(PackageNode)
    def __init__(self, package_list):
        super().__init__()
        self.ui = Ui_select_Dialog()
        self.ui.setupUi(self)
        self.package_list = package_list
        self.ui.buttonBox.rejected.connect(self.reject)  # 点击关闭按钮时关闭对话框
        self.ui.buttonBox.accepted.connect(self.check_package_btn_click)
        self.checked_package = None

        self.__init_widget__()

    def __init_widget__(self):
        # 连接信号和槽
        self.ui.package_listWidget.itemClicked.connect(self.on_item_clicked)
        if self.package_list is None:
            return
        length = len(self.package_list)
        for i in range(length):
            package = self.package_list[i]
            item = QListWidgetItem(self.ui.package_listWidget)  # 创建列表项
            widget = PackageInfoWidget(package)  # 创建自定义的输入框组件

            item.setSizeHint(widget.sizeHint())  # 设置行高
            self.ui.package_listWidget.addItem(item)  # 添加项
            self.ui.package_listWidget.setItemWidget(item, widget)  # 设置项的自定义组件

    def check_package_btn_click(self):
        """
        对话框确认按键
        """
        if self.checked_package is None:
            return
        self.packageSelected.emit(self.checked_package)
        self.accept()  # 关闭对话框
    def on_item_clicked(self, itemCheck):
        """
        点击ListWidget的相应事件，勾选当前点击内容
        """
        for i in range(self.ui.package_listWidget.count()):
            item = self.ui.package_listWidget.item(i)
            widget = self.ui.package_listWidget.itemWidget(item)
            widget.chk_box.setChecked(False)

        widgetChk = self.ui.package_listWidget.itemWidget(itemCheck)
        if widgetChk is None:
            return
        if not widgetChk.chk_box.isChecked():
            widgetChk.chk_box.setChecked(True)
            self.checked_package = widgetChk.package
        else:
            widgetChk.chk_box.setChecked(False)



