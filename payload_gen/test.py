from PyQt5.QtWidgets import QApplication, QWidget, QListWidget, QListWidgetItem, QVBoxLayout, QLineEdit, QPushButton, \
    QHBoxLayout


class CustomWidget(QWidget):
    """ 自定义单元格组件，每个单元格包含两个输入框 """

    def __init__(self, parent=None):
        super().__init__(parent)

        layout = QHBoxLayout(self)  # 水平布局
        self.line_edit1 = QLineEdit(self)
        self.line_edit2 = QLineEdit(self)

        layout.addWidget(self.line_edit1)
        layout.addWidget(self.line_edit2)

        self.setLayout(layout)  # 设置布局


class TableLikeUI(QWidget):
    """ 主窗口，包含一个 QListWidget 作为表格 """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("自定义表格界面")
        self.resize(400, 300)

        layout = QVBoxLayout(self)  # 主布局
        self.list_widget = QListWidget(self)  # 只包含一列的 QListWidget
        self.add_button = QPushButton("添加行", self)  # 按钮用于添加新行

        layout.addWidget(self.list_widget)
        layout.addWidget(self.add_button)

        self.add_button.clicked.connect(self.add_row)  # 连接按钮事件

        self.setLayout(layout)

    def add_row(self):
        """ 添加一行到 QListWidget """
        item = QListWidgetItem(self.list_widget)  # 创建列表项
        widget = CustomWidget()  # 创建自定义的输入框组件

        item.setSizeHint(widget.sizeHint())  # 设置行高
        self.list_widget.addItem(item)  # 添加项
        self.list_widget.setItemWidget(item, widget)  # 设置项的自定义组件


if __name__ == "__main__":
    import sys

    app = QApplication(sys.argv)
    window = TableLikeUI()
    window.show()
    sys.exit(app.exec_())
