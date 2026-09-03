# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'MainWindow.ui'
##
## Created by: Qt User Interface Compiler version 6.11.2
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QAction, QBrush, QColor, QConicalGradient,
    QCursor, QFont, QFontDatabase, QGradient,
    QIcon, QImage, QKeySequence, QLinearGradient,
    QPainter, QPalette, QPixmap, QRadialGradient,
    QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenu, QMenuBar,
    QPushButton, QSizePolicy, QSpacerItem, QStackedWidget,
    QTextBrowser, QVBoxLayout, QWidget)

class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        if not MainWindow.objectName():
            MainWindow.setObjectName(u"MainWindow")
        MainWindow.resize(868, 774)
        self.action_add_file = QAction(MainWindow)
        self.action_add_file.setObjectName(u"action_add_file")
        font = QFont()
        font.setFamilies([u"\u5fae\u8f6f\u96c5\u9ed1"])
        font.setPointSize(11)
        self.action_add_file.setFont(font)
        self.actionzu = QAction(MainWindow)
        self.actionzu.setObjectName(u"actionzu")
        self.f_action = QAction(MainWindow)
        self.f_action.setObjectName(u"f_action")
        self.action_name_out = QAction(MainWindow)
        self.action_name_out.setObjectName(u"action_name_out")
        self.action_cmd_out = QAction(MainWindow)
        self.action_cmd_out.setObjectName(u"action_cmd_out")
        self.recev_action = QAction(MainWindow)
        self.recev_action.setObjectName(u"recev_action")
        self.rece_action = QAction(MainWindow)
        self.rece_action.setObjectName(u"rece_action")
        self.centralwidget = QWidget(MainWindow)
        self.centralwidget.setObjectName(u"centralwidget")
        self.gridLayout = QGridLayout(self.centralwidget)
        self.gridLayout.setObjectName(u"gridLayout")
        self.stackedWidget = QStackedWidget(self.centralwidget)
        self.stackedWidget.setObjectName(u"stackedWidget")
        font1 = QFont()
        font1.setFamilies([u"Source Code Pro"])
        font1.setPointSize(11)
        self.stackedWidget.setFont(font1)
        self.page = QWidget()
        self.page.setObjectName(u"page")
        self.verticalLayout = QVBoxLayout(self.page)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.horizontalLayout = QHBoxLayout()
        self.horizontalLayout.setObjectName(u"horizontalLayout")
        self.group_ip_label = QLabel(self.page)
        self.group_ip_label.setObjectName(u"group_ip_label")
        self.group_ip_label.setMinimumSize(QSize(70, 0))
        self.group_ip_label.setMaximumSize(QSize(70, 16777215))
        font2 = QFont()
        font2.setFamilies([u"\u5fae\u8f6f\u96c5\u9ed1"])
        font2.setPointSize(12)
        font2.setItalic(False)
        self.group_ip_label.setFont(font2)
        self.group_ip_label.setAlignment(Qt.AlignmentFlag.AlignLeading|Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter)

        self.horizontalLayout.addWidget(self.group_ip_label)

        self.group_ip_lineEdit = QLineEdit(self.page)
        self.group_ip_lineEdit.setObjectName(u"group_ip_lineEdit")
        self.group_ip_lineEdit.setMinimumSize(QSize(192, 31))
        self.group_ip_lineEdit.setMaximumSize(QSize(200, 16777215))
        font3 = QFont()
        font3.setFamilies([u"Source Code Pro"])
        font3.setPointSize(12)
        self.group_ip_lineEdit.setFont(font3)

        self.horizontalLayout.addWidget(self.group_ip_lineEdit)

        self.group_port_label = QLabel(self.page)
        self.group_port_label.setObjectName(u"group_port_label")
        self.group_port_label.setMinimumSize(QSize(70, 31))
        self.group_port_label.setMaximumSize(QSize(70, 31))
        self.group_port_label.setFont(font2)
        self.group_port_label.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.horizontalLayout.addWidget(self.group_port_label)

        self.group_port_lineEdit = QLineEdit(self.page)
        self.group_port_lineEdit.setObjectName(u"group_port_lineEdit")
        self.group_port_lineEdit.setMinimumSize(QSize(71, 31))
        self.group_port_lineEdit.setMaximumSize(QSize(71, 31))
        self.group_port_lineEdit.setFont(font3)

        self.horizontalLayout.addWidget(self.group_port_lineEdit)

        self.local_port_label = QLabel(self.page)
        self.local_port_label.setObjectName(u"local_port_label")
        self.local_port_label.setMinimumSize(QSize(7, 31))
        self.local_port_label.setMaximumSize(QSize(70, 31))
        self.local_port_label.setFont(font2)
        self.local_port_label.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.horizontalLayout.addWidget(self.local_port_label)

        self.local_port_lineEdit = QLineEdit(self.page)
        self.local_port_lineEdit.setObjectName(u"local_port_lineEdit")
        self.local_port_lineEdit.setMinimumSize(QSize(71, 31))
        self.local_port_lineEdit.setMaximumSize(QSize(71, 31))
        self.local_port_lineEdit.setFont(font3)

        self.horizontalLayout.addWidget(self.local_port_lineEdit)

        self.horizontalSpacer = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout.addItem(self.horizontalSpacer)

        self.add_pushButton = QPushButton(self.page)
        self.add_pushButton.setObjectName(u"add_pushButton")
        self.add_pushButton.setMinimumSize(QSize(31, 31))
        self.add_pushButton.setMaximumSize(QSize(32, 32))

        self.horizontalLayout.addWidget(self.add_pushButton)

        self.minu_pushButton = QPushButton(self.page)
        self.minu_pushButton.setObjectName(u"minu_pushButton")
        self.minu_pushButton.setMinimumSize(QSize(32, 32))
        self.minu_pushButton.setMaximumSize(QSize(32, 32))

        self.horizontalLayout.addWidget(self.minu_pushButton)

        self.conn_pBtn = QPushButton(self.page)
        self.conn_pBtn.setObjectName(u"conn_pBtn")
        self.conn_pBtn.setMinimumSize(QSize(100, 31))
        self.conn_pBtn.setMaximumSize(QSize(100, 31))
        font4 = QFont()
        font4.setFamilies([u"\u5fae\u8f6f\u96c5\u9ed1"])
        font4.setPointSize(12)
        self.conn_pBtn.setFont(font4)

        self.horizontalLayout.addWidget(self.conn_pBtn)


        self.verticalLayout.addLayout(self.horizontalLayout)

        self.horizontalLayout_2 = QHBoxLayout()
        self.horizontalLayout_2.setObjectName(u"horizontalLayout_2")
        self.label_3 = QLabel(self.page)
        self.label_3.setObjectName(u"label_3")
        self.label_3.setMinimumSize(QSize(0, 31))
        self.label_3.setMaximumSize(QSize(110, 16777215))

        self.horizontalLayout_2.addWidget(self.label_3)

        self.package_comboBox = QComboBox(self.page)
        self.package_comboBox.setObjectName(u"package_comboBox")
        sizePolicy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        sizePolicy.setHorizontalStretch(0)
        sizePolicy.setVerticalStretch(0)
        sizePolicy.setHeightForWidth(self.package_comboBox.sizePolicy().hasHeightForWidth())
        self.package_comboBox.setSizePolicy(sizePolicy)
        self.package_comboBox.setMinimumSize(QSize(200, 0))
        self.package_comboBox.setMaximumSize(QSize(500, 16777215))

        self.horizontalLayout_2.addWidget(self.package_comboBox)

        self.label_5 = QLabel(self.page)
        self.label_5.setObjectName(u"label_5")
        self.label_5.setMinimumSize(QSize(0, 31))
        self.label_5.setMaximumSize(QSize(80, 16777215))

        self.horizontalLayout_2.addWidget(self.label_5)

        self.msg_id_comboBox = QComboBox(self.page)
        self.msg_id_comboBox.setObjectName(u"msg_id_comboBox")
        sizePolicy.setHeightForWidth(self.msg_id_comboBox.sizePolicy().hasHeightForWidth())
        self.msg_id_comboBox.setSizePolicy(sizePolicy)
        self.msg_id_comboBox.setMinimumSize(QSize(200, 0))
        self.msg_id_comboBox.setMaximumSize(QSize(500, 16777215))

        self.horizontalLayout_2.addWidget(self.msg_id_comboBox)

        self.label_6 = QLabel(self.page)
        self.label_6.setObjectName(u"label_6")
        self.label_6.setMinimumSize(QSize(80, 31))
        self.label_6.setMaximumSize(QSize(80, 16777215))
        self.label_6.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignTrailing|Qt.AlignmentFlag.AlignVCenter)

        self.horizontalLayout_2.addWidget(self.label_6)

        self.msg_size_lineEdit = QLineEdit(self.page)
        self.msg_size_lineEdit.setObjectName(u"msg_size_lineEdit")
        self.msg_size_lineEdit.setMinimumSize(QSize(50, 31))
        self.msg_size_lineEdit.setMaximumSize(QSize(50, 16777215))

        self.horizontalLayout_2.addWidget(self.msg_size_lineEdit)

        self.horizontalSpacer_2 = QSpacerItem(40, 20, QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

        self.horizontalLayout_2.addItem(self.horizontalSpacer_2)

        self.auto_send_checkBox = QCheckBox(self.page)
        self.auto_send_checkBox.setObjectName(u"auto_send_checkBox")

        self.horizontalLayout_2.addWidget(self.auto_send_checkBox)

        self.send_pBtn = QPushButton(self.page)
        self.send_pBtn.setObjectName(u"send_pBtn")
        self.send_pBtn.setMinimumSize(QSize(100, 31))
        self.send_pBtn.setMaximumSize(QSize(100, 31))
        self.send_pBtn.setFont(font4)

        self.horizontalLayout_2.addWidget(self.send_pBtn)


        self.verticalLayout.addLayout(self.horizontalLayout_2)

        self.listWidget = QListWidget(self.page)
        self.listWidget.setObjectName(u"listWidget")

        self.verticalLayout.addWidget(self.listWidget)

        self.state_textBrowser = QTextBrowser(self.page)
        self.state_textBrowser.setObjectName(u"state_textBrowser")
        self.state_textBrowser.setMinimumSize(QSize(0, 50))
        self.state_textBrowser.setMaximumSize(QSize(16777215, 100))
        font5 = QFont()
        font5.setFamilies([u"Source Code Pro"])
        font5.setPointSize(10)
        self.state_textBrowser.setFont(font5)

        self.verticalLayout.addWidget(self.state_textBrowser)

        self.stackedWidget.addWidget(self.page)
        self.page_2 = QWidget()
        self.page_2.setObjectName(u"page_2")
        self.label_2 = QLabel(self.page_2)
        self.label_2.setObjectName(u"label_2")
        self.label_2.setGeometry(QRect(60, 40, 58, 16))
        self.stackedWidget.addWidget(self.page_2)
        self.page_3 = QWidget()
        self.page_3.setObjectName(u"page_3")
        self.label = QLabel(self.page_3)
        self.label.setObjectName(u"label")
        self.label.setGeometry(QRect(70, 20, 58, 16))
        self.stackedWidget.addWidget(self.page_3)

        self.gridLayout.addWidget(self.stackedWidget, 0, 0, 1, 1)

        MainWindow.setCentralWidget(self.centralwidget)
        self.menuBar = QMenuBar(MainWindow)
        self.menuBar.setObjectName(u"menuBar")
        self.menuBar.setGeometry(QRect(0, 0, 868, 33))
        font6 = QFont()
        font6.setPointSize(11)
        self.menuBar.setFont(font6)
        self.file_menu = QMenu(self.menuBar)
        self.file_menu.setObjectName(u"file_menu")
        self.file_menu.setFont(font6)
        self.setting_menu = QMenu(self.menuBar)
        self.setting_menu.setObjectName(u"setting_menu")
        self.setting_menu.setFont(font)
        self.menu123 = QMenu(self.menuBar)
        self.menu123.setObjectName(u"menu123")
        MainWindow.setMenuBar(self.menuBar)

        self.menuBar.addAction(self.file_menu.menuAction())
        self.menuBar.addAction(self.setting_menu.menuAction())
        self.menuBar.addAction(self.menu123.menuAction())
        self.file_menu.addAction(self.action_add_file)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.action_name_out)
        self.file_menu.addAction(self.action_cmd_out)
        self.setting_menu.addAction(self.actionzu)
        self.setting_menu.addAction(self.f_action)
        self.menu123.addAction(self.rece_action)

        self.retranslateUi(MainWindow)

        self.stackedWidget.setCurrentIndex(0)


        QMetaObject.connectSlotsByName(MainWindow)
    # setupUi

    def retranslateUi(self, MainWindow):
        MainWindow.setWindowTitle(QCoreApplication.translate("MainWindow", u"MainWindow", None))
        self.action_add_file.setText(QCoreApplication.translate("MainWindow", u"\u6dfb\u52a0\u6587\u4ef6", None))
        self.actionzu.setText(QCoreApplication.translate("MainWindow", u"\u5e27\u5206\u89e3", None))
        self.f_action.setText(QCoreApplication.translate("MainWindow", u"\u5e27\u8bbe\u7f6e", None))
        self.action_name_out.setText(QCoreApplication.translate("MainWindow", u"\u53d8\u91cf\u540d\u5bfc\u51fa", None))
        self.action_cmd_out.setText(QCoreApplication.translate("MainWindow", u"\u6307\u4ee4\u540d\u5bfc\u51fa", None))
        self.recev_action.setText(QCoreApplication.translate("MainWindow", u"\u63a5\u6536\u6570\u636e", None))
        self.rece_action.setText(QCoreApplication.translate("MainWindow", u"\u63a5\u6536\u6570\u636e", None))
        self.group_ip_label.setText(QCoreApplication.translate("MainWindow", u"\u7ec4\u64ad\u5730\u5740", None))
        self.group_ip_lineEdit.setText("")
        self.group_port_label.setText(QCoreApplication.translate("MainWindow", u"\u7ec4\u64ad\u7aef\u53e3", None))
        self.local_port_label.setText(QCoreApplication.translate("MainWindow", u"\u672c\u5730\u7aef\u53e3", None))
        self.add_pushButton.setText(QCoreApplication.translate("MainWindow", u"+", None))
        self.minu_pushButton.setText(QCoreApplication.translate("MainWindow", u"-", None))
        self.conn_pBtn.setText(QCoreApplication.translate("MainWindow", u"\u8fde\u63a5", None))
        self.label_3.setText(QCoreApplication.translate("MainWindow", u"Package", None))
        self.label_5.setText(QCoreApplication.translate("MainWindow", u"MSG", None))
        self.label_6.setText(QCoreApplication.translate("MainWindow", u"msg size", None))
        self.msg_size_lineEdit.setText("")
        self.auto_send_checkBox.setText(QCoreApplication.translate("MainWindow", u"\u8fde\u7eed", None))
        self.send_pBtn.setText(QCoreApplication.translate("MainWindow", u"\u53d1\u9001", None))
        self.label_2.setText(QCoreApplication.translate("MainWindow", u"TextLabel", None))
        self.label.setText(QCoreApplication.translate("MainWindow", u"TextLabel", None))
        self.file_menu.setTitle(QCoreApplication.translate("MainWindow", u"\u6587\u4ef6", None))
        self.setting_menu.setTitle(QCoreApplication.translate("MainWindow", u"\u8bbe\u7f6e", None))
        self.menu123.setTitle(QCoreApplication.translate("MainWindow", u"\u63a5\u6536\u8bbe\u7f6e", None))
    # retranslateUi

