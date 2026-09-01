# -*- coding: utf-8 -*-

################################################################################
## Form generated from reading UI file 'FrameConfig.ui'
##
## Created by: Qt User Interface Compiler version 6.11.2
##
## WARNING! All changes made in this file will be lost when recompiling UI file!
################################################################################

from PySide6.QtCore import (QCoreApplication, QDate, QDateTime, QLocale,
    QMetaObject, QObject, QPoint, QRect,
    QSize, QTime, QUrl, Qt)
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QCursor,
    QFont, QFontDatabase, QGradient, QIcon,
    QImage, QKeySequence, QLinearGradient, QPainter,
    QPalette, QPixmap, QRadialGradient, QTransform)
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QDialog,
    QDialogButtonBox, QFrame, QLabel, QLineEdit,
    QSizePolicy, QSpacerItem, QSplitter, QVBoxLayout,
    QWidget)

class Ui_FrameConfigWidget(object):
    def setupUi(self, FrameConfigWidget):
        if not FrameConfigWidget.objectName():
            FrameConfigWidget.setObjectName(u"FrameConfigWidget")
        FrameConfigWidget.resize(565, 272)
        self.verticalLayout = QVBoxLayout(FrameConfigWidget)
        self.verticalLayout.setObjectName(u"verticalLayout")
        self.frame = QFrame(FrameConfigWidget)
        self.frame.setObjectName(u"frame")
        self.frame.setFrameShape(QFrame.Shape.StyledPanel)
        self.frame.setFrameShadow(QFrame.Shadow.Raised)
        self.verticalLayout_2 = QVBoxLayout(self.frame)
        self.verticalLayout_2.setObjectName(u"verticalLayout_2")
        self.splitter = QSplitter(self.frame)
        self.splitter.setObjectName(u"splitter")
        self.splitter.setOrientation(Qt.Orientation.Horizontal)
        self.fh_label = QLabel(self.splitter)
        self.fh_label.setObjectName(u"fh_label")
        self.fh_label.setMinimumSize(QSize(110, 0))
        self.fh_label.setMaximumSize(QSize(110, 16777215))
        self.splitter.addWidget(self.fh_label)
        self.fh_lineEdit = QLineEdit(self.splitter)
        self.fh_lineEdit.setObjectName(u"fh_lineEdit")
        self.fh_lineEdit.setMinimumSize(QSize(120, 0))
        self.splitter.addWidget(self.fh_lineEdit)

        self.verticalLayout_2.addWidget(self.splitter)

        self.splitter_4 = QSplitter(self.frame)
        self.splitter_4.setObjectName(u"splitter_4")
        self.splitter_4.setOrientation(Qt.Orientation.Horizontal)
        self.fh_label_2 = QLabel(self.splitter_4)
        self.fh_label_2.setObjectName(u"fh_label_2")
        self.fh_label_2.setMinimumSize(QSize(110, 0))
        self.fh_label_2.setMaximumSize(QSize(110, 16777215))
        self.splitter_4.addWidget(self.fh_label_2)
        self.fh_lineEdit_2 = QLineEdit(self.splitter_4)
        self.fh_lineEdit_2.setObjectName(u"fh_lineEdit_2")
        self.fh_lineEdit_2.setMinimumSize(QSize(120, 0))
        self.splitter_4.addWidget(self.fh_lineEdit_2)

        self.verticalLayout_2.addWidget(self.splitter_4)

        self.splitter_3 = QSplitter(self.frame)
        self.splitter_3.setObjectName(u"splitter_3")
        self.splitter_3.setOrientation(Qt.Orientation.Horizontal)
        self.fh_label_3 = QLabel(self.splitter_3)
        self.fh_label_3.setObjectName(u"fh_label_3")
        self.fh_label_3.setMinimumSize(QSize(110, 0))
        self.fh_label_3.setMaximumSize(QSize(110, 16777215))
        self.splitter_3.addWidget(self.fh_label_3)
        self.fh_lineEdit_3 = QLineEdit(self.splitter_3)
        self.fh_lineEdit_3.setObjectName(u"fh_lineEdit_3")
        self.fh_lineEdit_3.setMinimumSize(QSize(120, 0))
        self.splitter_3.addWidget(self.fh_lineEdit_3)

        self.verticalLayout_2.addWidget(self.splitter_3)

        self.splitter_2 = QSplitter(self.frame)
        self.splitter_2.setObjectName(u"splitter_2")
        self.splitter_2.setOrientation(Qt.Orientation.Horizontal)
        self.fcount_label = QLabel(self.splitter_2)
        self.fcount_label.setObjectName(u"fcount_label")
        self.fcount_label.setMinimumSize(QSize(110, 0))
        self.fcount_label.setMaximumSize(QSize(110, 16777215))
        self.splitter_2.addWidget(self.fcount_label)
        self.fcount_comboBox = QComboBox(self.splitter_2)
        self.fcount_comboBox.setObjectName(u"fcount_comboBox")
        self.fcount_comboBox.setMinimumSize(QSize(100, 0))
        self.splitter_2.addWidget(self.fcount_comboBox)
        self.fcount_lineEdit = QLineEdit(self.splitter_2)
        self.fcount_lineEdit.setObjectName(u"fcount_lineEdit")
        self.fcount_lineEdit.setMinimumSize(QSize(120, 0))
        self.splitter_2.addWidget(self.fcount_lineEdit)

        self.verticalLayout_2.addWidget(self.splitter_2)

        self.splitter_5 = QSplitter(self.frame)
        self.splitter_5.setObjectName(u"splitter_5")
        self.splitter_5.setOrientation(Qt.Orientation.Horizontal)
        self.label = QLabel(self.splitter_5)
        self.label.setObjectName(u"label")
        self.label.setMinimumSize(QSize(110, 0))
        self.label.setMaximumSize(QSize(110, 16777215))
        self.splitter_5.addWidget(self.label)
        self.send_interval_lineEdit = QLineEdit(self.splitter_5)
        self.send_interval_lineEdit.setObjectName(u"send_interval_lineEdit")
        self.send_interval_lineEdit.setMinimumSize(QSize(120, 0))
        self.splitter_5.addWidget(self.send_interval_lineEdit)

        self.verticalLayout_2.addWidget(self.splitter_5)

        self.splitter_6 = QSplitter(self.frame)
        self.splitter_6.setObjectName(u"splitter_6")
        self.splitter_6.setOrientation(Qt.Orientation.Horizontal)
        self.net_label = QLabel(self.splitter_6)
        self.net_label.setObjectName(u"net_label")
        self.net_label.setMinimumSize(QSize(110, 0))
        self.net_label.setMaximumSize(QSize(110, 16777215))
        self.splitter_6.addWidget(self.net_label)
        self.net_comboBox = QComboBox(self.splitter_6)
        self.net_comboBox.setObjectName(u"net_comboBox")
        self.net_comboBox.setMinimumSize(QSize(100, 0))
        self.splitter_6.addWidget(self.net_comboBox)

        self.verticalLayout_2.addWidget(self.splitter_6)

        self.verticalSpacer = QSpacerItem(20, 514, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding)

        self.verticalLayout_2.addItem(self.verticalSpacer)


        self.verticalLayout.addWidget(self.frame)

        self.buttonBox = QDialogButtonBox(FrameConfigWidget)
        self.buttonBox.setObjectName(u"buttonBox")
        self.buttonBox.setOrientation(Qt.Orientation.Horizontal)
        self.buttonBox.setStandardButtons(QDialogButtonBox.StandardButton.Cancel|QDialogButtonBox.StandardButton.Ok)

        self.verticalLayout.addWidget(self.buttonBox)


        self.retranslateUi(FrameConfigWidget)
        self.buttonBox.accepted.connect(FrameConfigWidget.accept)
        self.buttonBox.rejected.connect(FrameConfigWidget.reject)

        QMetaObject.connectSlotsByName(FrameConfigWidget)
    # setupUi

    def retranslateUi(self, FrameConfigWidget):
        FrameConfigWidget.setWindowTitle(QCoreApplication.translate("FrameConfigWidget", u"Dialog", None))
        self.fh_label.setText(QCoreApplication.translate("FrameConfigWidget", u"\u5e27\u5934", None))
        self.fh_label_2.setText(QCoreApplication.translate("FrameConfigWidget", u"\u53d1\u9001\u7aef", None))
        self.fh_label_3.setText(QCoreApplication.translate("FrameConfigWidget", u"\u63a5\u6536\u7aef", None))
        self.fh_lineEdit_3.setText("")
        self.fcount_label.setText(QCoreApplication.translate("FrameConfigWidget", u"\u5e27\u8ba1\u6570", None))
        self.label.setText(QCoreApplication.translate("FrameConfigWidget", u"\u53d1\u9001\u95f4\u9694", None))
        self.net_label.setText(QCoreApplication.translate("FrameConfigWidget", u"\u53d1\u9001\u7f51\u7edc", None))
    # retranslateUi

