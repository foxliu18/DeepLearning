from PyQt6 import uic
from PyQt6.QtWidgets import QDialog

from payload_gen.ui.FrameConfig_ui import Ui_FrameConfigWidget
from payload_gen.utils.ConfigUtil import ConfigUtil


class FrameConfigController(QDialog):
    def __init__(self):
        super().__init__()
        self.ui = Ui_FrameConfigWidget()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi('./ui/FrameConfig.ui', self)
        self.ConfigUtil = ConfigUtil()

        self.ui.fcount_comboBox.addItem("自增", 0)
        self.ui.fcount_comboBox.addItem("固定值", 1)
        frame_config_dict = self.ConfigUtil.read_ini_frame_config()
        if frame_config_dict is not None:
            if frame_config_dict["frame_header"] is not None:
                self.ui.fh_lineEdit.setText(frame_config_dict["frame_header"])
            if frame_config_dict["sender_info"] is not None:
                self.ui.fh_lineEdit_2.setText(frame_config_dict["sender_info"])
            if frame_config_dict["rec_info"] is not None:
                self.ui.fh_lineEdit_3.setText(frame_config_dict["rec_info"])
            if frame_config_dict["count_type"] is not None:
                self.ui.fcount_comboBox.setCurrentIndex(int(frame_config_dict["count_type"]))
            if frame_config_dict["count_value"] is not None:
                self.ui.fcount_lineEdit.setText(frame_config_dict["count_value"])
            if frame_config_dict["time_interval"] is not None:
                self.ui.send_interval_lineEdit.setText(frame_config_dict["time_interval"])


    def accept(self):
        """
        获取配置值，写入config.ini
        """

        frame_config_dict = {"frame_header" : self.ui.fh_lineEdit.text(),
                             "sender_info": self.ui.fh_lineEdit_2.text(),
                             "rec_info": self.ui.fh_lineEdit_3.text(),
                             "count_type": self.ui.fcount_comboBox.currentData(),
                             "count_value": self.ui.fcount_lineEdit.text(),
                             "time_interval":self.ui.send_interval_lineEdit.text()
                             }
        self.ConfigUtil.write_ini_frame_config(frame_config_dict)
        super().accept()

