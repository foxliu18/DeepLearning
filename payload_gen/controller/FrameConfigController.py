
from PySide6.QtWidgets import QDialog

from ui.FrameConfig_ui import Ui_FrameConfigWidget
from utils import ConfigUtil

import psutil
import socket


class FrameConfigController(QDialog):
    def __init__(self):
        super().__init__()
        self.ui = Ui_FrameConfigWidget()
        self.ui.setupUi(self)
        # self.ui = uic.loadUi('./ui/FrameConfig.ui', self)
        self.ConfigUtil = ConfigUtil()

        self.ui.fcount_comboBox.addItem("自增", 0)
        self.ui.fcount_comboBox.addItem("固定值", 1)

        ip_list = self.get_all_ipv4_addresses()
        for interface, address in ip_list:
            self.ui.net_comboBox.addItem(interface + str(address), address)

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
            if frame_config_dict["bind_ip"] is not None:
                for interface, address in ip_list:
                    if str(address) == frame_config_dict["bind_ip"]:
                        self.ui.net_comboBox.setCurrentText(interface + str(address))


    def accept(self):
        """
        获取配置值，写入config.ini
        """

        frame_config_dict = {"frame_header" : self.ui.fh_lineEdit.text(),
                             "sender_info": self.ui.fh_lineEdit_2.text(),
                             "rec_info": self.ui.fh_lineEdit_3.text(),
                             "count_type": self.ui.fcount_comboBox.currentData(),
                             "count_value": self.ui.fcount_lineEdit.text(),
                             "time_interval":self.ui.send_interval_lineEdit.text(),
                             "bind_ip": self.ui.net_comboBox.currentData()
                             }
        self.ConfigUtil.write_ini_frame_config(frame_config_dict)
        super().accept()

    @staticmethod
    def get_all_ipv4_addresses():
        """获取系统中所有活跃网卡的 IPv4 地址"""
        ip_list = []
        for interface, snics in psutil.net_if_addrs().items():
            for snic in snics:
                # 只选 IPv4 且排除环回地址 (127.0.0.1)
                if snic.family == socket.AF_INET and not snic.address.startswith("127."):
                    # 检查网卡是否正在运行 (排除禁用的网卡)
                    stats = psutil.net_if_stats().get(interface)
                    if stats and stats.isup:
                        ip_list.append((interface, snic.address))
        return ip_list

