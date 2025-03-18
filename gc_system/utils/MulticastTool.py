import sys
import socket
import struct
import threading
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QTextEdit

# 组播工具类
class MulticastTool:
    def __init__(self, group_ip, group_port, bind_port):
        self.group_ip = group_ip
        self.bind_port = bind_port
        self.group_port = group_port
        self.receive_socket = None
        self.send_socket = None
        self.running = False

    # 设置组播接收
    def setup_receive(self):
        self.receive_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.receive_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.receive_socket.bind(("", self.bind_port))

        group = socket.inet_aton(self.group_ip)
        mreq = struct.pack("4s4s", group, socket.inet_aton("0.0.0.0"))
        self.receive_socket.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

    # 设置组播发送
    def setup_send(self):
        self.send_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)

    # 发送组播消息
    def send_message(self, message):
        self.send_socket.sendto(message.encode('utf-8'), (self.group_ip, self.group_port))

    # 接收组播消息
    def receive_message(self):
        while self.running:
            try:
                message, _ = self.receive_socket.recvfrom(1024)
                message = message.decode('utf-8')
                print(f"Received: {message}")
            except Exception as e:
                print(f"Error receiving message: {e}")

    # 启动接收线程
    def start_receiving(self):
        self.running = True
        self.receive_thread = threading.Thread(target=self.receive_message)
        self.receive_thread.start()

    # 停止接收线程
    def stop_receiving(self):
        self.running = False
        self.receive_thread.join()

# Qt 线程类，用于异步执行接收操作
class ReceiverThread(QThread):
    message_received = pyqtSignal(str)

    def __init__(self, multicast_tool):
        super().__init__()
        self.multicast_tool = multicast_tool

    def run(self):
        self.multicast_tool.start_receiving()
        while self.multicast_tool.running:
            message, _ = self.multicast_tool.receive_socket.recvfrom(1024)
            self.message_received.emit(message.decode('utf-8'))

# 主窗口
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Multicast Tool")
        self.setGeometry(100, 100, 600, 400)

        self.layout = QVBoxLayout()

        self.text_edit = QTextEdit(self)
        self.text_edit.setReadOnly(True)
        self.layout.addWidget(self.text_edit)

        self.send_button = QPushButton("Send Message", self)
        self.send_button.clicked.connect(self.on_send_message)
        self.layout.addWidget(self.send_button)

        self.stop_button = QPushButton("Stop Receiving", self)
        self.stop_button.clicked.connect(self.on_stop_receiving)
        self.layout.addWidget(self.stop_button)

        self.setLayout(self.layout)

        self.group_ip = '224.0.0.1'
        self.dest_port = 12345
        self.multicast_tool = MulticastTool(self.group_ip,  self.dest_port, self.dest_port)

        # 设置发送和接收
        self.multicast_tool.setup_receive()
        self.multicast_tool.setup_send()

        # 设置接收线程
        self.receiver_thread = ReceiverThread(self.multicast_tool)
        self.receiver_thread.message_received.connect(self.display_received_message)

    # 发送消息
    def on_send_message(self):
        message = "Hello Multicast!"
        self.multicast_tool.send_message(message)
        self.text_edit.append(f"Sent: {message}")

    # 停止接收
    def on_stop_receiving(self):
        self.multicast_tool.stop_receiving()

    # 显示接收到的消息
    def display_received_message(self, message):
        self.text_edit.append(f"Received: {message}")

    def closeEvent(self, event):
        self.multicast_tool.stop_receiving()
        event.accept()

