import socket
import struct
import threading

from PySide6.QtCore import QThread, Signal


# 组播工具类
class MulticastTool:
    def __init__(self, group_ip, group_port, bind_ip, bind_port):
        self.receive_thread = None
        self.group_ip = group_ip
        self.bind_port = bind_port
        self.bind_ip = bind_ip
        self.group_port = group_port
        self.receive_socket = None
        self.send_socket = None
        self.running = False
        self.setup_send()

    # 设置组播接收
    def setup_receive(self):
        self.receive_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        # 2. 设置 TTL (Time To Live)
        # 1 表示只在当前局域网传输，如果需要跨路由，可以调大这个值
        # ttl = struct.pack('b', 1)
        # self.receive_socket.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
        # self.receive_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        # try:
            # self.receive_socket.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(self.bind_ip))
        # except OSError as e:
        #     print(f"指定 IP 出错: {e}")
        #     return

        #

        # group = socket.inet_aton(self.group_ip)
        # mreq = struct.pack("4s4s", group, socket.inet_aton(self.bind_ip))
        # self.receive_socket.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)

    # 设置组播发送
    def setup_send(self):
        self.send_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.send_socket.bind((self.bind_ip, self.bind_port))

    # 发送组播消息
    def send_message(self, message):
        # 提取地址元组为局部变量，避免重复构造
        address = (self.group_ip, self.group_port)

        # 判断消息长度是否合理（示例限制为64KB）
        if isinstance(message, (str, bytearray)) and len(message) > 65507:
            raise ValueError("Message length exceeds UDP packet size limit (65507 bytes)")

        try:
            if isinstance(message, bytearray):
                self.send_socket.sendto(message, address)
            else:
                self.send_socket.sendto(message.encode('utf-8'), address)
        except UnicodeEncodeError as e:
            raise ValueError(f"Failed to encode message: {e}")
        except Exception as e:
            # 可选：记录日志或进行错误处理
            raise RuntimeError(f"Failed to send message: {e}")

    # 接收组播消息
    def receive_message(self):
        while self.running:
            try:
                message, _ = self.receive_socket.recvfrom(1024)
                if isinstance(message, bytes):
                    out_str = ' '.join(format(byte, '02x') for byte in message).upper()
                    print(out_str)
                    continue
                else:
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
        if self.receive_thread is None:
            return
        self.running = False
        self.receive_thread.join()
        self.receive_socket.close()
        self.running = False
        self.receive_thread.join()
        self.send_socket.close()

    def stop_sending(self):
        if self.send_socket:
            self.send_socket.close()

# Qt 线程类，用于异步执行接收操作
class ReceiverThread(QThread):
    message_received = Signal(str)

    def __init__(self, multicast_tool):
        super().__init__()
        self.multicast_tool = multicast_tool

    def run(self):
        self.multicast_tool.start_receiving()
        while self.multicast_tool.running:
            message, _ = self.multicast_tool.receive_socket.recvfrom(1024)
            self.message_received.emit(message.decode('utf-8'))


