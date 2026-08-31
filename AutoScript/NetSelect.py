import socket
import struct
import psutil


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


def send_multicast_to_all_interfaces(mcast_group, mcast_port, message):
    """遍历所有网卡发送组播"""
    interfaces = get_all_ipv4_addresses()

    if not interfaces:
        print("未找到可用的网卡！")
        return

    data = message.encode('utf-8')
    multicast_address = (mcast_group, mcast_port)

    for iface_name, ip in interfaces:
        try:
            # 为每个网卡创建一个独立的 Socket
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)

            # 1. 设置超时，防止挂起
            sock.settimeout(1.0)

            # 2. 绑定到特定网卡的 IP (确保 Source IP 正确)
            sock.bind((ip, 0))

            # 3. 设置 TTL
            ttl = struct.pack('b', 2)  # 设置为2，允许跨一层路由器
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)

            # 4. 强制指定该 Socket 的组播出口
            sock.setsockopt(socket.IPPROTO_IP,
                            socket.IP_MULTICAST_IF,
                            socket.inet_aton(ip))

            # 5. 发送
            sock.sendto(data, multicast_address)
            print(f"已通过网卡 [{iface_name}] IP: {ip} 发送数据")

            sock.close()
        except Exception as e:
            print(f"无法通过网卡 [{iface_name}] ({ip}) 发送: {e}")


# --- 配置 ---
MCAST_GRP = "239.255.43.21"
MCAST_PORT = 5007
CONTENT = "Global Multicast Message"

if __name__ == "__main__":
    send_multicast_to_all_interfaces(MCAST_GRP, MCAST_PORT, CONTENT)