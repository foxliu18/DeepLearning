import configparser
import json
import os
from configparser import NoOptionError


class ConfigUtil:
    def __init__(self):
        self.ini_config = "./config.ini"
        self.json_config = "./config.json"
        self.yml_config = "./config.yml"
        if os.path.exists(self.ini_config):
            os.makedirs(os.path.dirname(self.ini_config), exist_ok=True)  # 确保目录存在
        if os.path.exists(self.json_config):
            os.makedirs(os.path.dirname(self.json_config), exist_ok=True)  # 确保目录存在
        if os.path.exists(self.yml_config):
            os.makedirs(os.path.dirname(self.yml_config), exist_ok=True)  # 确保目录存在

    def read_ini_config(self):
        config = configparser.ConfigParser()
        config.read(self.ini_config)
        ip = ""
        bind_ip = ""
        local_port = ""
        host_port = ""

        if config.has_section("frame"):
            try:
                bind_ip = config.get('frame', 'bind_ip')
            except  NoOptionError as e:
                print(f"读取配置缺失{e}")

        if config.has_section("socket"):
            try:
                ip = config.get('socket', 'ip')
                local_port = config.getint('socket', 'local_port')
                host_port = config.getint('socket', 'host_port')
            except  NoOptionError as e:
                print(f"读取配置缺失{e}")

            ini_config_dict = {'ip': ip, 'bind_ip': bind_ip, 'local_port': local_port, 'host_port': host_port}
            ini_config_dict = self.clean_null_dict(ini_config_dict)
            return ini_config_dict
        else:
            return None

    def read_ini_frame_config(self):
        config = configparser.ConfigParser()
        config.read(self.ini_config)
        frame_header= ""
        sender_info = ""
        rec_info = ""
        count_type = ""
        count_value = ""
        time_interval = ""
        bind_ip = ""
        if config.has_section("frame"):
            try:
                frame_header = config.get('frame', 'frame_header')
                sender_info = config.get('frame', 'sender_info')
                rec_info = config.get('frame', 'rec_info')
                count_type = config.get('frame', 'count_type')
                count_value = config.get('frame', 'count_value')
                time_interval = config.get('frame', 'time_interval')
                bind_ip = config.get('frame', 'bind_ip')
            except NoOptionError as e:
                print(f"读取配置缺失{e}")


            frame_config_dict = {'frame_header': frame_header, 'sender_info': sender_info,
                                 'rec_info': rec_info,  'count_type': count_type, 'count_value':count_value,
                                 'time_interval': time_interval, 'bind_ip': bind_ip}
            frame_config_dict = self.clean_null_dict(frame_config_dict)
            return frame_config_dict
        else:
            return None

    def read_json_config(self):
        with open(self.json_config, 'r') as f:
            config = json.load(f)

        if "socket" in config:
            ip = config['socket']['ip']
            bind_ip = config['socket']['bind_ip']
            local_port = config['socket']['local_port']
            host_port = config['socket']['host_port']

            ini_json_dict = {'ip': ip, 'bind_ip': bind_ip,'local_port': local_port, 'host_port': host_port}
            ini_json_dict = self.clean_null_dict(ini_json_dict)
            return ini_json_dict

        else:
            return None


    def clean_null_dict(self, data_dict):
        for key in data_dict:
            if data_dict[key] == "":
                data_dict[key] = "0"
        return  data_dict

    def write_ini_config(self, ini_config_dict):
        config = configparser.ConfigParser()
        # 读取已有配置（如果存在）
        if os.path.exists(self.ini_config):
            config.read(self.ini_config)
        # 添加/更新配置项
        if not config.has_section("socket"):
            config.add_section("socket")
        config['socket'] = {
            'ip': ini_config_dict["ip"],
            # 'bind_ip': ini_config_dict["bind_ip"],
            'local_port': ini_config_dict["local_port"],
            'host_port': ini_config_dict["host_port"]
        }

        with open(self.ini_config, 'w') as configfile:
            config.write(configfile)


    def write_ini_frame_config(self, frame_config_dict):
        config = configparser.ConfigParser()
        # 读取已有配置（如果存在）
        if os.path.exists(self.ini_config):
            config.read(self.ini_config)
        if not config.has_section("frame"):
            config.add_section("frame")
        config['frame'] = {
            'frame_header': frame_config_dict["frame_header"],
            'sender_info': frame_config_dict["sender_info"],
            'rec_info': frame_config_dict["rec_info"],
            'count_type': frame_config_dict["count_type"],
            'count_value': frame_config_dict["count_value"],
            'time_interval': frame_config_dict["time_interval"],
            'bind_ip': frame_config_dict["bind_ip"]
        }

        with open(self.ini_config, 'w') as configfile:
            config.write(configfile)

    def write_json_config(self, json_config_dict):
        config = {
            "socket": {
                "ip": json_config_dict["ip"],
                "local_port": json_config_dict["local_port"],
                "host_port": json_config_dict["host_port"]
            }
        }

        with open(self.json_config, 'w') as f:
            json.dump(config, f, indent=4)


