import configparser
import json
import os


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

        if config.has_section("socket"):
            ip = config.get('socket', 'ip')
            local_port = config.getint('socket', 'local_port')
            host_port = config.getint('socket', 'host_port')

            ini_config_dict = {'ip': ip, 'local_port': local_port, 'host_port': host_port}

            return ini_config_dict
        else:
            return None

    def read_json_config(self):
        with open(self.json_config, 'r') as f:
            config = json.load(f)

        if "socket" in config:
            ip = config['socket']['ip']
            local_port = config['socket']['local_port']
            host_port = config['socket']['host_port']

            ini_json_dict = {'ip': ip, 'local_port': local_port, 'host_port': host_port}
            return ini_json_dict

        else:
            return None

    def write_ini_config(self, ini_config_dict):
        config = configparser.ConfigParser()
        config['socket'] = {
            'ip': ini_config_dict["ip"],
            'local_port': ini_config_dict["local_port"],
            'host_port': ini_config_dict["host_port"]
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


