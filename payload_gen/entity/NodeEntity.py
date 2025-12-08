from dataclasses import dataclass


class PackageNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.cycle = ""
        self.id = ""
        self.note = ""
        self.rw = ""
        self.type = ""
        self.unpack = ''
        self.loop = ""
        self.nop = ""
        self.message_list = []


class MessageNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.id = ""
        self.command = ""
        self.note = ''
        self.size = ""
        self.type = ''
        self.report = ""
        self.data_list = []
        self.report_node = ""

class ReportNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.size = ""
        self.type = ""
        self.data_list = []


class CmdDataNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.note = ''  # 变量名
        self.in_data = ''
        self.out_data = ''

class DataNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.name = ''  # 变量名
        self.note = ''  # 中文名
        self.type = ''
        self.in_type = ''
        self.out_type = ''
        self.out_data = ''
        self.size = ""
        self.len_bit = "0"
        self.begin_byte = '0'
        self.begin_bit = '0'
        self.k1 = "1"
        self.k2 = "1"
        self.size = "0"
        self.unpack = ''
        self.cmd_data_list = []
        self.struct_data_node_list = []
        self.sub_data_list = []

class SubDataNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.note = ''
        self.type = ''
        self.size = ''
        self.in_data = ''
        self.out_data = ''
        self.begin_byte = '0'
        self.begin_bit = '0'
        self.len_bit = '0'
