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
        self.message_list = []

class MessageNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.id = None
        self.note = ''
        self.size = 0
        self.type = ''
        self.report = False
        self.data_list = []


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
        self.size = 0
        self.len_bit = 0
        self.sub_data_list = []

class SubDataNode:
    def __init__(self, **kwargs):
        super().__init__()
        self.__dict__.update(kwargs)
        self.note = ''
        self.type = ''
        self.size = 0
        self.in_data = ''
        self.out_data = ''
        self.begin_byte = ''
        self.begin_bit = ''
        self.len_bit = 0
