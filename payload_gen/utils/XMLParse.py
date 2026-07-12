import xml.etree.ElementTree as ET
import chardet

from entity.NodeEntity import PackageNode, MessageNode, DataNode, SubDataNode, ReportNode


class XMLParse:
    def __init__(self, file_name):
        self.__clean_data()
        self.file_name = file_name
        self.root = None
        encoding = "utf-8"
        # 检测文件编码
        # with open(file_name, 'rb') as f:
            # result = chardet.detect(f.read())
            # encoding = result['encoding']
        print(f"File '{file_name}' code detected: {encoding}.")
        try:

            # 使用检测到的编码打开文件
            with open(file_name, 'r', encoding=encoding) as f:
                self.tree = ET.parse(f)
                self.root = self.tree.getroot()

        except FileNotFoundError:
            raise Exception(f"File '{file_name}' 123 not found.")
        except ET.ParseError as e:
            raise Exception(f"XML parsing error: {e}")
        except PermissionError:
            raise Exception(f"You don't have permission to read the file '{file_name}'.")
        except OSError:
            raise Exception(f"Failed to open or read the file '{file_name}'. Please check if it's a valid XML file.")
        except Exception as e:
            raise Exception(f"An unexpected error occurred: {e}")


        self.variable_data = []
        self.labels = []
        self.package_list = []

        self.package_dict = {}

    def parse_xml(self):
        if self.root is None:
            return
        for package in self.root.findall('package'):
            package_node = PackageNode()
            package_node.__dict__.update(package.attrib)
            # if package_node.rw != 'r':
            #     continue
            for message in package.findall('message'):
                message_node = MessageNode()
                message_node.__dict__.update(message.attrib)
                for data in message.findall('data'):
                    data_node = DataNode()
                    data_node.__dict__.update(data.attrib)
                    if data_node.type == 'enum':
                        for sub_data in data.findall('data'):
                            sub_data_node = SubDataNode()
                            sub_data_node.__dict__.update(sub_data.attrib)
                            data_node.sub_data_list.append(sub_data_node)
                    elif data_node.type == 'code':
                        for cmd_data in data.findall('data'):
                            cmd_data_node = DataNode()
                            cmd_data_node.__dict__.update(cmd_data.attrib)
                            data_node.cmd_data_list.append(cmd_data_node)
                    elif data_node.type == 'struct':
                        min_begin_byte = int(message_node.size)
                        for struct_data in data.findall('data'):
                            struct_data_node = DataNode()
                            struct_data_node.__dict__.update(struct_data.attrib)
                            if struct_data_node.begin_byte != "":
                                min_begin_byte = min(int(struct_data_node.begin_byte), min_begin_byte)
                            for sub_data in struct_data.findall('data'):
                                sub_data_node = SubDataNode()
                                sub_data_node.__dict__.update(sub_data.attrib)
                                struct_data_node.sub_data_list.append(sub_data_node)

                            data_node.struct_data_node_list.append(struct_data_node)
                        data_node.begin_byte = str(min_begin_byte)
                        data_node.begin_bit = "0"
                        data_node.unpack = package_node.unpack

                    message_node.data_list.append(data_node)
                for report in message.findall('report'):
                    reportNode = ReportNode()
                    reportNode.__dict__.update(report.attrib)
                    for data in report.findall('data'):
                        data_node = DataNode()
                        data_node.__dict__.update(data.attrib)
                        if data_node.type == 'enum':
                            for sub_data in data.findall('data'):
                                sub_data_node = SubDataNode()
                                sub_data_node.__dict__.update(sub_data.attrib)
                                data_node.sub_data_list.append(sub_data_node)
                        elif data_node.type == 'struct':
                            min_begin_byte = int(reportNode.size)
                            for struct_data in data.findall('data'):
                                struct_data_node = DataNode()
                                struct_data_node.__dict__.update(struct_data.attrib)
                                if struct_data_node.begin_byte != "":
                                    min_begin_byte = min(int(struct_data_node.begin_byte), min_begin_byte)
                                for sub_data in struct_data.findall('data'):
                                    sub_data_node = SubDataNode()
                                    sub_data_node.__dict__.update(sub_data.attrib)
                                    struct_data_node.sub_data_list.append(sub_data_node)

                                data_node.struct_data_node_list.append(struct_data_node)
                            data_node.begin_byte = str(min_begin_byte)
                            data_node.begin_bit = "0"
                            data_node.unpack = package_node.unpack
                        reportNode.data_list.append(data_node)
                    message_node.report_node = reportNode
                package_node.message_list.append(message_node)
            self.package_list.append(package_node)
            if package_node.rw != 'r':
                # 指令存储id，
                self.package_dict[package_node.id + "_" + package_node.note] = package_node
            else:
                self.package_dict[int(package_node.id, 0)] = package_node



    def find_all_variable_from_message(self):
        for package in self.package_list:
            for message in package.message_list:
                for data in message.data_list:
                    if package.id== "0x3A":
                        print("bit_val.insert_or_assign(\"" + data.name + "\", &_" + data
                            .name + ");")
                    self.variable_data.append(data)

    def get_all_package(self):
        return self.package_list

    def find_package_by_id(self, package_id):
        if package_id.find("_") != -1:
            return self.package_dict.get(package_id)
        elif type(package_id) is not int:
            try:
                package_id = int(package_id, 0)
            except ValueError as e:
                print(e)
        return self.package_dict.get(package_id)

    def get_msg_from_package(self, package_id, msg_id):
        package = self.find_package_by_id(package_id)
        for message in package.message_list:
            if message.id == msg_id or message.id == str(int(msg_id, 0)):
                return message
        return None

    def find_all_message_id_by_package_id(self, package_id):
        package = self.find_package_by_id(package_id)
        if package is None:
            return []
        message_id_list = []
        for message in package.message_list:
            if message.id == "":
                continue
            message_id_list.append(int(message.id, 0))
        return message_id_list

    def variableInfo(self):
        var_info = []
        for data in self.variable_data:
            var_info.append(data)
            for term in data.sub_data_list:
                pass

        return var_info

    def __clean_data(self):
        self.variable_data = []
        self.labels = []
        self.package_list = []
        self.package_dict = {}