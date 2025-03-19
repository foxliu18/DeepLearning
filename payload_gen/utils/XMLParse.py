import xml.etree.ElementTree as ET
from payload_gen.entity.NodeEntity import PackageNode, MessageNode, DataNode, SubDataNode

class XMLParse:
    def __init__(self, file_name):
        self.file_name = file_name
        self.tree = ET.parse(file_name)
        self.root = self.tree.getroot()
        self.tele_package = None
        self.variable_data = []
        self.labels = []
        self.package_list = []

    def parse_xml(self, note_str):
        for package in self.root.findall('package'):
            package_node = PackageNode()
            package_node.__dict__.update(package.attrib)
            for message in package.findall('message'):
                message_node = MessageNode()
                message_node.__dict__.update(message.attrib)
                for data in message.findall('data'):
                    data_node = DataNode()
                    data_node.__dict__.update(data.attrib)
                    if data_node.type == 'struct' or data_node.type == 'enum':
                        for sub_data in data.findall('data'):
                            sub_data_node = SubDataNode()
                            sub_data_node.__dict__.update(sub_data.attrib)
                            data_node.sub_data_list.append(sub_data_node)
                    message_node.data_list.append(data_node)
                package_node.message_list.append(message_node)
            self.package_list.append(package_node)

            if package.attrib['note'] == note_str:
                self.tele_package = package

    def findAllVariable(self, msg_str):
        for message in self.tele_package.findall(msg_str):
            for data in message.findall('data'):
                self.variable_data.append(data)
                # print(data.attrib)
                # print("int16_t _" + data.attrib['name'] + " = 0 ;     //" + data.attrib['note'])
                # print("_vc_bit_data.RegisterInput(\""+ data.attrib['name']+"\", _"+data.attrib['name']+");")

    def get_all_package(self):
        packages = []
        for package in self.root.findall('package'):
            packages.append(package.attrib)

        return packages

    def variableInfo(self):
        var_info = []
        for data in self.variable_data:
            var_info.append(data.attrib)
            for term in data.findall('data'):
                pass

        return var_info