import xml.etree.ElementTree as ET

class XMLParse:
    def __init__(self, file_name):
        self.file_name = file_name
        self.tree = ET.parse(file_name)
        self.root = self.tree.getroot()
        self.tele_package = None
        self.variable_data = []
        self.labels = []

    def parse_xml(self, note_str):
        for package in self.root.findall('package'):
            if package.attrib['note'] == note_str:
                self.tele_package = package

    def findAllVariable(self, msg_str):
        for message in self.tele_package.findall(msg_str):
            for data in message.findall('data'):
                self.variable_data.append(data)
                # print(data.attrib)
                # print("int16_t _" + data.attrib['name'] + " = 0 ;     //" + data.attrib['note'])
                # print("_vc_bit_data.RegisterInput(\""+ data.attrib['name']+"\", _"+data.attrib['name']+");")


    def variableInfo(self):
        for data in self.variable_data:
            print(data.attrib['name'])
            for term in data.findall('data'):
                print(term.attrib)