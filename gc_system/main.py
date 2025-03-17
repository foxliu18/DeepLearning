from gc_system.utils.XMLParse import XMLParse

if __name__ == '__main__':
    file_name = 'D:/work/gc_system_video/bin/payload_cy8.proto'
    xml_parser = XMLParse(file_name)
    xml_parser.parse_xml("任控周期自检")
    xml_parser.findAllVariable('message')
    xml_parser.variableInfo()
