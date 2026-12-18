from utils import ConfigUtil, CRC16, getChecksum

def data_frame_construct(data_list, package_text, frame_size, msg_text, msg_id, frame_count, param=None):
    if frame_size == 0 and param != "command":
        return None
    res_data_array = bytearray(frame_size)

    package_id = package_text.split('_')[0]

    configUtil = ConfigUtil()
    frame_config_dict = configUtil.read_ini_frame_config()
    fh = int(frame_config_dict["frame_header"], 0) & 0xFFFF
    si = int(frame_config_dict["sender_info"], 0) & 0xFFFF
    ri = int(frame_config_dict["rec_info"], 0) & 0xFFFF
    count_type = int(frame_config_dict["count_type"])
    count_value = int(frame_config_dict["count_value"], 0) & 0xFFFFFFFF
    if package_id is None or package_id == '':
        res_data_array = build_no_check_frame(res_data_array, data_list)
        full_data_package = res_data_array
    elif int(package_id, 0) == int("0xC3", 0):
        # 光电帧结构
        # 获取光电数据段
        res_data_array = build_eo_frame(res_data_array, data_list)
        # 拼接光电数据段数据包ID和数据包长度
        full_data_package = bytearray(frame_size + 2)
        full_data_package[0] = 0xC3
        full_data_package[1] = frame_size
        full_data_package[2:] = res_data_array
    elif int(package_id, 0) == int("0xC6", 0):
        # 获取悬挂物描述据段
        res_data_array = build_slot_desc_frame(res_data_array, data_list)
        # 拼接光数据段数据包ID和数据包长度
        full_data_package = bytearray(frame_size + 2)
        full_data_package[0] = 0xC6
        full_data_package[1] = len(res_data_array)
        full_data_package[2:] = res_data_array
    elif int(package_id, 0) == int("0xC9", 0) :
        # 获取悬挂物反馈A据段
        res_data_array = build_slot_A_frame(res_data_array, data_list)
        # 拼接悬挂物反馈A包ID和数据包长度
        full_data_package = bytearray(frame_size + 2)
        full_data_package[0] = 0xC9
        full_data_package[1] = len(res_data_array)
        full_data_package[2:] = res_data_array
    elif int(package_id, 0) == int("0xCB", 0) and param == '../device/package_mssl_telem_cy15.dll':
        missile_data_array = build_slot_B_frame(res_data_array, data_list, msg_id)
        package_data_array = bytearray(frame_size +6)

        package_data_array[0] = 0xAA
        package_data_array[1] = 0x51
        package_data_array[2] = 0xD2
        package_data_array[3:40] = missile_data_array
        package_data_array[-2:] = CRC16(package_data_array[2:-2]).to_bytes(2, byteorder='little')

        # 拼接悬挂物反馈A包ID和数据包长度
        full_data_package = bytearray(frame_size + 2)
        full_data_package[0] = 0xCB
        full_data_package[1] = len(package_data_array)
        full_data_package[2:] = package_data_array
    elif param == '../device/package_complete_variable.dll': # 应答机器数据包
        res_data_array = build_no_check_frame(res_data_array, data_list)
        full_data_package = bytearray(frame_size + 7)
        full_data_package[0] = int(package_id, 0)
        full_data_package[1] = len(res_data_array) + 5
        full_data_package[2] = 0xEB
        full_data_package[3] = 0x90
        full_data_package[4] = 0x1D
        full_data_package[5] = int(msg_id,0)
        full_data_package[6:-1] = res_data_array
        full_data_package[-1] = getChecksum(full_data_package[5:-1])
    elif param == 'report': ## 应答包回复帧
        res_data_array = build_no_check_frame(res_data_array, data_list)
        if len(msg_text.split('_')) > 2:
            full_data_package = bytearray(frame_size + 6)
            full_data_package[0] = 0xAA
            full_data_package[1] = len(res_data_array) + 4
            full_data_package[2] = int(package_id, 0)
            full_data_package[3] = int(msg_id, 0)
            full_data_package[4] = int(msg_text.split('_')[1], 0)
            full_data_package[5] = 0x00
            full_data_package[6:] = res_data_array
        else:
            full_data_package = bytearray(frame_size + 6)
            full_data_package[0] = 0xAA
            full_data_package[1] = len(res_data_array) + 4
            full_data_package[2] = int(package_id, 0)
            full_data_package[3] = int(msg_id, 0)
            full_data_package[4] = 0x00
            full_data_package[5] = 0x00
            full_data_package[6:] = res_data_array
    elif param == 'code': ## 开关指令
        res_data_array = build_no_check_frame(res_data_array, data_list)
        full_data_package = bytearray( 6)
        full_data_package[0] = 0xAA
        full_data_package[1] = 4
        full_data_package[2] = int(package_id, 0)
        if msg_id == 0:
            full_data_package[3] = res_data_array[0]
            full_data_package[4] = 0
        else:
            full_data_package[3] = int(msg_id, 0)
            full_data_package[4] = res_data_array[0]

        full_data_package[5] = 0x00
    elif param == 'command':
        if len(msg_text.split('_')) > 2:
            ### msg_id + code id
            full_data_package = bytearray(6)
            full_data_package[0] = 0xAA
            full_data_package[1] = 4
            full_data_package[2] = int(package_id, 0)
            full_data_package[3] = int(msg_id, 0)
            full_data_package[4] = int(msg_text.split('_')[1], 0)
            full_data_package[5] = 0x00
        else:
            ### msg id + text
            full_data_package = bytearray(6)
            full_data_package[0] = 0xAA
            full_data_package[1] = 4
            full_data_package[2] = int(package_id, 0)
            if msg_id == 0:
                full_data_package[3] = 0x00
            else:
                full_data_package[3] = int(msg_id, 0)
            full_data_package[4] = 0
            full_data_package[5] = 0x00
    else:
        # 数据包不带校验
        res_data_array = build_no_check_frame(res_data_array, data_list)
        if msg_id == 0:
            full_data_package = bytearray(frame_size + 2)
            full_data_package[2:] = res_data_array
            full_data_package[1] = len(res_data_array)
        else:
            full_data_package = bytearray(frame_size + 3)
            full_data_package[2] = int(msg_id,0)
            full_data_package[3:] = res_data_array
            full_data_package[1] = len(res_data_array) + 1

        full_data_package[0] = int(package_id, 0)

    full_frame_array = bytearray(len(full_data_package) + 13)
    full_frame_array[0:2] = fh.to_bytes(2, byteorder='big')
    full_frame_array[2] = len(full_data_package) + 2 # 帧长度 = 数据区长度 + 2
    full_frame_array[3:5] = si.to_bytes(2, byteorder='big')
    if count_type == 1:
        full_frame_array[5:9] = count_value.to_bytes(4, byteorder='little')
    else:
        full_frame_array[5:9] = frame_count.to_bytes(4, byteorder='little')

    full_frame_array[9:11] = ri.to_bytes(2, byteorder='big')
    full_frame_array[11: 11 + len(full_data_package)] = full_data_package
    full_frame_array[-2:] = CRC16(full_frame_array[0:-2]).to_bytes(2,  byteorder='little')
    return full_frame_array

def str_to_fixed_length_bytes(s: str, length: int, encoding='utf-8') -> bytearray:
    encoded = s.encode(encoding)        # 编码字符串为字节
    truncated = encoded[:length]        # 截断超出部分
    padded = truncated.ljust(length, b'\x00')  # 不足部分补0
    return bytearray(padded)

def build_no_check_frame(data_array, data_list):
    shit_data = 0
    for data_config in data_list:
        byte_num = int(data_config[1])
        if int(data_config[3]) <= 8:
            bit_mode = (1 << int(data_config[3])) - 1
            if isinstance(data_config[0], str) and data_config[0].startswith("0x"):
                input_data = int(data_config[0], 0)
            else:
                input_data = data_config[0]
            if data_config[2] != "":
                shit_data = (input_data & bit_mode) << int(data_config[2])
            data_array[byte_num] |= (shit_data & 0xFF)
        elif int(data_config[3]) > 8:
            # 生成bit_len个0b1
            shift_mode = (1 << int(data_config[3])) - 1
            byte_size = int(int(data_config[3]) / 8)
            data_byte_arr = bytearray(byte_size)
            if isinstance(data_config[0], str):
                if data_config[0].startswith("0x"):
                    input_data = int(data_config[0].replace(' ', ''), 0)
                    data_byte_arr = (input_data & shift_mode).to_bytes(byte_size, byteorder='big')
                else:
                    data_byte_arr = str_to_fixed_length_bytes(data_config[0], byte_size)
            else:
                data_byte_arr = (data_config[0] & shift_mode).to_bytes(byte_size, byteorder='little')
            data_array[byte_num:byte_num + byte_size] = data_byte_arr[0:byte_size]

    return data_array
def build_slot_B_frame(data_array, data_list, msg_id):
    data_array[0] = int(msg_id, 0)

    missile_data = bytearray(36)
    missile_data = build_no_check_frame(missile_data, data_list)
    data_array[1:] = missile_data
    return data_array

def build_slot_A_frame(data_array, data_list):
    data_array = build_no_check_frame(data_array, data_list)
    data_array[0] = 0xAA
    data_array[1] = 0x51
    data_array[2] = 0xD2

    data_array[-2:] = CRC16(data_array[0:-2]).to_bytes(2, byteorder='little')
    return data_array

def build_slot_desc_frame(data_array, data_list):
    data_array = build_no_check_frame(data_array, data_list)
    data_array[0] = 0xAA
    data_array[1] = 0x51
    data_array[2] = 0xD1
    data_array[-2:] = CRC16(data_array[0:-2]).to_bytes(2, byteorder='little')
    return data_array
def build_eo_frame(data_array, data_list):

    data_array = build_no_check_frame(data_array, data_list)
    data_array[0] = 0xAA
    data_array[1] = 0x55
    data_array[-1] = getChecksum(data_array[0:-1])
    return data_array