


def data_frame_construct(data_list, package_id, frame_size):
    if frame_size == 0:
        return None
    res_data_array = bytearray(frame_size)
    if int(package_id, 0) == int("0xC3", 0):
        res_data_array = build_eo_frame(res_data_array, data_list)

    return res_data_array


def build_eo_frame(data_array, data_list):
    data_array[0] = 0xAA
    data_array[1] = 0x55
    for data_config in data_list:
        byte_num = int(data_config[1])
        if int(data_config[3]) <= 8:
            if data_config[2] != "":
                shit_data = data_config[0] << int(data_config[2])
            data_array[byte_num] |= (shit_data & 0xFF)
        if int(data_config[3]) > 8:
            # 生成bit_len个0b1
            shift_mode =  (1 << int(data_config[3])) - 1
            byte_size = int(int(data_config[3]) / 8)
            data_byte_arr = (data_config[0]&shift_mode).to_bytes(byte_size, byteorder='little')
            data_array[byte_num:byte_num+byte_size] = data_byte_arr


    return data_array