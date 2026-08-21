
input_file = "input.txt"
def reg_name():
    with open(input_file, 'r', encoding="utf-8") as f:
        lines = f.readlines()
        for l in lines:
            if l == "\n":
                continue
            items = l.split(" ")
            item = items[1][1:]
            print(f"_vc_deli_data.RegisterInput(\"{item}\", _{item});")


def tele_name():
    with open(input_file, 'r', encoding="utf-8") as f:
        lines = f.readlines()
        for l in lines:
            if l == "\n":
                continue
            matx = l.split("\t")
            name = matx[0]
            item = matx[1]
            data_type = matx[2][0:-1]
            # if data_type.startswith("int"):
            #     print(f"{data_type}_t _{item} = 0; // {name}")
            # else:
            #     print(f"{data_type} _{item} = 0; // {name}")
            # print(f"_vc_deli_data.RegisterInput(\"{item}\", _{item});")
            # print(f"deli_val.insert_or_assign(\"{item}\", &_{item});")

if __name__ == "__main__":
    reg_name()