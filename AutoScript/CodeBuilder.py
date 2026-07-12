
input_file = "input.txt"
def regName():
    with open(input_file, 'r', encoding="utf-8") as f:
        lines = f.readlines()
        for l in lines:
            if l == "\n":
                continue
            items = l.split(" ")
            item = items[1][1:-1]
            print(f"_vc_data.RegisterInput(\"{item}\", _{item});")


def teleName():
    with open(input_file, 'r', encoding="utf-8") as f:
        lines = f.readlines()
        for l in lines:
            if l == "\n":
                continue
            item = l[0:-1]
            # print(f"int16_t _{item} = 0;")
            # print(f"_vc_bit_data.RegisterInput(\"{item}\", _{item});")
            print(f"deli_val.insert_or_assign(\"{item}\", &_{item});")

if __name__ == "__main__":
    teleName()