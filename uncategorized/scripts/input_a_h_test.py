import sys
import ast
def generate_file_list(Boxsize, Boxname):
    file_list = []
    for size, name in zip(Boxsize, Boxname):
        if "n" in name:
            # 如果是 noAGN
            if name[-1].isdigit():
                suffix = f"noAGN_v{name[-1]}"
            else:
                suffix = "noAGN"
        elif "f" in name:
            # 如果是 fiducial
            if name[-1].isdigit():
                suffix = f"fiducial_v{name[-1]}"
            else:
                suffix = "fiducial"
        else:
            suffix = "unknown"  # 未知命名规则，可用于调试

        # 添加文件路径
        data_file = f"data_{size}_020_{suffix}.h5"
        halo_file = f"halo_{size}_020_{suffix}.h5"
        file_list.append(data_file)
        file_list.append(halo_file)
    
    return file_list
def main():
    # 默认值
    default_a_ = [1]
    default_h_ = [0.6774]
    default_Boxsize = [50]
    default_Boxname = ["20_n"]

    # 检查命令行参数
    if len(sys.argv) == 1:
        a_ = default_a_
        h_ = default_h_
        Boxsize = default_Boxsize
        Boxname = default_Boxname
    elif len(sys.argv) == 5:
        try:
            a_ = ast.literal_eval(sys.argv[1])
            h_ = ast.literal_eval(sys.argv[2])
            Boxsize = ast.literal_eval(sys.argv[3])
            Boxname = ast.literal_eval(sys.argv[4])

            # 确保所有输入为列表
            if not isinstance(a_, list):
                a_ = [a_]
            if not isinstance(h_, list):
                h_ = [h_]
            if not isinstance(Boxsize, list):
                Boxsize = [Boxsize]
            if not isinstance(Boxname, list):
                Boxname = [Boxname]
        except (ValueError, SyntaxError) as e:
            print(f"Error: Unable to parse inputs. {e}")
            return
    else:
        print("Usage:")
        print("  python3 input_a_h_test.py ")
        print("  python3 input_a_h_test.py <a_> <h_> <Boxsize> <Boxname>")
        print("Example: python3 input_a_h_test.py '[1, 1]' '[0.6774, 0.6774]' '[50, 50]' '[\"20_f1\", \"20_n\"]'")
        return

    # 校验长度一致
    if len(a_) != len(h_) or len(a_) != len(Boxsize):
        print("Error: a_, h_, and Boxsize must have the same length.")
        return

    # 生成 file_list


    file_list = generate_file_list(Boxsize, Boxname)
    
    # 打印结果
    print(f"Input a_: {a_}")
    print(f"Input h_: {h_}")
    print(f"Input Boxsize: {Boxsize}")
    print(f"Input Boxname: {Boxname}")
    print("Generated file_list:")
    for file in file_list:
        print(file)

    print(f"file_list:{file_list}")



if __name__ == "__main__":
    main()
