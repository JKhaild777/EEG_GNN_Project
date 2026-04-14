import os
import glob

# 1. 这里填你在 dataset.py 里写的路径
raw_data_path = r"D:\DATA\TMS-TBS-rsEEG\data"

print(f"正在检查路径: {raw_data_path}")

# 2. 检查根目录是否存在
if not os.path.exists(raw_data_path):
    print("❌ 错误：根目录不存在！请检查路径拼写。")
else:
    print("✅ 根目录存在。")

# 3. 检查 sub-*
subjects = glob.glob(os.path.join(raw_data_path, "sub-*"))
print(f"找到受试者文件夹数量: {len(subjects)}")

if len(subjects) > 0:
    print(f"第一个受试者路径: {subjects[0]}")

    # 4. 检查 ses-*
    sessions = glob.glob(os.path.join(subjects[0], "ses-*"))
    print(f"在该受试者下找到 session 数量: {len(sessions)}")

    if len(sessions) > 0:
        print(f"第一个 Session 路径: {sessions[0]}")

        # 5. 检查 .mat 文件 (这是最关键的一步)
        # 注意：这里的通配符必须和你 dataset.py 里的一模一样
        mat_files = glob.glob(os.path.join(sessions[0], "*_rest_run-*.mat"))
        print(f"在该 Session 下找到 .mat 文件数量: {len(mat_files)}")

        if len(mat_files) == 0:
            print("❌ 警告：找到了文件夹，但没找到 .mat 文件！")
            print("请检查 dataset.py 里的文件名匹配模式：*_rest_run-*.mat")
            # 打印一下该文件夹里到底有什么
            all_files = os.listdir(sessions[0])
            print(f"实际该文件夹里的文件有: {all_files[:5]}...")
    else:
        print("❌ 警告：没找到 ses-* 文件夹")
else:
    print("❌ 警告：没找到 sub-* 文件夹")