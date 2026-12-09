import shutil

total, used, free = shutil.disk_usage("D:\\")

print("Total space:", round(total / (1024**3), 2), "GB")
print("Used space:", round(used / (1024**3), 2), "GB")
print("Free space:", round(free / (1024**3), 2), "GB")