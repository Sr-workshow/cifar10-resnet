import pickle
import matplotlib.pyplot as plt
import numpy as np
import os

# === 1. 解决中文显示问题 ===
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# === 2. 自动查找数据文件 ===
def find_batch_file():
    possible_paths = [
        'data/cifar-10-batches-py/data_batch_1',
        'cifar-10-batches-py/data_batch_1',
        'data/data_batch_1',
        'data_batch_1'
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("找不到 data_batch_1，请检查解压是否成功。")

batch_file = find_batch_file()
print(f"找到数据文件：{batch_file}")

# === 3. 读取数据 ===
with open(batch_file, 'rb') as f:
    batch = pickle.load(f, encoding='bytes')

image_data = batch[b'data'][0]  # 取第一张图
label = batch[b'labels'][0]     # 取第一个标签

# === 4. 还原图像维度 ===
image = image_data.reshape(3, 32, 32).transpose(1, 2, 0)

# === 5. 绘图并保存 ===
plt.imshow(image)
plt.title(f"标签编号: {label} (0=飞机, 1=汽车, 2=鸟)")
plt.savefig('sample_image.png')
print("🎉 图片已保存为 sample_image.png（中文标题已修复）")