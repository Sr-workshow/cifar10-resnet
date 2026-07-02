import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn as nn
from model import ResNet18  # 导入我们刚才写的模型

# === 1. 解决中文显示问题（复用之前的）===
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# === 2. 数据预处理（调音量：归一化到 -1 到 1 之间）===
transform = transforms.Compose([
    transforms.ToTensor(),           # 把图片变成PyTorch能读的Tensor，顺便除以255
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 把音量调到 -1 到 1 之间
])

# === 3. 加载数据（自动帮你分批、打乱）===
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=False, transform=transform)
# DataLoader 就像一个“自动取餐机”：每次给你一批（Batch）图片
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=0)

# === 4. 创建模型、损失函数和优化器 ===
device = torch.device("cpu")  # 先用CPU跑（你的环境）
model = ResNet18().to(device)

criterion = nn.CrossEntropyLoss()  # 计算“预测分数”和“正确答案”的差距（损失）
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 优化器：根据损失调整学徒的手艺

print("开始训练（共1个轮次，约5分钟）...")

# === 5. 训练循环（让学徒正式上班） ===
for epoch in range(1):  # 先只跑1轮（1个epoch），确保能跑通
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        # 从取餐机里拿到一批图片和标签
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)

        # 清零梯度（防止之前的计算影响本次）
        optimizer.zero_grad()

        # 前向传播：学徒看图片，给出10个分数
        outputs = model(inputs)
        # 计算损失：分数打得对不对
        loss = criterion(outputs, labels)
        # 反向传播：把错误信息传回去
        loss.backward()
        # 优化器更新：学徒根据错误调整自己的手艺
        optimizer.step()

        # 每100批打印一次进度
        running_loss += loss.item()
        if i % 100 == 99:
            print(f'轮次 {epoch+1}, 批次 {i+1}, 平均损失: {running_loss / 100:.3f}')
            running_loss = 0.0

print("🎉 训练完成！")
# 保存模型权重（这就是公司要的“算法工程化”产物）
torch.save(model.state_dict(), 'cifar10_model.pth')
print("💾 模型已保存为 cifar10_model.pth，下次可以直接用！")

# === 6. 测试一下模型在测试集上的表现 ===
correct = 0
total = 0
with torch.no_grad():  # 测试时不需要计算梯度（节省内存）
    for data in testloader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)  # 取分数最高的那个类别
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'🎯 测试集准确率: {100 * correct / total:.2f}%')
print('（新手第一次随机猜的准确率是10%，你现在已经比瞎猜强了！）')