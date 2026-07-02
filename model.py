import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义一个“残差块”（ResNet的基本砖块）
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        # 第一层卷积：提取特征
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)  # 归一化，让数据更稳定
        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 高速公路（跳跃连接）：如果输入的尺寸和输出不一样，就用1x1卷积调整一下
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 前向传播（流水线流程）
        out = F.relu(self.bn1(self.conv1(x)))  # 先卷积，再归一化，最后激活
        out = self.bn2(self.conv2(out))        # 第二次卷积
        out += self.shortcut(x)                # ！！！这里就是残差连接（高速路）
        out = F.relu(out)
        return out

# 定义 ResNet-18（总共18层）
class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64
        
        # 初始层：处理32x32的小图
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        # 4个阶段，每阶段包含2个残差块
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        
        # 最后的全连接层：把特征压缩成10个分数
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)  # 全局平均池化：把图片压成1x1
        out = out.view(out.size(0), -1)  # 展平
        out = self.fc(out)
        return out

# 测试一下模型能不能跑通（当你运行这个文件时，会自动测试）
if __name__ == "__main__":
    model = ResNet18()
    dummy_input = torch.randn(1, 3, 32, 32)  # 模拟1张32x32的彩色图
    output = model(dummy_input)
    print("模型搭建成功！输出形状为：", output.shape)  # 应该是 [1, 10]（1张图，10个分数）