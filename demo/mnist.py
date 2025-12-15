# -*- coding: utf-8 -*-
# ==============================================
# MNIST 手写数字识别 - PyTorch 实现
# 功能：使用全连接神经网络识别 0-9 的手写数字
# ==============================================

# 1. 导入必要的库
import torch  # PyTorch 核心库，用于张量操作和神经网络
from torch.utils.data import DataLoader  # 数据加载器，用于批量加载数据
from torchvision import transforms  # 图像预处理工具
from torchvision.datasets import MNIST  # MNIST 数据集（手写数字 0-9）
import matplotlib.pyplot as plt  # 绘图库，用于可视化结果


# 2. 定义神经网络模型
class Net(torch.nn.Module):
    """
    全连接神经网络（多层感知机 MLP）
    用于识别 28x28 像素的手写数字图像（0-9 共 10 个类别）
    """
    
    def __init__(self):
        """
        初始化网络结构
        定义 4 个全连接层（Linear Layer）
        """
        super().__init__()
        # 第一层：输入层（28*28=784 像素）→ 64 个神经元
        # 将 28x28 的图像展平为 784 维向量
        self.fc1 = torch.nn.Linear(28 * 28, 64)
        
        # 第二层：隐藏层 1（64 → 64 个神经元）
        self.fc2 = torch.nn.Linear(64, 64)
        
        # 第三层：隐藏层 2（64 → 64 个神经元）
        self.fc3 = torch.nn.Linear(64, 64)
        
        # 第四层：输出层（64 → 10 个神经元，对应 0-9 十个数字类别）
        self.fc4 = torch.nn.Linear(64, 10)

    def forward(self, x):
        """
        前向传播过程
        定义数据在网络中的流动路径
        
        参数:
            x: 输入张量，形状为 (batch_size, 784)
        
        返回:
            输出张量，形状为 (batch_size, 10)，每个值表示对应数字的概率（对数）
        """
        # 第一层：全连接 + ReLU 激活函数（引入非线性）
        x = torch.nn.functional.relu(self.fc1(x))
        
        # 第二层：全连接 + ReLU 激活函数
        x = torch.nn.functional.relu(self.fc2(x))
        
        # 第三层：全连接 + ReLU 激活函数
        x = torch.nn.functional.relu(self.fc3(x))
        
        # 输出层：全连接 + Log Softmax（对数 softmax，用于多分类）
        # Log Softmax 配合 NLL Loss 使用，数值更稳定
        x = torch.nn.functional.log_softmax(self.fc4(x), dim=1)
        return x


def get_data_loader(is_train):
    """
    获取数据加载器
    
    参数:
        is_train: 布尔值，True 表示获取训练集，False 表示获取测试集
    
    返回:
        DataLoader 对象，用于批量加载数据
    """
    # 定义数据预处理：将 PIL 图像转换为 PyTorch 张量
    # ToTensor() 会将图像像素值从 [0, 255] 归一化到 [0.0, 1.0]
    to_tensor = transforms.Compose([transforms.ToTensor()])
    
    # 加载 MNIST 数据集
    # 参数说明：
    #   "" - 数据保存路径（空字符串表示当前目录）
    #   is_train - 是否为训练集
    #   transform - 数据预处理函数
    #   download - 如果数据不存在，是否自动下载
    data_set = MNIST("", is_train, transform=to_tensor, download=True)
    
    # 创建数据加载器
    # 参数说明：
    #   batch_size=15 - 每批加载 15 个样本
    #   shuffle=True - 是否打乱数据顺序（训练时通常为 True）
    return DataLoader(data_set, batch_size=15, shuffle=True)


def evaluate(test_data, net):
    """
    评估模型在测试集上的准确率
    
    参数:
        test_data: 测试集数据加载器
        net: 训练好的神经网络模型
    
    返回:
        准确率（0.0 到 1.0 之间的浮点数）
    """
    n_correct = 0  # 正确预测的数量
    n_total = 0    # 总样本数量
    
    # 评估时不需要计算梯度，节省内存和计算资源
    with torch.no_grad():
        # 遍历测试集中的所有批次
        for (x, y) in test_data:
            # x: 图像数据，形状为 (batch_size, 1, 28, 28)
            # y: 真实标签，形状为 (batch_size,)，值为 0-9
            
            # 将图像展平为 (batch_size, 784) 并输入网络
            outputs = net.forward(x.view(-1, 28 * 28))
            
            # 遍历批次中的每个样本
            for i, output in enumerate(outputs):
                # output 是长度为 10 的向量，表示每个数字的概率（对数）
                # torch.argmax() 返回概率最大的索引，即预测的数字
                predicted_label = torch.argmax(output)
                
                # 如果预测正确，计数器加 1
                if predicted_label == y[i]:
                    n_correct += 1
                
                # 总样本数加 1
                n_total += 1
    
    # 返回准确率 = 正确预测数 / 总样本数
    return n_correct / n_total


def main():
    """
    主函数：完整的训练和测试流程
    """
    # 步骤 1：准备数据
    # 获取训练集数据加载器（用于训练模型）
    train_data = get_data_loader(is_train=True)
    # 获取测试集数据加载器（用于评估模型性能）
    test_data = get_data_loader(is_train=False)
    
    # 步骤 2：创建神经网络模型
    net = Net()
    
    # 步骤 3：评估初始模型性能（未训练前的随机权重）
    print("initial accuracy:", evaluate(test_data, net))
    
    # 步骤 4：设置优化器
    # Adam 优化器：自适应学习率的梯度下降算法
    # 参数说明：
    #   net.parameters() - 需要优化的模型参数
    #   lr=0.001 - 学习率（控制参数更新的步长）
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    
    # 步骤 5：训练模型
    # 训练 2 个 epoch（完整遍历训练集 2 次）
    for epoch in range(2):
        # 遍历训练集中的所有批次
        for (x, y) in train_data:
            # x: 图像数据，形状为 (batch_size, 1, 28, 28)
            # y: 真实标签，形状为 (batch_size,)
            
            # 5.1 清零梯度
            # 每次迭代前必须清零，否则梯度会累积
            net.zero_grad()
            
            # 5.2 前向传播
            # 将图像展平为 (batch_size, 784) 并输入网络
            output = net.forward(x.view(-1, 28 * 28))
            
            # 5.3 计算损失
            # NLL Loss（负对数似然损失）配合 Log Softmax 使用
            # 用于多分类问题
            loss = torch.nn.functional.nll_loss(output, y)
            
            # 5.4 反向传播
            # 计算损失对模型参数的梯度
            loss.backward()
            
            # 5.5 更新参数
            # 根据梯度使用优化器更新模型参数
            optimizer.step()
        
        # 每个 epoch 结束后，在测试集上评估模型性能
        print("epoch", epoch, "accuracy:", evaluate(test_data, net))
    
    # 步骤 6：保存训练好的模型
    # 保存模型权重（推荐方式，只保存参数，需要模型结构才能加载）
    torch.save(net.state_dict(), 'mnist_model.pth')
    print("\n模型已保存为: mnist_model.pth")
    
    # 也可以保存整个模型（包含结构和参数，可以直接加载，但文件较大）
    # torch.save(net, 'mnist_model_complete.pth')
    
    # 步骤 7：可视化预测结果
    # 显示测试集中的前 4 个样本及其预测结果
    for (n, (x, _)) in enumerate(test_data):
        # 只显示前 4 个样本
        if n > 3:
            break
        
        # 对第一个样本进行预测
        # x[0] 是第一个样本，形状为 (1, 28, 28)
        # 展平后输入网络，得到预测结果
        predict = torch.argmax(net.forward(x[0].view(-1, 28 * 28)))
        
        # 创建新的图形窗口
        plt.figure(n)
        
        # 显示图像（将张量转换为 28x28 的矩阵）
        plt.imshow(x[0].view(28, 28))
        
        # 设置标题为预测的数字
        plt.title("prediction: " + str(int(predict)))
    
    # 显示所有图形
    plt.show()


# 程序入口：当直接运行此脚本时执行
if __name__ == "__main__":
    main()
