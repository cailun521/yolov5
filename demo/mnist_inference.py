# -*- coding: utf-8 -*-
# ==============================================
# MNIST 模型推理示例 - 如何使用训练好的模型
# 功能：加载已训练的模型并对新图像进行预测
# ==============================================

import torch
from torchvision import transforms
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 导入模型定义（必须与训练时相同）
# 注意：如果 mnist.py 和此文件在同一目录，可以直接导入
# 如果不在同一目录，需要添加路径或复制 Net 类定义
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from mnist import Net


def load_model(model_path='mnist_model.pth'):
    """
    加载训练好的模型
    
    参数:
        model_path: 模型文件路径
    
    返回:
        加载好的模型对象
    """
    # 创建模型实例（必须与训练时结构相同）
    model = Net()
    
    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    
    # 设置为评估模式（关闭 dropout、batch normalization 等训练时的特性）
    model.eval()
    
    print(f"模型已从 {model_path} 加载成功")
    return model


def predict_single_image(model, image_path):
    """
    对单张图像进行预测
    
    参数:
        model: 训练好的模型
        image_path: 图像文件路径（28x28 灰度图）
    
    返回:
        预测的数字（0-9）
    """
    # 图像预处理（与训练时相同）
    transform = transforms.Compose([
        transforms.Grayscale(),  # 转为灰度图
        transforms.Resize((28, 28)),  # 调整大小
        transforms.ToTensor()  # 转为张量并归一化到 [0, 1]
    ])
    
    # 加载图像
    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0)  # 添加 batch 维度
    
    # 预测（不需要计算梯度）
    with torch.no_grad():
        # 展平图像并输入模型
        output = model(image_tensor.view(-1, 28 * 28))
        # 获取预测结果（概率最大的类别）
        predicted = torch.argmax(output, dim=1).item()
        # 获取概率（转换为普通概率，不是对数）
        probabilities = torch.exp(output).squeeze().numpy()
    
    return predicted, probabilities


def predict_from_tensor(model, image_tensor):
    """
    从张量进行预测（用于 MNIST 数据集）
    
    参数:
        model: 训练好的模型
        image_tensor: 图像张量，形状为 (1, 28, 28) 或 (28, 28)
    
    返回:
        预测的数字（0-9）和概率分布
    """
    # 确保是 4 维张量 (batch, channel, height, width)
    if image_tensor.dim() == 2:
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    elif image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)
    
    # 预测
    with torch.no_grad():
        output = model(image_tensor.view(-1, 28 * 28))
        predicted = torch.argmax(output, dim=1).item()
        probabilities = torch.exp(output).squeeze().numpy()
    
    return predicted, probabilities


def demo_inference():
    """
    演示如何使用模型进行推理
    """
    print("=" * 50)
    print("MNIST 模型推理演示")
    print("=" * 50)
    
    # 1. 加载模型
    model = load_model('mnist_model.pth')
    
    # 2. 加载测试数据（用于演示）
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = MNIST("", train=False, transform=transform, download=True)
    
    # 3. 对几个测试样本进行预测
    print("\n对测试集中的样本进行预测：")
    print("-" * 50)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(10):
        # 获取一个测试样本
        image, true_label = test_dataset[i]
        
        # 进行预测
        predicted, probabilities = predict_from_tensor(model, image)
        
        # 显示结果
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f'真实: {true_label}\n预测: {predicted}\n概率: {probabilities[predicted]:.2f}')
        axes[i].axis('off')
        
        # 打印详细信息
        if i < 5:  # 只打印前5个的详细信息
            print(f"\n样本 {i+1}:")
            print(f"  真实标签: {true_label}")
            print(f"  预测标签: {predicted}")
            print(f"  预测概率: {probabilities[predicted]:.3f}")
            print(f"  是否正确: {'✓' if predicted == true_label else '✗'}")
    
    plt.tight_layout()
    plt.suptitle('MNIST 手写数字识别结果', y=1.02, fontsize=14)
    plt.show()
    
    print("\n" + "=" * 50)
    print("推理演示完成！")
    print("=" * 50)


def predict_custom_image(model_path='mnist_model.pth', image_path=None):
    """
    对自定义图像进行预测
    
    参数:
        model_path: 模型文件路径
        image_path: 要预测的图像路径（可选，如果不提供则使用测试数据）
    """
    # 加载模型
    model = load_model(model_path)
    
    if image_path:
        # 预测自定义图像
        predicted, probabilities = predict_single_image(model, image_path)
        print(f"\n预测结果: {predicted}")
        print(f"各类别概率: {probabilities}")
    else:
        # 使用测试数据演示
        demo_inference()


if __name__ == "__main__":
    # 运行推理演示
    # 注意：需要先运行 mnist.py 训练并保存模型
    try:
        demo_inference()
    except FileNotFoundError:
        print("错误：找不到模型文件 'mnist_model.pth'")
        print("请先运行 mnist.py 训练模型并保存")
    except Exception as e:
        print(f"发生错误: {e}")

