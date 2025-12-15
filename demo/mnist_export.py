# -*- coding: utf-8 -*-
# ==============================================
# MNIST 模型格式转换示例
# 功能：将训练好的 PyTorch 模型转换为其他格式
# ==============================================

import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from mnist import Net

def export_to_onnx(model_path='mnist_model.pth', output_path='mnist_model.onnx'):
    """
    将模型导出为 ONNX 格式（跨平台推理）
    
    参数:
        model_path: PyTorch 模型文件路径
        output_path: 输出的 ONNX 文件路径
    
    需要安装: pip install onnx onnxruntime
    """
    try:
        import onnx
        
        # 加载模型
        model = Net()
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        
        # 创建示例输入（batch_size=1, 784 维）
        dummy_input = torch.randn(1, 784)
        
        # 导出为 ONNX
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            opset_version=11
        )
        
        print(f"✓ 模型已导出为 ONNX 格式: {output_path}")
        print("  可以使用 ONNX Runtime 进行推理")
        
    except ImportError:
        print("✗ 需要安装 onnx: pip install onnx")
    except Exception as e:
        print(f"✗ ONNX 导出失败: {e}")


def export_to_torchscript(model_path='mnist_model.pth', output_path='mnist_model.pt'):
    """
    将模型导出为 TorchScript 格式（PyTorch 生产部署）
    
    参数:
        model_path: PyTorch 模型文件路径
        output_path: 输出的 TorchScript 文件路径
    """
    try:
        # 加载模型
        model = Net()
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()
        
        # 创建示例输入
        dummy_input = torch.randn(1, 784)
        
        # 导出为 TorchScript（跟踪模式）
        traced_model = torch.jit.trace(model, dummy_input)
        traced_model.save(output_path)
        
        print(f"✓ 模型已导出为 TorchScript 格式: {output_path}")
        print("  可以不依赖 Python 环境进行推理")
        
    except Exception as e:
        print(f"✗ TorchScript 导出失败: {e}")


def export_to_tensorflow(model_path='mnist_model.pth', output_dir='mnist_tf_model'):
    """
    将模型导出为 TensorFlow 格式
    
    参数:
        model_path: PyTorch 模型文件路径
        output_dir: 输出的 TensorFlow 模型目录
    
    需要安装: pip install tensorflow onnx-tf
    注意：PyTorch 到 TensorFlow 需要先转换为 ONNX，再转换为 TensorFlow
    """
    try:
        import onnx
        from onnx_tf.backend import prepare
        
        # 先导出为 ONNX
        onnx_path = 'mnist_model_temp.onnx'
        export_to_onnx(model_path, onnx_path)
        
        # 加载 ONNX 模型
        onnx_model = onnx.load(onnx_path)
        
        # 转换为 TensorFlow
        tf_rep = prepare(onnx_model)
        tf_rep.export_graph(output_dir)
        
        print(f"✓ 模型已导出为 TensorFlow 格式: {output_dir}")
        print("  可以使用 TensorFlow 进行推理")
        
        # 清理临时文件
        if os.path.exists(onnx_path):
            os.remove(onnx_path)
            
    except ImportError:
        print("✗ 需要安装: pip install tensorflow onnx-tf")
    except Exception as e:
        print(f"✗ TensorFlow 导出失败: {e}")


def export_to_tflite(model_path='mnist_model.pth', output_path='mnist_model.tflite'):
    """
    将模型导出为 TensorFlow Lite 格式（移动设备）
    
    参数:
        model_path: PyTorch 模型文件路径
        output_path: 输出的 TFLite 文件路径
    
    需要先转换为 TensorFlow，再转换为 TFLite
    """
    try:
        import tensorflow as tf
        
        # 先导出为 TensorFlow SavedModel
        tf_dir = 'mnist_tf_model_temp'
        export_to_tensorflow(model_path, tf_dir)
        
        # 转换为 TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(tf_dir)
        tflite_model = converter.convert()
        
        with open(output_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"✓ 模型已导出为 TensorFlow Lite 格式: {output_path}")
        print("  可以在 Android/iOS 移动设备上使用")
        
        # 清理临时目录
        import shutil
        if os.path.exists(tf_dir):
            shutil.rmtree(tf_dir)
            
    except ImportError:
        print("✗ 需要安装: pip install tensorflow")
    except Exception as e:
        print(f"✗ TFLite 导出失败: {e}")


def main():
    """
    主函数：演示各种格式转换
    """
    model_path = 'mnist_model.pth'
    
    print("=" * 60)
    print("MNIST 模型格式转换工具")
    print("=" * 60)
    print(f"\n源模型: {model_path}")
    print("\n支持的导出格式：")
    print("1. ONNX (.onnx) - 跨平台推理")
    print("2. TorchScript (.pt) - PyTorch 生产部署")
    print("3. TensorFlow (目录) - TensorFlow 框架")
    print("4. TensorFlow Lite (.tflite) - 移动设备")
    print("\n" + "-" * 60)
    
    # 检查模型文件是否存在
    import os
    if not os.path.exists(model_path):
        print(f"✗ 错误：找不到模型文件 {model_path}")
        print("  请先运行 mnist.py 训练并保存模型")
        return
    
    # 执行转换
    print("\n开始转换...\n")
    
    # 1. ONNX
    print("1. 转换为 ONNX 格式...")
    export_to_onnx(model_path, 'mnist_model.onnx')
    print()
    
    # 2. TorchScript
    print("2. 转换为 TorchScript 格式...")
    export_to_torchscript(model_path, 'mnist_model_traced.pt')
    print()
    
    # 3. TensorFlow（可选，需要额外依赖）
    # print("3. 转换为 TensorFlow 格式...")
    # export_to_tensorflow(model_path, 'mnist_tf_model')
    # print()
    
    # 4. TensorFlow Lite（可选，需要额外依赖）
    # print("4. 转换为 TensorFlow Lite 格式...")
    # export_to_tflite(model_path, 'mnist_model.tflite')
    # print()
    
    print("=" * 60)
    print("转换完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

