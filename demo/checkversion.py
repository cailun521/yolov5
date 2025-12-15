# -*- coding: utf-8 -*-
import torch
import torchvision

print("=" * 50)
print("PyTorch Info:")
print(f"  Version: {torch.__version__}")
print(f"  CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  CUDA Version: {torch.version.cuda}")
    print(f"  GPU Device: {torch.cuda.get_device_name(0)}")

print("\n" + "=" * 50)
print("TorchVision Info:")
print(f"  Version: {torchvision.__version__}")

print("\n" + "=" * 50)
print("Testing torchvision.ops.nms CUDA support:")
try:
    # Create test data
    boxes = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]], dtype=torch.float32).cuda()
    scores = torch.tensor([0.9, 0.8], dtype=torch.float32).cuda()
    
    # Try to run NMS on CUDA
    result = torchvision.ops.nms(boxes, scores, 0.5)
    print("  SUCCESS: torchvision.ops.nms works on CUDA")
    print(f"  Result: {result}")
except Exception as e:
    print(f"  FAILED: torchvision.ops.nms failed on CUDA")
    print(f"  Error: {type(e).__name__}: {e}")
    
    # Try on CPU
    try:
        boxes_cpu = boxes.cpu()
        scores_cpu = scores.cpu()
        result_cpu = torchvision.ops.nms(boxes_cpu, scores_cpu, 0.5)
        print("  SUCCESS: torchvision.ops.nms works on CPU")
        print(f"  Result: {result_cpu}")
    except Exception as e2:
        print(f"  FAILED: torchvision.ops.nms also failed on CPU")
        print(f"  Error: {type(e2).__name__}: {e2}")

print("\n" + "=" * 50)
print("Checking torchvision compilation info:")
try:
    # Check if CUDA support exists
    if hasattr(torchvision, '_C'):
        print("  torchvision._C module exists")
    else:
        print("  torchvision._C module does not exist")
except:
    pass
