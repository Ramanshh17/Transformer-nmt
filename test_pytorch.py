import torch
import torch.nn as nn

print("PyTorch Test")
print("=" * 50)

# Check version
print(f"PyTorch version: {torch.__version__}")

# Check CUDA
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Create tensor
x = torch.randn(3, 4)
print(f"\nTensor created:\n{x}")

# Simple neural network
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)
    
    def forward(self, x):
        return self.fc(x)

model = SimpleNet()
print(f"\nModel created: {model}")

# Test forward pass
input_tensor = torch.randn(2, 10)
output = model(input_tensor)
print(f"\nInput shape: {input_tensor.shape}")
print(f"Output shape: {output.shape}")

print("\n PyTorch is working correctly!")