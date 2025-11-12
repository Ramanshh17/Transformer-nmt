import torch
from models.attention import MultiHeadAttention

print("Multi-Head Attention Test")
print("=" * 50)

# Parameters
batch_size = 2
seq_len = 10
d_model = 512
num_heads = 8

# Create attention layer
attention = MultiHeadAttention(d_model, num_heads)

# Create input
x = torch.randn(batch_size, seq_len, d_model)

# Forward pass
output = attention(x, x, x)

print(f"Input shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Expected shape: ({batch_size}, {seq_len}, {d_model})")

if output.shape == (batch_size, seq_len, d_model):
    print("\n✅ Multi-Head Attention is working correctly!")
else:
    print("\n❌ Shape mismatch!")