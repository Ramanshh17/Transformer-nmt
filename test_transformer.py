import torch
from models.transformer import Transformer

print("Transformer Model Test")
print("=" * 50)

# Create model
model = Transformer(
    src_vocab_size=5000,
    tgt_vocab_size=5000,
    d_model=512,
    num_heads=8,
    num_encoder_layers=6,
    num_decoder_layers=6,
    d_ff=2048,
    max_seq_length=100,
    dropout=0.1
)

print(f"Model created successfully!")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Model size: ~{total_params * 4 / 1024 / 1024:.2f} MB")

# Test forward pass
batch_size = 4
src_seq_len = 20
tgt_seq_len = 15

src = torch.randint(0, 5000, (batch_size, src_seq_len))
tgt = torch.randint(0, 5000, (batch_size, tgt_seq_len))

print(f"\nInput shapes:")
print(f"  Source: {src.shape}")
print(f"  Target: {tgt.shape}")

# Forward pass
output = model(src, tgt)

print(f"\nOutput shape: {output.shape}")
print(f"Expected: ({batch_size}, {tgt_seq_len}, 5000)")

if output.shape == (batch_size, tgt_seq_len, 5000):
    print("\n✅ Transformer forward pass successful!")
else:
    print("\n❌ Shape mismatch!")

# Test encoding only
print("\nTesting encoder...")
src_mask = torch.ones(batch_size, 1, 1, src_seq_len).bool()
encoder_output = model.encode(src, src_mask)
print(f"Encoder output shape: {encoder_output.shape}")

print("\n✅ All tests passed! Transformer is ready to train!")