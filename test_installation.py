"""
Test script to verify all installations
"""
import sys

print("=" * 60)
print("TESTING PYTHON AND PACKAGE INSTALLATIONS")
print("=" * 60)

# Test 1: Python Version
print(f"\n1. Python Version: {sys.version}")
python_version = sys.version_info
if python_version.major == 3 and python_version.minor >= 8:
    print("   ✅ Python version is compatible (3.8+)")
else:
    print("   ❌ Python version too old! Need 3.8+")
    sys.exit(1)

# Test 2: PyTorch
print("\n2. Testing PyTorch...")
try:
    import torch
    print(f"   ✅ PyTorch version: {torch.__version__}")
    print(f"   ✅ CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   ✅ CUDA version: {torch.version.cuda}")
        print(f"   ✅ GPU: {torch.cuda.get_device_name(0)}")
except ImportError as e:
    print(f"   ❌ PyTorch import failed: {e}")
    sys.exit(1)

# Test 3: NumPy
print("\n3. Testing NumPy...")
try:
    import numpy as np
    print(f"   ✅ NumPy version: {np.__version__}")
except ImportError as e:
    print(f"   ❌ NumPy import failed: {e}")

# Test 4: SentencePiece
print("\n4. Testing SentencePiece...")
try:
    import sentencepiece as spm
    print(f"   ✅ SentencePiece version: {spm.__version__}")
except ImportError as e:
    print(f"   ❌ SentencePiece import failed: {e}")

# Test 5: Datasets
print("\n5. Testing Datasets...")
try:
    import datasets
    print(f"   ✅ Datasets library imported successfully")
except ImportError as e:
    print(f"   ❌ Datasets import failed: {e}")

# Test 6: SacreBLEU
print("\n6. Testing SacreBLEU...")
try:
    import sacrebleu
    print(f"   ✅ SacreBLEU imported successfully")
except ImportError as e:
    print(f"   ❌ SacreBLEU import failed: {e}")

# Test 7: PyYAML
print("\n7. Testing PyYAML...")
try:
    import yaml
    print(f"   ✅ PyYAML imported successfully")
except ImportError as e:
    print(f"   ❌ PyYAML import failed: {e}")

# Test 8: TensorBoard
print("\n8. Testing TensorBoard...")
try:
    import tensorboard
    print(f"   ✅ TensorBoard imported successfully")
except ImportError as e:
    print(f"   ❌ TensorBoard import failed: {e}")

# Test 9: tqdm
print("\n9. Testing tqdm...")
try:
    from tqdm import tqdm
    print(f"   ✅ tqdm imported successfully")
except ImportError as e:
    print(f"   ❌ tqdm import failed: {e}")

# Test 10: Matplotlib
print("\n10. Testing Matplotlib...")
try:
    import matplotlib
    print(f"   ✅ Matplotlib version: {matplotlib.__version__}")
except ImportError as e:
    print(f"   ❌ Matplotlib import failed: {e}")

# Test 11: Our model files
print("\n11. Testing custom model imports...")
try:
    from models.transformer import Transformer
    print(f"   ✅ Transformer model imported")
except ImportError as e:
    print(f"   ❌ Transformer import failed: {e}")
    print(f"      Error: {e}")

try:
    from models.attention import MultiHeadAttention
    print(f"   ✅ MultiHeadAttention imported")
except ImportError as e:
    print(f"   ❌ MultiHeadAttention import failed: {e}")

try:
    from models.embeddings import PositionalEncoding, TokenEmbedding
    print(f"   ✅ PositionalEncoding imported")
except ImportError as e:
    print(f"   ❌ PositionalEncoding import failed: {e}")

# Test 12: Create a simple model
print("\n12. Testing model creation...")
try:
    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=512,
        num_heads=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=2048,
        max_seq_length=100,
        dropout=0.1
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   ✅ Model created successfully!")
    print(f"   ✅ Total parameters: {total_params:,}")
except Exception as e:
    print(f"   ❌ Model creation failed: {e}")

# Test 13: Test forward pass
print("\n13. Testing forward pass...")
try:
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    
    src = torch.randint(0, 1000, (batch_size, src_seq_len))
    tgt = torch.randint(0, 1000, (batch_size, tgt_seq_len))
    
    output = model(src, tgt)
    print(f"   ✅ Forward pass successful!")
    print(f"   ✅ Input shapes: src={src.shape}, tgt={tgt.shape}")
    print(f"   ✅ Output shape: {output.shape}")
    
    expected_shape = (batch_size, tgt_seq_len, 1000)
    if output.shape == expected_shape:
        print(f"   ✅ Output shape is correct!")
    else:
        print(f"   ⚠️  Output shape: {output.shape}, expected: {expected_shape}")
except Exception as e:
    print(f"   ❌ Forward pass failed: {e}")

print("\n" + "=" * 60)
print("INSTALLATION TEST COMPLETE!")
print("=" * 60)
print("\n✅ If you see mostly checkmarks above, you're ready to continue!")
print("❌ If you see X marks, install missing packages with:")
print("   pip install <package-name>")
print("\n")