"""
Unit tests for Transformer model
"""
import torch
import pytest
from models.transformer import Transformer
from models.attention import MultiHeadAttention
from models.embeddings import PositionalEncoding


def test_transformer_forward():
    """Test forward pass of Transformer."""
    batch_size = 2
    src_seq_len = 10
    tgt_seq_len = 8
    src_vocab_size = 1000
    tgt_vocab_size = 1000
    
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=512,
        num_heads=8,
        num_encoder_layers=2,
        num_decoder_layers=2
    )
    
    src = torch.randint(0, src_vocab_size, (batch_size, src_seq_len))
    tgt = torch.randint(0, tgt_vocab_size, (batch_size, tgt_seq_len))
    
    output = model(src, tgt)
    
    assert output.shape == (batch_size, tgt_seq_len, tgt_vocab_size)


def test_multi_head_attention():
    """Test Multi-Head Attention."""
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    
    mha = MultiHeadAttention(d_model, num_heads)
    
    x = torch.randn(batch_size, seq_len, d_model)
    output = mha(x, x, x)
    
    assert output.shape == (batch_size, seq_len, d_model)


def test_positional_encoding():
    """Test Positional Encoding."""
    batch_size = 2
    seq_len = 10
    d_model = 512
    
    pe = PositionalEncoding(d_model)
    x = torch.randn(batch_size, seq_len, d_model)
    output = pe(x)
    
    assert output.shape == (batch_size, seq_len, d_model)


if __name__ == "__main__":
    pytest.main([__file__])