"""
Dataset and DataLoader
"""
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from typing import List, Tuple
import pickle
import os


class TranslationDataset(Dataset):
    """
    Dataset for translation pairs.
    """
    
    def __init__(
        self, 
        src_data: List[List[int]], 
        tgt_data: List[List[int]],
        src_vocab_size: int,
        tgt_vocab_size: int
    ):
        """
        Args:
            src_data: List of tokenized source sentences
            tgt_data: List of tokenized target sentences
            src_vocab_size: Source vocabulary size
            tgt_vocab_size: Target vocabulary size
        """
        assert len(src_data) == len(tgt_data)
        self.src_data = src_data
        self.tgt_data = tgt_data
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
    
    def __len__(self) -> int:
        return len(self.src_data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.src_data[idx], dtype=torch.long),
            torch.tensor(self.tgt_data[idx], dtype=torch.long)
        )


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]], pad_idx: int = 0):
    """
    Collate function to pad sequences in a batch.
    
    Args:
        batch: List of (src, tgt) pairs
        pad_idx: Padding index
    Returns:
        Padded src, tgt tensors
    """
    src_batch, tgt_batch = zip(*batch)
    
    # Pad sequences
    src_batch = pad_sequence(src_batch, batch_first=True, padding_value=pad_idx)
    tgt_batch = pad_sequence(tgt_batch, batch_first=True, padding_value=pad_idx)
    
    return src_batch, tgt_batch


def create_masks(src: torch.Tensor, tgt: torch.Tensor, pad_idx: int = 0):
    """
    Create attention masks for source and target sequences.
    
    Args:
        src: Source tensor (batch_size, src_seq_len)
        tgt: Target tensor (batch_size, tgt_seq_len)
        pad_idx: Padding index
    Returns:
        src_mask, tgt_mask
    """
    # Source mask (for padding)
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, src_seq_len)
    
    # Target mask (for padding and future positions)
    tgt_seq_len = tgt.size(1)
    tgt_padding_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, tgt_seq_len)
    
    # Causal mask
    tgt_causal_mask = torch.tril(
        torch.ones(tgt_seq_len, tgt_seq_len, device=tgt.device)
    ).bool().unsqueeze(0).unsqueeze(0)  # (1, 1, tgt_seq_len, tgt_seq_len)
    
    # Combine padding and causal mask
    tgt_mask = tgt_padding_mask & tgt_causal_mask
    
    return src_mask, tgt_mask