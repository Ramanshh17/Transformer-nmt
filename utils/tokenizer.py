"""
Tokenizer utilities
"""
import sentencepiece as spm
import os
from typing import List


class Tokenizer:
    """
    Wrapper for SentencePiece tokenizer.
    """
    
    def __init__(self, model_path: str = None):
        """
        Args:
            model_path: Path to trained SentencePiece model
        """
        self.sp = None
        if model_path and os.path.exists(model_path):
            self.sp = spm.SentencePieceProcessor()
            self.sp.load(model_path)
    
    def train(
        self, 
        input_files: List[str], 
        model_prefix: str, 
        vocab_size: int = 32000,
        character_coverage: float = 1.0,
        model_type: str = "bpe"
    ):
        """
        Train a SentencePiece model.
        
        Args:
            input_files: List of input text files
            model_prefix: Prefix for output model files
            vocab_size: Vocabulary size
            character_coverage: Character coverage
            model_type: Model type (bpe, unigram, char, word)
        """
        input_argument = ",".join(input_files)
        
        spm.SentencePieceTrainer.train(
            input=input_argument,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            character_coverage=character_coverage,
            model_type=model_type,
            pad_id=0,
            unk_id=1,
            bos_id=2,
            eos_id=3,
        )
        
        # Load the trained model
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(f"{model_prefix}.model")
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.encode_as_ids(text)
    
    def decode(self, ids: List[int]) -> str:
        """Decode token IDs to text."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.decode_ids(ids)
    
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        if self.sp is None:
            raise ValueError("Tokenizer not loaded. Train or load a model first.")
        return self.sp.get_piece_size()
    
    @property
    def pad_id(self) -> int:
        return 0
    
    @property
    def unk_id(self) -> int:
        return 1
    
    @property
    def bos_id(self) -> int:
        return 2
    
    @property
    def eos_id(self) -> int:
        return 3