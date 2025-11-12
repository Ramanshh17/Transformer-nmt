"""
Complete Transformer Model
"""
import torch
import torch.nn as nn
from models.embeddings import TokenEmbedding, PositionalEncoding
from models.encoder import TransformerEncoder
from models.decoder import TransformerDecoder


class Transformer(nn.Module):
    """
    Complete Transformer model for sequence-to-sequence tasks.
    """
    
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        max_seq_length: int = 5000,
        dropout: float = 0.1
    ):
        """
        Args:
            src_vocab_size: Source vocabulary size
            tgt_vocab_size: Target vocabulary size
            d_model: Dimension of the model
            num_heads: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            d_ff: Dimension of feed-forward network
            max_seq_length: Maximum sequence length
            dropout: Dropout rate
        """
        super().__init__()
        
        self.d_model = d_model
        
        # Embeddings
        self.src_embedding = TokenEmbedding(src_vocab_size, d_model)
        self.tgt_embedding = TokenEmbedding(tgt_vocab_size, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        
        # Encoder and Decoder
        self.encoder = TransformerEncoder(
            num_encoder_layers, d_model, num_heads, d_ff, dropout
        )
        self.decoder = TransformerDecoder(
            num_decoder_layers, d_model, num_heads, d_ff, dropout
        )
        
        # Output projection
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize parameters
        self._init_parameters()
    
    def _init_parameters(self):
        """
        Initialize parameters using Xavier uniform initialization.
        """
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode the source sequence.
        
        Args:
            src: Source sequence (batch_size, src_seq_len)
            src_mask: Source padding mask
        Returns:
            Encoder output (batch_size, src_seq_len, d_model)
        """
        src_embedded = self.src_embedding(src)
        src_embedded = self.positional_encoding(src_embedded)
        return self.encoder(src_embedded, src_mask)
    
    def decode(
        self, 
        tgt: torch.Tensor, 
        encoder_output: torch.Tensor, 
        src_mask: torch.Tensor = None, 
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Decode the target sequence.
        
        Args:
            tgt: Target sequence (batch_size, tgt_seq_len)
            encoder_output: Encoder output (batch_size, src_seq_len, d_model)
            src_mask: Source padding mask
            tgt_mask: Target causal mask
        Returns:
            Decoder output (batch_size, tgt_seq_len, d_model)
        """
        tgt_embedded = self.tgt_embedding(tgt)
        tgt_embedded = self.positional_encoding(tgt_embedded)
        return self.decoder(tgt_embedded, encoder_output, src_mask, tgt_mask)
    
    def forward(
        self, 
        src: torch.Tensor, 
        tgt: torch.Tensor, 
        src_mask: torch.Tensor = None, 
        tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Forward pass of the Transformer.
        
        Args:
            src: Source sequence (batch_size, src_seq_len)
            tgt: Target sequence (batch_size, tgt_seq_len)
            src_mask: Source padding mask
            tgt_mask: Target causal mask
        Returns:
            Output logits (batch_size, tgt_seq_len, tgt_vocab_size)
        """
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        output = self.fc_out(decoder_output)
        return output
    
    @staticmethod
    def generate_square_subsequent_mask(size: int) -> torch.Tensor:
        """
        Generate a causal mask for the target sequence.
        
        Args:
            size: Sequence length
        Returns:
            Causal mask of shape (size, size)
        """
        mask = torch.triu(torch.ones(size, size), diagonal=1).bool()
        return ~mask  # Invert so True indicates allowed positions