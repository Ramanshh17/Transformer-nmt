"""
Inference script for trained Transformer model
"""
import torch
import argparse
from models.transformer import Transformer
from utils.tokenizer import Tokenizer
import yaml


def greedy_decode(
    model: torch.nn.Module,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int,
    end_symbol: int,
    device: torch.device
) -> torch.Tensor:
    """
    Greedy decoding for translation.
    
    Args:
        model: Trained Transformer model
        src: Source sequence (1, src_len)
        src_mask: Source mask
        max_len: Maximum length for generation
        start_symbol: Start token ID
        end_symbol: End token ID
        device: Device
    Returns:
        Generated sequence
    """
    model.eval()
    
    with torch.no_grad():
        # Encode source
        encoder_output = model.encode(src, src_mask)
        
        # Initialize decoder input with start symbol
        ys = torch.ones(1, 1).fill_(start_symbol).long().to(device)
        
        for i in range(max_len - 1):
            # Create target mask
            tgt_mask = torch.ones(1, 1, ys.size(1), ys.size(1)).bool().to(device)
            tgt_mask = torch.tril(tgt_mask)
            
            # Decode
            out = model.decode(ys, encoder_output, src_mask, tgt_mask)
            
            # Get next token
            prob = model.fc_out(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            next_word = next_word.item()
            
            # Append next token
            ys = torch.cat([ys, torch.ones(1, 1).fill_(next_word).long().to(device)], dim=1)
            
            # Stop if end token is generated
            if next_word == end_symbol:
                break
    
    return ys


def translate(
    model: torch.nn.Module,
    src_text: str,
    src_tokenizer: Tokenizer,
    tgt_tokenizer: Tokenizer,
    device: torch.device,
    max_len: int = 100
) -> str:
    """
    Translate a single sentence.
    
    Args:
        model: Trained model
        src_text: Source text
        src_tokenizer: Source tokenizer
        tgt_tokenizer: Target tokenizer
        device: Device
        max_len: Maximum generation length
    Returns:
        Translated text
    """
    model.eval()
    
    # Tokenize source
    src_tokens = [src_tokenizer.bos_id] + src_tokenizer.encode(src_text) + [src_tokenizer.eos_id]
    src = torch.tensor(src_tokens).unsqueeze(0).to(device)
    
    # Create source mask
    src_mask = torch.ones(1, 1, 1, src.size(1)).bool().to(device)
    
    # Generate translation
    output = greedy_decode(
        model, src, src_mask, max_len,
        tgt_tokenizer.bos_id, tgt_tokenizer.eos_id, device
    )
    
    # Decode output
    output_tokens = output.squeeze(0).tolist()
    translation = tgt_tokenizer.decode(output_tokens)
    
    return translation


def main():
    parser = argparse.ArgumentParser(description='Translate text using trained Transformer')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to config file')
    parser.add_argument('--text', type=str, required=True, help='Text to translate')
    parser.add_argument('--src_tokenizer', type=str, default='data/src_tokenizer.model', help='Source tokenizer')
    parser.add_argument('--tgt_tokenizer', type=str, default='data/tgt_tokenizer.model', help='Target tokenizer')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load tokenizers
    src_tokenizer = Tokenizer(args.src_tokenizer)
    tgt_tokenizer = Tokenizer(args.tgt_tokenizer)
    
    # Create model
    model = Transformer(
        src_vocab_size=src_tokenizer.vocab_size(),
        tgt_vocab_size=tgt_tokenizer.vocab_size(),
        d_model=config['model']['d_model'],
        num_heads=config['model']['num_heads'],
        num_encoder_layers=config['model']['num_encoder_layers'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        d_ff=config['model']['d_ff'],
        max_seq_length=config['model']['max_seq_length'],
        dropout=config['model']['dropout']
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Source: {args.text}")
    
    # Translate
    translation = translate(model, args.text, src_tokenizer, tgt_tokenizer, device)
    
    print(f"Translation: {translation}")


if __name__ == "__main__":
    main()