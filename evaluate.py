"""
Evaluation script
"""
import torch
import argparse
import yaml
from tqdm import tqdm

from models.transformer import Transformer
from utils.metrics import calculate_bleu
from utils.tokenizer import Tokenizer
from data.dataset import TranslationDataset, collate_fn, create_masks
from torch.utils.data import DataLoader


def evaluate_model(
    model,
    dataloader,
    src_tokenizer,
    tgt_tokenizer,
    device
):
    """Evaluate model on test set."""
    model.eval()
    predictions = []
    references = []
    
    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc="Evaluating"):
            src = src.to(device)
            
            # Translate each sentence
            for i in range(src.size(0)):
                src_sent = src[i:i+1]
                tgt_sent = tgt[i]
                
                # Generate translation (implement greedy decode here)
                # pred = translate(model, src_sent, ...)
                
                # predictions.append(pred)
                # references.append(tgt_tokenizer.decode(tgt_sent))
                pass
    
    # Calculate BLEU
    # bleu = calculate_bleu(predictions, references)
    # print(f"BLEU Score: {bleu:.2f}")
    
    return 0  # bleu


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, default='config/config.yaml')
    args = parser.parse_args()
    
    print("Evaluation script - To be implemented with your data")