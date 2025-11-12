"""
Training script for Transformer model
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import yaml
import argparse
import os
from tqdm import tqdm
import math

from models.transformer import Transformer
from data.dataset import TranslationDataset, collate_fn, create_masks
from utils.logger import setup_logger
from utils.metrics import calculate_bleu
from utils.tokenizer import Tokenizer


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss.
    """
    def __init__(self, vocab_size: int, padding_idx: int, smoothing: float = 0.1):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction='sum')
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.vocab_size = vocab_size
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions (batch_size * seq_len, vocab_size)
            target: Targets (batch_size * seq_len)
        """
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.vocab_size - 2))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[:, self.padding_idx] = 0
            mask = torch.nonzero(target == self.padding_idx, as_tuple=False)
            if mask.dim() > 0:
                true_dist.index_fill_(0, mask.squeeze(), 0.0)
        
        return self.criterion(pred, true_dist)


class NoamOptimizer:
    """
    Optimizer with warmup schedule as described in the paper.
    """
    def __init__(self, optimizer, d_model: int, warmup_steps: int):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.steps = 0
    
    def step(self):
        self.steps += 1
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.optimizer.step()
    
    def zero_grad(self):
        self.optimizer.zero_grad()
    
    def get_lr(self):
        return self.d_model ** (-0.5) * min(
            self.steps ** (-0.5),
            self.steps * self.warmup_steps ** (-1.5)
        )


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: NoamOptimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    logger,
    writer: SummaryWriter,
    grad_clip: float = 1.0
):
    """
    Train for one epoch.
    """
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, (src, tgt) in enumerate(progress_bar):
        src, tgt = src.to(device), tgt.to(device)
        
        # Prepare target input and output
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        
        # Create masks
        src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx=0)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(src, tgt_input, src_mask, tgt_mask)
        
        # Calculate loss
        output = output.reshape(-1, output.size(-1))
        tgt_output = tgt_output.reshape(-1)
        loss = criterion(output, tgt_output)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Update progress bar
        progress_bar.set_postfix({
            'loss': loss.item(),
            'lr': optimizer.get_lr()
        })
        
        # Log to tensorboard
        global_step = epoch * len(dataloader) + batch_idx
        writer.add_scalar('train/loss', loss.item(), global_step)
        writer.add_scalar('train/lr', optimizer.get_lr(), global_step)
    
    avg_loss = total_loss / len(dataloader)
    logger.info(f"Epoch {epoch} - Average Loss: {avg_loss:.4f}")
    
    return avg_loss


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    logger
):
    """
    Validate the model.
    """
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for src, tgt in tqdm(dataloader, desc="Validating"):
            src, tgt = src.to(device), tgt.to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            src_mask, tgt_mask = create_masks(src, tgt_input, pad_idx=0)
            
            output = model(src, tgt_input, src_mask, tgt_mask)
            
            output = output.reshape(-1, output.size(-1))
            tgt_output = tgt_output.reshape(-1)
            loss = criterion(output, tgt_output)
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    perplexity = math.exp(avg_loss)
    
    logger.info(f"Validation Loss: {avg_loss:.4f}, Perplexity: {perplexity:.4f}")
    
    return avg_loss, perplexity


def main(config_path: str):
    """
    Main training function.
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup logger
    logger = setup_logger('training', config['paths']['log_dir'])
    logger.info("Starting training...")
    logger.info(f"Configuration: {config}")
    
    # Create directories
    os.makedirs(config['paths']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['paths']['tensorboard_dir'], exist_ok=True)
    
    # Setup device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # TODO: Load your preprocessed data here
    # For demonstration, we'll create dummy data
    logger.info("Loading data...")
    
    # In a real scenario, you would load your tokenized data
    # Here's a placeholder
    src_vocab_size = config['data']['vocab_size']
    tgt_vocab_size = config['data']['vocab_size']
    
    # Create model
    logger.info("Creating model...")
    model = Transformer(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=config['model']['d_model'],
        num_heads=config['model']['num_heads'],
        num_encoder_layers=config['model']['num_encoder_layers'],
        num_decoder_layers=config['model']['num_decoder_layers'],
        d_ff=config['model']['d_ff'],
        max_seq_length=config['model']['max_seq_length'],
        dropout=config['model']['dropout']
    ).to(device)
    
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup optimizer and loss
    base_optimizer = torch.optim.Adam(
        model.parameters(),
        betas=(0.9, 0.98),
        eps=1e-9
    )
    optimizer = NoamOptimizer(
        base_optimizer,
        config['model']['d_model'],
        config['training']['warmup_steps']
    )
    
    criterion = LabelSmoothingLoss(
        vocab_size=tgt_vocab_size,
        padding_idx=0,
        smoothing=config['training']['label_smoothing']
    )
    
    # Setup tensorboard
    writer = SummaryWriter(config['paths']['tensorboard_dir'])
    
    # Training loop (placeholder - you need to load actual data)
    logger.info("=" * 50)
    logger.info("NOTE: This is a template. You need to:")
    logger.info("1. Download and preprocess your data")
    logger.info("2. Train tokenizers")
    logger.info("3. Create dataloaders")
    logger.info("=" * 50)
    
    # Example training loop structure:
    # for epoch in range(1, config['training']['num_epochs'] + 1):
    #     train_loss = train_epoch(model, train_loader, optimizer, criterion, device, epoch, logger, writer)
    #     val_loss, perplexity = validate(model, val_loader, criterion, device, logger)
    #     
    #     # Save checkpoint
    #     if epoch % config['checkpoint']['save_every'] == 0:
    #         checkpoint_path = os.path.join(config['paths']['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pt')
    #         torch.save({
    #             'epoch': epoch,
    #             'model_state_dict': model.state_dict(),
    #             'optimizer_state_dict': optimizer.optimizer.state_dict(),
    #             'loss': train_loss,
    #         }, checkpoint_path)
    #         logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    writer.close()
    logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Transformer model')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to config file')
    args = parser.parse_args()
    
    main(args.config)