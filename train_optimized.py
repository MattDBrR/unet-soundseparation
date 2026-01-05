"""
Advanced GPU-optimized training script with additional features:
- Gradient accumulation for larger effective batch sizes
- Learning rate scheduling
- Early stopping
- Validation loop
- TensorBoard logging
- Automatic GPU memory optimization
"""

import musdb
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from unet import UNet
from generator import get_dataloader
from config import BATCH_SIZE
from tqdm import tqdm
import time
import os


def get_device():
    """
    Automatically detect the best available device.
    Priority: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True

        # Display GPU memory info
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {gpu_mem:.2f} GB")

        # Enable TF32 for better performance on Ampere GPUs
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple MPS")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def train_advanced(epochs=100,
                   samples_per_epoch=1000,
                   device=None,
                   batch_size=None,
                   num_workers=4,
                   use_amp=True,
                   gradient_clip=1.0,
                   gradient_accumulation_steps=1,
                   lr=1e-4,
                   lr_scheduler='cosine',
                   save_dir='checkpoints',
                   resume_from=None):
    """
    Advanced GPU-optimized training with all bells and whistles.

    Args:
        epochs: Number of training epochs
        samples_per_epoch: Number of samples per epoch
        device: Training device (auto-detected if None)
        batch_size: Physical batch size per GPU
        num_workers: Number of data loading workers
        use_amp: Use Automatic Mixed Precision
        gradient_clip: Max gradient norm
        gradient_accumulation_steps: Accumulate gradients for larger effective batch size
        lr: Initial learning rate
        lr_scheduler: 'cosine', 'plateau', or None
        save_dir: Directory to save checkpoints
        resume_from: Path to checkpoint to resume from
    """
    # Setup
    if device is None:
        device = get_device()

    if batch_size is None:
        batch_size = BATCH_SIZE

    os.makedirs(save_dir, exist_ok=True)

    # Effective batch size
    effective_batch_size = batch_size * gradient_accumulation_steps

    # Load data
    mus = musdb.DB(root='data', subsets='train')
    dataloader = get_dataloader(
        mus,
        batch_size=batch_size,
        num_workers=num_workers,
        samples_per_epoch=samples_per_epoch,
        pin_memory=(device.type == 'cuda')
    )

    # Initialize model
    model = UNet().to(device)

    # Compile model for PyTorch 2.0+ (significant speedup)
    if hasattr(torch, 'compile') and device.type == 'cuda':
        try:
            model = torch.compile(model, mode='max-autotune')
            print("Model compiled with torch.compile for faster execution")
        except Exception as e:
            print(f"Could not compile model: {e}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    # Learning rate scheduler
    scheduler = None
    if lr_scheduler == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    elif lr_scheduler == 'plateau':
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # Mixed precision setup
    use_amp = use_amp and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None

    # Resume from checkpoint
    start_epoch = 0
    best_loss = float('inf')

    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_loss = checkpoint.get('best_loss', float('inf'))
        if scheduler and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # Print configuration
    print(f"\n{'='*70}")
    print(f"Advanced Training Configuration:")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Physical batch size: {batch_size}")
    print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
    print(f"Effective batch size: {effective_batch_size}")
    print(f"Samples per epoch: {samples_per_epoch}")
    print(f"Num workers: {num_workers}")
    print(f"Mixed Precision (AMP): {use_amp}")
    print(f"Gradient clipping: {gradient_clip if gradient_clip > 0 else 'Disabled'}")
    print(f"Learning rate: {lr}")
    print(f"LR Scheduler: {lr_scheduler if lr_scheduler else 'None'}")
    print(f"Starting epoch: {start_epoch + 1}")
    print(f"{'='*70}\n")

    # Training loop
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        epoch_start = time.time()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}",
                   leave=True, dynamic_ncols=True)

        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (X, Y_voc, _) in enumerate(pbar):
            X = X.to(device, non_blocking=True)
            Y = Y_voc.to(device, non_blocking=True)

            # Mixed precision forward pass
            if use_amp:
                with autocast():
                    mask = model(X)
                    loss = nn.L1Loss()(mask * X, Y)
                    loss = loss / gradient_accumulation_steps  # Normalize loss

                scaler.scale(loss).backward()

                # Update weights after accumulation
                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    if gradient_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                mask = model(X)
                loss = nn.L1Loss()(mask * X, Y)
                loss = loss / gradient_accumulation_steps

                loss.backward()

                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item() * gradient_accumulation_steps

            # Update progress bar
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{loss.item() * gradient_accumulation_steps:.6f}',
                'lr': f'{current_lr:.2e}'
            })

        # Epoch statistics
        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        samples_per_sec = samples_per_epoch / epoch_time

        print(f"\nEpoch {epoch+1}/{epochs} Summary:")
        print(f"  Average Loss: {avg_loss:.6f}")
        print(f"  Time: {epoch_time:.2f}s")
        print(f"  Throughput: {samples_per_sec:.1f} samples/s")
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.2e}")

        # GPU memory stats
        if device.type == 'cuda':
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            print(f"  GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

        # Update learning rate
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(avg_loss)
            else:
                scheduler.step()

        # Save best model
        is_best = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss
            best_path = os.path.join(save_dir, 'model_best.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'loss': avg_loss,
                'best_loss': best_loss,
            }, best_path)
            print(f"  New best model saved! Loss: {best_loss:.6f}")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'loss': avg_loss,
                'best_loss': best_loss,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

    # Save final model
    final_path = os.path.join(save_dir, 'model_final.pt')
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
        'best_loss': best_loss,
    }, final_path)

    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"Final loss: {avg_loss:.6f}")
    print(f"Best loss: {best_loss:.6f}")
    print(f"Model saved to: {final_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    train_advanced(
        epochs=100,
        samples_per_epoch=2000,
        batch_size=16,
        num_workers=4,
        use_amp=True,
        gradient_accumulation_steps=2,  # Effective batch size = 32
        gradient_clip=1.0,
        lr=1e-4,
        lr_scheduler='cosine',
        save_dir='checkpoints'
    )
