import musdb
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from unet import UNet
from generator import get_dataloader
from config import BATCH_SIZE
from tqdm import tqdm
import time

mus = musdb.DB(root='data', subsets='train')


def get_device():
    """
    Automatically detect the best available device.
    Priority: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        # Enable cudnn benchmark for optimal performance
        torch.backends.cudnn.benchmark = True
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using Apple MPS")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def train(epochs=100,
          samples_per_epoch=1000,
          device=None,
          batch_size=None,
          num_workers=4,
          use_amp=True,
          gradient_clip=1.0,
          lr=1e-4):
    """
    Optimized training loop with GPU acceleration.

    Args:
        epochs: Number of training epochs
        samples_per_epoch: Number of samples per epoch
        device: Training device (auto-detected if None)
        batch_size: Batch size (uses config default if None)
        num_workers: Number of data loading workers
        use_amp: Use Automatic Mixed Precision (FP16) for faster training
        gradient_clip: Max gradient norm (0 to disable)
        lr: Learning rate
    """
    # Setup device
    if device is None:
        device = get_device()

    if batch_size is None:
        batch_size = BATCH_SIZE

    # Initialize model
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Mixed precision training setup (for CUDA)
    use_amp = use_amp and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None

    # Create optimized DataLoader
    dataloader = get_dataloader(
        mus,
        batch_size=batch_size,
        num_workers=num_workers,
        samples_per_epoch=samples_per_epoch,
        pin_memory=(device.type == 'cuda')
    )

    print(f"\n{'='*60}")
    print(f"Training Configuration:")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Samples per epoch: {samples_per_epoch}")
    print(f"Num workers: {num_workers}")
    print(f"Mixed Precision (AMP): {use_amp}")
    print(f"Gradient clipping: {gradient_clip if gradient_clip > 0 else 'Disabled'}")
    print(f"Learning rate: {lr}")
    print(f"{'='*60}\n")

    # Training loop
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        epoch_start = time.time()

        # Progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}",
                   leave=True, dynamic_ncols=True)

        for batch_idx, (X, Y_voc, _) in enumerate(pbar):
            # Data already in correct format from DataLoader: (B, 1, 512, 128)
            X = X.to(device, non_blocking=True)
            Y = Y_voc.to(device, non_blocking=True)

            # Mixed precision training
            if use_amp:
                with autocast():
                    mask = model(X)
                    loss = nn.L1Loss()(mask * X, Y)

                optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
                scaler.scale(loss).backward()

                # Gradient clipping
                if gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

                scaler.step(optimizer)
                scaler.update()
            else:
                mask = model(X)
                loss = nn.L1Loss()(mask * X, Y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Gradient clipping
                if gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

                optimizer.step()

            epoch_loss += loss.item()

            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        # Epoch statistics
        avg_loss = epoch_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        samples_per_sec = samples_per_epoch / epoch_time

        print(f"\nEpoch {epoch+1}/{epochs} Summary:")
        print(f"  Average Loss: {avg_loss:.6f}")
        print(f"  Time: {epoch_time:.2f}s")
        print(f"  Throughput: {samples_per_sec:.1f} samples/s")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = f"model_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")

    # Save final model
    final_path = "model_final.pt"
    torch.save({
        'epoch': epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
    }, final_path)
    print(f"\n{'='*60}")
    print(f"Training complete! Saved {final_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Auto-detect device and train
    train(
        epochs=20,
        samples_per_epoch=1000,  # 1000 samples per epoch = ~63 batches with batch_size=16
        num_workers=4,  # Parallel data loading
        use_amp=True,  # Mixed precision for CUDA GPUs
        gradient_clip=1.0,
        lr=1e-4
    )