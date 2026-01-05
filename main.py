import musdb
import torch
import torch.nn as nn
from unet import UNet
from generator import batch_generator
from config import BATCH_SIZE

mus = musdb.DB(root='data', subsets='train')

def train(epochs=100, steps_per_epoch=100, device='cpu'):
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    generator = batch_generator(mus, BATCH_SIZE)

    print(f"Training on {device}")
    print(f"Epochs: {epochs}, Steps/epoch: {steps_per_epoch}")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for step in range(steps_per_epoch):
            X, Y_voc, _ = next(generator)

            # Convert: (B, 513, 128, 1) → (B, 1, 512, 128)
            X = torch.from_numpy(X[:, :512, :, :]).permute(0, 3, 1, 2).float().to(device)
            Y = torch.from_numpy(Y_voc[:, :512, :, :]).permute(0, 3, 1, 2).float().to(device)

            optimizer.zero_grad()
            mask = model(X)
            loss = nn.L1Loss()(mask * X, Y)  # Paper's loss: ||mask * input - target||_1
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / steps_per_epoch
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pt")
            print(f"  Saved model_epoch_{epoch+1}.pt")

    # Save final model
    torch.save(model.state_dict(), "model_final.pt")
    print("Training complete! Saved model_final.pt")


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    train(epochs=20, steps_per_epoch=50, device=device)