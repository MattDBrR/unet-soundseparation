import musdb
import random
from config import *
import librosa
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MUSDBDataset(Dataset):
    """
    PyTorch Dataset for MUSDB18 with on-the-fly spectrogram computation.
    Optimized for GPU training with efficient data loading.
    """
    def __init__(self, mus, samples_per_epoch=1000):
        self.mus = mus
        self.samples_per_epoch = samples_per_epoch
        self.tracks = mus.tracks

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, idx):
        """
        Generate a random patch from a random track.
        Returns tensors ready for GPU transfer.
        """
        # Select random track and time window
        track = random.choice(self.tracks)
        track.chunk_duration = 11
        track.chunk_start = random.uniform(0, max(0, track.duration - track.chunk_duration))

        # Load and convert to mono
        x_mix = np.mean(track.audio.T, axis=0)
        y_voc = np.mean(track.targets['vocals'].audio.T, axis=0)
        y_instru = x_mix - y_voc

        # Resample to target sample rate
        x_mix = librosa.resample(x_mix, orig_sr=track.rate, target_sr=DOWN_SR)
        y_voc = librosa.resample(y_voc, orig_sr=track.rate, target_sr=DOWN_SR)
        y_instru = librosa.resample(y_instru, orig_sr=track.rate, target_sr=DOWN_SR)

        # Compute STFT spectrograms
        X_mix = np.abs(librosa.stft(x_mix, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))
        Y_voc = np.abs(librosa.stft(y_voc, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))
        Y_instru = np.abs(librosa.stft(y_instru, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))

        # Normalize
        norm = X_mix.max()
        if norm > 0:
            X_mix /= norm
            Y_voc /= norm
            Y_instru /= norm

        # Extract random patch
        num_frames = X_mix.shape[1]
        if num_frames < PATCH_SIZE:
            # Pad if necessary
            pad_width = PATCH_SIZE - num_frames
            X_mix = np.pad(X_mix, ((0, 0), (0, pad_width)), mode='constant')
            Y_voc = np.pad(Y_voc, ((0, 0), (0, pad_width)), mode='constant')
            Y_instru = np.pad(Y_instru, ((0, 0), (0, pad_width)), mode='constant')
            start = 0
        else:
            start = random.randint(0, num_frames - PATCH_SIZE)

        end = start + PATCH_SIZE

        # Extract patch and convert to tensor format: (1, 512, 128)
        X_patch = torch.from_numpy(X_mix[:512, start:end]).unsqueeze(0).float()
        Y_voc_patch = torch.from_numpy(Y_voc[:512, start:end]).unsqueeze(0).float()
        Y_instru_patch = torch.from_numpy(Y_instru[:512, start:end]).unsqueeze(0).float()

        return X_patch, Y_voc_patch, Y_instru_patch


def get_dataloader(mus, batch_size=16, num_workers=4, samples_per_epoch=1000, pin_memory=True):
    """
    Create optimized DataLoader for GPU training.

    Args:
        mus: MUSDB database instance
        batch_size: Number of samples per batch
        num_workers: Number of parallel data loading workers
        samples_per_epoch: Number of samples to generate per epoch
        pin_memory: Use pinned memory for faster GPU transfer

    Returns:
        DataLoader instance
    """
    dataset = MUSDBDataset(mus, samples_per_epoch=samples_per_epoch)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0  # Keep workers alive between epochs
    )

    return dataloader


# Legacy generator for backward compatibility
def batch_generator(mus, batch_size = 16):
    while True:
        X_batch = []
        Y_voc_batch = []
        Y_instru_batch = []

        while len(X_batch) < batch_size:
            track = random.choice(mus.tracks)
            track.chunk_duration = 11
            track.chunk_start = random.uniform(0, max(0, track.duration - track.chunk_duration))

            x_mix = np.mean(track.audio.T, axis=0)
            y_voc = np.mean(track.targets['vocals'].audio.T, axis=0)
            y_instru = x_mix - y_voc

            x_mix = librosa.resample(x_mix, orig_sr=track.rate, target_sr=DOWN_SR)
            y_voc = librosa.resample(y_voc, orig_sr=track.rate, target_sr=DOWN_SR)
            y_instru = librosa.resample(y_instru, orig_sr=track.rate, target_sr=DOWN_SR)

            X_mix = np.abs(librosa.stft(x_mix, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))
            Y_voc = np.abs(librosa.stft(y_voc, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))
            Y_instru = np.abs(librosa.stft(y_instru, n_fft=WINDOW_SIZE, hop_length=HOP_LENGTH))

            norm = X_mix.max()
            X_mix /= norm
            Y_voc /= norm
            Y_instru /= norm

            num_frames = X_mix.shape[1]
            if num_frames < PATCH_SIZE:
                continue

            num_patches = (num_frames - PATCH_SIZE) // SAMPLING_STRIDE
            if num_patches == 0:
                num_patches = 1

            starts = np.random.randint(0, num_frames - PATCH_SIZE + 1, num_patches)

            for start in starts:
                if len(X_batch) >= batch_size:
                    break

                end = start + PATCH_SIZE
                X_batch.append(X_mix[:, start:end, np.newaxis])
                Y_voc_batch.append(Y_voc[:, start:end, np.newaxis])
                Y_instru_batch.append(Y_instru[:, start:end, np.newaxis])

        yield np.array(X_batch[:batch_size]), np.array(Y_voc_batch[:batch_size]), np.array(Y_instru_batch[:batch_size])