import musdb
import random
from config import *
import librosa
import os
import numpy as np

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