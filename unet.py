import torch
import torch.nn as nn


class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder: conv → batchnorm → leaky_relu
        self.enc1 = self._enc_block(1, 16)
        self.enc2 = self._enc_block(16, 32)
        self.enc3 = self._enc_block(32, 64)
        self.enc4 = self._enc_block(64, 128)
        self.enc5 = self._enc_block(128, 256)
        self.enc6 = self._enc_block(256, 512)

        # Decoder: deconv → batchnorm → relu → dropout (first 3 only)
        self.dec1 = self._dec_block(512, 256, dropout=0.5)
        self.dec2 = self._dec_block(512, 128, dropout=0.5)   # 256+256 from skip
        self.dec3 = self._dec_block(256, 64, dropout=0.5)    # 128+128 from skip
        self.dec4 = self._dec_block(128, 32)                  # 64+64 from skip
        self.dec5 = self._dec_block(64, 16)                   # 32+32 from skip
        self.dec6 = nn.ConvTranspose2d(32, 1, 5, stride=2, padding=2, output_padding=1)

    def _enc_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 5, stride=2, padding=2),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2)
        )

    def _dec_block(self, in_ch, out_ch, dropout=0.0):
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 5, stride=2, padding=2, output_padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU()
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)

        # Decoder with skip connections
        d1 = self.dec1(e6)
        d2 = self.dec2(torch.cat([d1, e5], dim=1))
        d3 = self.dec3(torch.cat([d2, e4], dim=1))
        d4 = self.dec4(torch.cat([d3, e3], dim=1))
        d5 = self.dec5(torch.cat([d4, e2], dim=1))
        d6 = self.dec6(torch.cat([d5, e1], dim=1))

        # Sigmoid mask
        return torch.sigmoid(d6)

