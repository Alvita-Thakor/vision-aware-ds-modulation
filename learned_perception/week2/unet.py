"""
A small U-Net: takes a 128x128 grey picture, gives a 128x128 mask.

    encoder  (going down)  finds WHAT is in the picture; each step halves
                           the size and doubles the number of channels
    decoder  (going up)    works out WHERE it is, back at full size
    skip connections       copy each encoder level straight across to the
                           decoder, so fine details are not lost

Shapes for one picture (channels x height x width):
    input            1 x 128 x 128
    down 1          16 x 128 x 128
    down 2          32 x  64 x  64
    down 3          64 x  32 x  32
    bottom         128 x  16 x  16
    up 3            64 x  32 x  32   (+ copy of down 3)
    up 2            32 x  64 x  64   (+ copy of down 2)
    up 1            16 x 128 x 128   (+ copy of down 1)
    output           1 x 128 x 128   one score per pixel ("logit")

The output is a logit, not a probability: sigmoid(logit) > 0.5 means
"this pixel belongs to the obstacle".
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU. Keeps the size."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.pool = nn.MaxPool2d(2)          # halves height and width

        self.down1 = DoubleConv(1, c1)
        self.down2 = DoubleConv(c1, c2)
        self.down3 = DoubleConv(c2, c3)
        self.bottom = DoubleConv(c3, c4)

        # ConvTranspose2d with stride 2 doubles height and width.
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 * 2, c3)   # *2 because of the skip copy
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.out = nn.Conv2d(c1, 1, kernel_size=1)   # 16 channels -> 1 score

    def forward(self, x):
        d1 = self.down1(x)                   # 16 x 128 x 128
        d2 = self.down2(self.pool(d1))       # 32 x 64 x 64
        d3 = self.down3(self.pool(d2))       # 64 x 32 x 32
        b = self.bottom(self.pool(d3))       # 128 x 16 x 16

        # torch.cat(..., dim=1) glues the skip copy on as extra channels.
        u3 = self.dec3(torch.cat([self.up3(b), d3], dim=1))    # 64 x 32 x 32
        u2 = self.dec2(torch.cat([self.up2(u3), d2], dim=1))   # 32 x 64 x 64
        u1 = self.dec1(torch.cat([self.up1(u2), d1], dim=1))   # 16 x 128 x 128

        return self.out(u1)                  # 1 x 128 x 128


if __name__ == "__main__":
    # Quick check: python -m learned_perception.week2.unet
    model = UNet()
    x = torch.zeros(2, 1, 128, 128)          # a batch of 2 pictures
    print("input ", tuple(x.shape))
    print("output", tuple(model(x).shape))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
