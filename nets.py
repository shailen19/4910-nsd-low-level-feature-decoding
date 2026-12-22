"""Neural decoders: fMRI voxels → one feature map.

    BrainConv   conv2 from the contrast experiments (05b/06), decoder sized to each map
    BrainUNet   same encoder; the brain code is also fed into every decoder level (skips).
                On 8×8 maps there are no doublings, so it is the same network as BrainConv.
"""
import math
import torch
import torch.nn as nn


def up_block(c_in, c_out, dec_dropout):
    """Double the size, then a 3×3 conv."""

    # https://docs.pytorch.org/docs/2.16/generated/torch.nn.Upsample.html

    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                         nn.Conv2d(c_in, c_out, 3, padding=1, padding_mode="reflect"),
                         nn.GELU(), nn.Dropout2d(dec_dropout))


class BrainConv(nn.Module):
    """Voxels → 512 code → 64×8×8 image → log2(grid/8) doublings → out_ch × grid × grid, flattened (chw)."""
    def __init__(self, out_ch, out_grid, n_vox, hidden=512, dropout=0.3, dec_dropout=0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(dropout),

            # https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html
            # applied a linear transformation and maps onto  512 hidden feature

            # https://docs.pytorch.org/docs/2.16/generated/torch.nn.LayerNorm.html
            # LayerNorm - normalization layer applied over the inputs

            # https://docs.pytorch.org/docs/2.16/generated/torch.nn.GELU.html
            # GELU pushes the negative values to 0 and keeps positive values
            nn.Linear(n_vox, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64 * 8 * 8))
        n_up = int(math.log2(out_grid // 8))
        chans = [64, 32, 16, 8][: n_up + 1]

        # https://docs.pytorch.org/docs/2.16/generated/torch.nn.Conv2d.html
        # nn.Conv2d((in_channels, out_channels, kernel_size)
        self.decoder = nn.Sequential(*[up_block(chans[k], chans[k + 1], dec_dropout) for k in range(n_up)],
                                     nn.Conv2d(chans[n_up], out_ch, 1))

    def forward(self, x):
        return self.decoder(self.encoder(x).view(-1, 64, 8, 8)).flatten(1)


class BrainUNet(nn.Module):
    """BrainConv plus skips: the 512 brain code is projected straight into every decoder level."""
    def __init__(self, out_ch, out_grid, n_vox, hidden=512, dropout=0.3, dec_dropout=0.2, skip_ch=None):
        super().__init__()
        skip_ch = skip_ch or {16: 16, 32: 8, 64: 4}
        self.n_up = int(math.log2(out_grid // 8))
        self.encoder = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_vox, hidden),
                                     nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.start = nn.Linear(hidden, 64 * 8 * 8)
        chans = [64, 32, 16, 8][: self.n_up + 1]
        self.res = [8 * 2 ** (k + 1) for k in range(self.n_up)]
        self.sc = [skip_ch[s] for s in self.res]
        self.skips = nn.ModuleList([nn.Linear(hidden, c * s * s) for c, s in zip(self.sc, self.res)])
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(chans[k] + self.sc[k], chans[k + 1], 3, padding=1, padding_mode="reflect"),
            nn.GELU(), nn.Dropout2d(dec_dropout)) for k in range(self.n_up)])
        self.head = nn.Conv2d(chans[self.n_up], out_ch, 1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        h = self.encoder(x)
        z = self.start(h).view(-1, 64, 8, 8)
        for k in range(self.n_up):
            z = self.up(z)
            skip = self.skips[k](h).view(-1, self.sc[k], self.res[k], self.res[k])
            z = self.blocks[k](torch.cat([z, skip], dim=1))
        return self.head(z).flatten(1)