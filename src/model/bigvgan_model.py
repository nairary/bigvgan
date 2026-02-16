import math

import torch
from torch import nn


class Snake1d(nn.Module):
    def __init__(self, channels: int, alpha_logscale: bool = True):
        super().__init__()
        self.alpha_logscale = alpha_logscale
        init = torch.zeros(channels) if alpha_logscale else torch.ones(channels)
        self.alpha = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha) if self.alpha_logscale else self.alpha
        alpha = alpha.view(1, -1, 1)
        return x + torch.sin(alpha * x).pow(2) / (alpha + 1e-9)


class AMPBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = (kernel_size * dilation - dilation) // 2
        self.block = nn.Sequential(
            Snake1d(channels),
            nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=padding),
            Snake1d(channels),
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class BigVGANModel(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        upsample_rates: list[int] | tuple[int, ...] = (8, 8, 2, 2),
        upsample_kernel_sizes: list[int] | tuple[int, ...] = (16, 16, 4, 4),
        upsample_initial_channel: int = 512,
        resblock_kernel_sizes: list[int] | tuple[int, ...] = (3, 5, 7),
        resblock_dilation_sizes: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...] = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        ),
    ):
        super().__init__()
        self.conv_pre = nn.Conv1d(n_mels, upsample_initial_channel, kernel_size=7, padding=3)

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        current_channels = upsample_initial_channel
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            next_channels = current_channels // 2
            self.ups.append(
                nn.ConvTranspose1d(
                    current_channels,
                    next_channels,
                    kernel_size=k,
                    stride=u,
                    padding=(k - u) // 2,
                )
            )

            stage_blocks = nn.ModuleList()
            for rb_k, dilations in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                for d in dilations:
                    stage_blocks.append(AMPBlock(next_channels, kernel_size=rb_k, dilation=d))
            self.resblocks.append(stage_blocks)
            current_channels = next_channels

        self.activation_post = Snake1d(current_channels)
        self.conv_post = nn.Conv1d(current_channels, 1, kernel_size=7, padding=3)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            nn.init.kaiming_normal_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, melspec: torch.Tensor, **batch):
        x = self.conv_pre(melspec)

        for up, stage_blocks in zip(self.ups, self.resblocks):
            x = up(x)
            block_sum = 0.0
            for block in stage_blocks:
                block_sum = block_sum + block(x)
            x = block_sum / len(stage_blocks)

        x = self.activation_post(x)
        waveform_hat = torch.tanh(self.conv_post(x))
        return {"waveform_hat": waveform_hat}

    def __str__(self):
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"
        return result_info
