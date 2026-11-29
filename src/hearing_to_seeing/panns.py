"""PANNs Cnn14_DecisionLevelMax (AudioSet, 527 classes), for inference only.

Ported from panns_inference 0.1.1 (models.py, pytorch_utils.py) and
torchlibrosa (stft.py), both MIT, Qiuqiang Kong: the layers keep their names
so the published checkpoint loads as is. The STFT kernels and the mel filter
bank are stored in the checkpoint, so neither librosa nor torchlibrosa is
needed; training-only parts (SpecAugment, mixup, dropout) are left out.
"""

import torch
import torch.nn.functional as F
from torch import nn

SAMPLE_RATE = 32000
N_FFT = 1024
HOP = 320  # 100 frames a second
MEL_BINS = 64
CLASSES = 527
# The CNN pools time by this much; its output is repeated back to every frame.
RATIO = 32


class _STFT(nn.Module):
    def __init__(self):
        super().__init__()
        bins = N_FFT // 2 + 1
        self.conv_real = nn.Conv1d(1, bins, N_FFT, stride=HOP, bias=False)
        self.conv_imag = nn.Conv1d(1, bins, N_FFT, stride=HOP, bias=False)


class _Spectrogram(nn.Module):
    def __init__(self):
        super().__init__()
        self.stft = _STFT()

    def forward(self, x):
        """(batch, samples) → power (batch, 1, frames, bins)."""
        x = F.pad(x[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        real = self.stft.conv_real(x)[:, None].transpose(2, 3)
        imag = self.stft.conv_imag(x)[:, None].transpose(2, 3)
        return real ** 2 + imag ** 2


class _LogMel(nn.Module):
    def __init__(self):
        super().__init__()
        self.melW = nn.Parameter(torch.zeros(N_FFT // 2 + 1, MEL_BINS), requires_grad=False)

    def forward(self, x):
        return 10.0 * torch.log10(torch.clamp(torch.matmul(x, self.melW), min=1e-10))


class _ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, pool_size):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class Cnn14DecisionLevelMax(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = _Spectrogram()
        self.logmel_extractor = _LogMel()
        self.bn0 = nn.BatchNorm2d(MEL_BINS)
        channels = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", _ConvBlock(channels[i], channels[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, CLASSES)

    def forward(self, audio):
        """(batch, samples) at SAMPLE_RATE → frame scores (batch, frames, CLASSES)."""
        x = self.logmel_extractor(self.spectrogram_extractor(audio))  # (b, 1, frames, mels)
        frames = x.shape[2]
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i + 1}")(x, (2, 2) if i < 5 else (1, 1))
        x = torch.mean(x, dim=3)
        x = F.max_pool1d(x, 3, stride=1, padding=1) + F.avg_pool1d(x, 3, stride=1, padding=1)
        x = F.relu_(self.fc1(x.transpose(1, 2)))
        segments = torch.sigmoid(self.fc_audioset(x))  # (b, frames / RATIO, CLASSES)
        out = segments.repeat_interleave(RATIO, dim=1)
        # The last segment's score carries on to the frames the pooling dropped.
        return torch.cat([out, out[:, -1:].expand(-1, frames - out.shape[1], -1)], dim=1)


def load(checkpoint_path: str) -> Cnn14DecisionLevelMax:
    model = Cnn14DecisionLevelMax()
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state)
    return model.eval()
