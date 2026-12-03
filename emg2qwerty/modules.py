# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)
        self.out_features = num_features

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        # ``lengths`` is accepted (and ignored) so all encoders share one interface.
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


# ---------------------------------------------------------------------------
# Encoders added for the architecture comparison. All take (T, N, num_features)
# plus optional per-sequence lengths (N,), and expose ``out_features``.
# ---------------------------------------------------------------------------


class RNNEncoder(nn.Module):
    """Stacked RNN / LSTM / GRU encoder (optionally bidirectional).

    Unlike the TDS encoder's ~1 s receptive field, a recurrent encoder can in
    principle integrate context over the whole sequence. Padded batch entries
    are packed so the backward direction of a bidirectional RNN never reads
    padding.

    Args:
        num_features (int): Input feature size.
        hidden_size (int): Hidden size per direction.
        num_layers (int): Number of stacked recurrent layers.
        rnn_type (str): One of "rnn", "gru", "lstm".
        bidirectional (bool): Bidirectional (offline) vs. unidirectional (causal,
            streaming-compatible) recurrence.
        dropout (float): Dropout between recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        rnn_type: str = "gru",
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[rnn_type]
        self.rnn = rnn_cls(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.out_features = hidden_size * (2 if bidirectional else 1)
        self.layer_norm = nn.LayerNorm(self.out_features)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = inputs.shape[0]
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                inputs, lengths.cpu(), enforce_sorted=False
            )
            out, _ = self.rnn(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, total_length=T)
        else:
            out, _ = self.rnn(inputs)
        return self.layer_norm(out)  # (T, N, out_features)


class TDSRNNEncoder(nn.Module):
    """CNN+RNN hybrid: TDS convolution blocks extract local (~sub-second)
    features, then an RNN models longer-range dependencies on top.

    Args:
        num_features (int): Input feature size.
        block_channels (list): Channels per TDS conv block (fewer blocks than
            the baseline, since the RNN supplies long-range context).
        kernel_width (int): Temporal kernel size of the TDS convolutions.
        **rnn_kwargs: Passed to `RNNEncoder`.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24),
        kernel_width: int = 32,
        **rnn_kwargs,
    ) -> None:
        super().__init__()
        self.tds = TDSConvEncoder(num_features, block_channels, kernel_width)
        self.rnn = RNNEncoder(num_features, **rnn_kwargs)
        self.out_features = self.rnn.out_features

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        T_in = inputs.shape[0]
        x = self.tds(inputs)  # valid convs shrink T
        if lengths is not None:
            lengths = lengths - (T_in - x.shape[0])
        return self.rnn(x, lengths)


class TransformerEncoder(nn.Module):
    """Transformer encoder with a convolutional (relative) positional embedding.

    A depthwise convolution supplies position information (as in wav2vec 2.0)
    instead of absolute sinusoidal encodings, so the model is not tied to the
    ~5 s training window length. At test time the codebase feeds entire
    sessions (~10^5 frames), where full self-attention is infeasible; such
    long inputs are processed in overlapping chunks (``max_chunk`` frames with
    ``chunk_context`` frames of left/right context), keeping each chunk's
    centre.

    With ``causal=True`` every frame attends only to itself and earlier frames
    (upper-triangular attention mask, as in a GPT decoder), the positional
    convolution is left-padded so it cannot see the future, and long inputs
    are chunked with left context only. This gives a streaming-compatible
    model whose context is *bounded* (at most ``max_chunk`` frames), in
    contrast to a causal RNN whose state integrates the entire past.

    Args:
        num_features (int): Input feature size.
        d_model (int): Transformer width.
        nhead (int): Attention heads.
        num_layers (int): Transformer layers.
        dim_feedforward (int): Feed-forward hidden size.
        dropout (float): Dropout.
        pos_conv_kernel (int): Kernel of the depthwise positional convolution.
        max_chunk (int): Longest sequence processed in a single pass.
        chunk_context (int): Context frames on each side of a chunk (left side
            only when causal).
        causal (bool): Restrict attention and positional conv to the past.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        pos_conv_kernel: int = 31,
        max_chunk: int = 1000,
        chunk_context: int = 250,
        causal: bool = False,
    ) -> None:
        super().__init__()
        assert max_chunk > 2 * chunk_context
        self.max_chunk = max_chunk
        self.chunk_context = chunk_context
        self.causal = causal
        self.pos_conv_kernel = pos_conv_kernel

        self.in_proj = nn.Linear(num_features, d_model)
        self.pos_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=pos_conv_kernel,
            # Causal: no built-in padding; left-pad by (kernel - 1) in _encode.
            padding=0 if causal else pos_conv_kernel // 2,
            groups=d_model,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_features = d_model

    def _encode(
        self, x: torch.Tensor, pad_mask: torch.Tensor | None
    ) -> torch.Tensor:
        x = self.in_proj(x)  # (T, N, d_model)
        T = x.shape[0]
        pos_in = x.permute(1, 2, 0)  # (N, d_model, T)
        attn_mask = None
        if self.causal:
            pos_in = nn.functional.pad(pos_in, (self.pos_conv_kernel - 1, 0))
            # True above the diagonal = "may not attend" (future frames).
            attn_mask = torch.triu(
                torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1
            )
        pos = self.pos_conv(pos_in).permute(2, 0, 1)
        x = x + nn.functional.gelu(pos)
        x = self.layers(x, mask=attn_mask, src_key_padding_mask=pad_mask)
        return self.norm(x)

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        T = inputs.shape[0]
        if T <= self.max_chunk:
            pad_mask = None
            if lengths is not None:
                steps = torch.arange(T, device=inputs.device)
                pad_mask = steps[None, :] >= lengths.to(inputs.device)[:, None]
            return self._encode(inputs, pad_mask)

        # Chunked processing for long (full-session) inputs. Used at test time
        # with batch size 1, so no padding mask is needed.
        ctx = self.chunk_context
        right_ctx = 0 if self.causal else ctx  # causal: never look ahead
        step = self.max_chunk - ctx - right_ctx
        outputs = []
        for start in range(0, T, step):
            lo = max(0, start - ctx)
            hi = min(T, start + step + right_ctx)
            out = self._encode(inputs[lo:hi], None)
            keep = min(step, T - start)
            outputs.append(out[start - lo : start - lo + keep])
        return torch.cat(outputs, dim=0)
