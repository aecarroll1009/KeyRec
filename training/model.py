"""File 3 of the acoustic-keystroke reproduction pipeline.

Defines two classifiers over a single-channel 64x64 log-mel image.
build_model(kind, num_classes) returns an nn.Module taking input (B, 1, 64, 64).
torch is imported on first use, so importing this module alone does not load it.
"""

import functools

GRID = 8            # CoAtNet conv trunk must produce an 8x8 token grid (64 -> 8)
DROPOUT = 0.3
EMBED_DIM = 128     # transformer / final feature width
N_HEADS = 4
N_TRANSFORMER = 2
MBCONV_EXPAND = 4


# ----------------------------------------------------------------------------
# Class definitions, built on first use
# ----------------------------------------------------------------------------
def _make_small_cnn():
    """Define the SmallCNN class.

    Returns:
        The SmallCNN nn.Module subclass.
    """
    from torch import nn

    def conv_block(cin, cout):
        """Build a conv-bn-relu-maxpool block that halves the spatial size.

        Args:
            cin: Input channels.
            cout: Output channels.

        Returns:
            An nn.Sequential block.
        """
        return nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    class SmallCNN(nn.Module):
        """Three conv blocks (1->32->64->128, 64->8 spatial), global average pool, dropout, and a linear head."""

        def __init__(self, num_classes):
            """Create the layers.

            Args:
                num_classes: Number of output classes.
            """
            super().__init__()
            self.features = nn.Sequential(
                conv_block(1, 32),
                conv_block(32, 64),
                conv_block(64, 128),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.drop = nn.Dropout(DROPOUT)
            self.head = nn.Linear(128, num_classes)

        def forward(self, x):
            """Classify a batch of images.

            Args:
                x: (B, 1, H, W) input tensor.

            Returns:
                (B, num_classes) logits.
            """
            x = self.pool(self.features(x)).flatten(1)
            return self.head(self.drop(x))

    return SmallCNN


def _make_squeeze_excite():
    """Define the SqueezeExcite class.

    Returns:
        The SqueezeExcite nn.Module subclass.
    """
    import torch
    from torch import nn

    class SqueezeExcite(nn.Module):
        """Channel attention that scales each channel by a sigmoid gate computed from its global mean."""

        def __init__(self, channels, reduction=4):
            """Create the two 1x1 gating convolutions.

            Args:
                channels: Number of input and output channels.
                reduction: Ratio of channels to the hidden gate width.
            """
            super().__init__()
            hidden = max(1, channels // reduction)
            self.fc1 = nn.Conv2d(channels, hidden, 1)
            self.fc2 = nn.Conv2d(hidden, channels, 1)

        def forward(self, x):
            """Gate each channel of x.

            Args:
                x: (B, C, H, W) tensor.

            Returns:
                Tensor the same shape as x.
            """
            s = x.mean(dim=(2, 3), keepdim=True)
            s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
            return x * s

    return SqueezeExcite


def _make_mbconv(squeeze_excite):
    """Define the MBConv class.

    Args:
        squeeze_excite: The SqueezeExcite class from _make_squeeze_excite.

    Returns:
        The MBConv nn.Module subclass.
    """
    from torch import nn

    class MBConv(nn.Module):
        """Inverted-residual block (1x1 expand, depthwise 3x3, SE, 1x1 project), residual only when shapes match."""

        def __init__(self, cin, cout, stride, expand=MBCONV_EXPAND):
            """Create the expand, depthwise, SE, and project stages.

            Args:
                cin: Input channels.
                cout: Output channels.
                stride: Depthwise convolution stride.
                expand: Channel expansion ratio for the hidden stages.
            """
            super().__init__()
            mid = cin * expand
            self.use_res = stride == 1 and cin == cout

            self.expand = nn.Sequential(
                nn.Conv2d(cin, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
            )
            self.dw = nn.Sequential(
                nn.Conv2d(mid, mid, 3, stride=stride, padding=1, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
            )
            self.se = squeeze_excite(mid)
            self.project = nn.Sequential(
                nn.Conv2d(mid, cout, 1, bias=False),
                nn.BatchNorm2d(cout),
            )

        def forward(self, x):
            """Apply the block.

            Args:
                x: (B, cin, H, W) tensor.

            Returns:
                (B, cout, H / stride, W / stride) tensor.
            """
            out = self.project(self.se(self.dw(self.expand(x))))
            return out + x if self.use_res else out

    return MBConv


def _make_transformer_block():
    """Define the TransformerBlock class.

    Returns:
        The TransformerBlock nn.Module subclass.
    """
    from torch import nn

    class TransformerBlock(nn.Module):
        """Pre-norm residual transformer block: self-attention followed by an MLP."""

        def __init__(self, dim, n_heads, mlp_ratio=2):
            """Create the attention and MLP sublayers.

            Args:
                dim: Token width.
                n_heads: Number of attention heads.
                mlp_ratio: MLP hidden width as a multiple of dim.
            """
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, dim * mlp_ratio),
                nn.GELU(),
                nn.Linear(dim * mlp_ratio, dim),
            )

        def forward(self, x):
            """Apply the block.

            Args:
                x: (B, tokens, dim) tensor.

            Returns:
                Tensor the same shape as x.
            """
            h = self.norm1(x)
            attn, _ = self.attn(h, h, h, need_weights=False)
            x = x + attn
            return x + self.mlp(self.norm2(x))

    return TransformerBlock


def _make_coatnet(mbconv, transformer_block):
    """Define the CoAtNet class.

    Args:
        mbconv: The MBConv class from _make_mbconv.
        transformer_block: The TransformerBlock class from _make_transformer_block.

    Returns:
        The CoAtNet nn.Module subclass.
    """
    import torch
    from torch import nn

    class CoAtNet(nn.Module):
        """Conv stem and two MBConv blocks reduce 64x64 to an 8x8 grid of 128-wide tokens for two transformer blocks.

        Spatial trace on a 64x64 input:
            stem  (stride 2): 64 -> 32,  channels 1  -> 32
            MBConv(stride 2): 32 -> 16,  channels 32 -> 64
            MBConv(stride 2): 16 -> 8,   channels 64 -> 128
        The 64 tokens get a learned positional embedding, pass through the
        transformer, and are mean-pooled into a linear head.
        """

        def __init__(self, num_classes):
            """Create the conv trunk, positional embedding, transformer, and head.

            Args:
                num_classes: Number of output classes.
            """
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
            )
            self.mbconv1 = mbconv(32, 64, stride=2)
            self.mbconv2 = mbconv(64, 128, stride=2)

            self.pos_embed = nn.Parameter(torch.zeros(1, GRID * GRID, EMBED_DIM))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

            self.blocks = nn.ModuleList(
                [transformer_block(EMBED_DIM, N_HEADS) for _ in range(N_TRANSFORMER)]
            )
            self.norm = nn.LayerNorm(EMBED_DIM)
            self.head = nn.Linear(EMBED_DIM, num_classes)

        def forward(self, x):
            """Classify a batch of images.

            Args:
                x: (B, 1, 64, 64) input tensor.

            Returns:
                (B, num_classes) logits.

            Raises:
                AssertionError: If the conv trunk does not produce an 8x8
                    grid of EMBED_DIM channels.
            """
            x = self.mbconv2(self.mbconv1(self.stem(x)))

            _, c, h, w = x.shape
            assert h == GRID and w == GRID, (
                f"CoAtNet expects a {GRID}x{GRID} grid before the transformer "
                f"(got {h}x{w}); input must be (B, 1, 64, 64)"
            )
            assert c == EMBED_DIM, f"expected {EMBED_DIM} channels, got {c}"

            tokens = x.flatten(2).transpose(1, 2) + self.pos_embed
            for blk in self.blocks:
                tokens = blk(tokens)
            return self.head(self.norm(tokens).mean(dim=1))

    return CoAtNet


@functools.cache
def _get_classes():
    """Define the model classes once and map each model kind to its class.

    Returns:
        Dict mapping "cnn" and "coatnet" to their nn.Module subclasses.
    """
    mbconv = _make_mbconv(_make_squeeze_excite())
    return {
        "cnn": _make_small_cnn(),
        "coatnet": _make_coatnet(mbconv, _make_transformer_block()),
    }


# ----------------------------------------------------------------------------
# Public interface
# ----------------------------------------------------------------------------
def build_model(kind, num_classes):
    """Construct a classifier of the given kind.

    Args:
        kind: Model kind, "cnn" or "coatnet", case-insensitive.
        num_classes: Number of output classes.

    Returns:
        An nn.Module accepting input of shape (B, 1, 64, 64).

    Raises:
        ValueError: If kind is not a known model kind.
    """
    classes = _get_classes()
    key = kind.lower()
    if key not in classes:
        raise ValueError(f"unknown model kind {kind!r}; choose from {sorted(classes)}")
    return classes[key](num_classes)


def count_parameters(model):
    """Count a model's trainable parameters.

    Args:
        model: An nn.Module.

    Returns:
        The number of parameters with requires_grad set.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch

    for kind in ("cnn", "coatnet"):
        m = build_model(kind, num_classes=37)
        y = m(torch.zeros(2, 1, 64, 64))
        print(f"{kind:8s} out={tuple(y.shape)} params={count_parameters(m):,}")
