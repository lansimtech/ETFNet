# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import numpy as np

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock
from .spatial_transformer import CEM1
from ultralytics.utils.torch_utils import fuse_conv_and_bn

__all__ = ('DFL', 'HGBlock', 'HGStem', 'SPP', 'SPPF', 'C1', 'C2', 'C3', 'C2f', 'C3x', 'C3TR', 'C3Ghost', 'C2fCIB', 'SCDown', 'PSA', 'C3k2', 'CAFEM', 'C2PSA',
           'GhostBottleneck', 'Bottleneck', 'BottleneckCSP', 'Proto', 'RepC3', 'ResNetLayer', 'IN', 'Multiin', 'MF', 'Add', 'Add2', 'A2C2f', 'TGF')


class SE_Block(nn.Module):
    def __init__(self, ch_in, reduction=16):
        super(SE_Block, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(ch_in, ch_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(ch_in // reduction, ch_in, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class MF(nn.Module):
    def __init__(self, c1, c2, reduction=16):
        super(MF, self).__init__()
        self.mask_map_r = nn.Conv2d(c1//2, 1, 1, 1, 0, bias=True)
        self.mask_map_i = nn.Conv2d(c1//2, 1, 1, 1, 0, bias=True)
        self.softmax = nn.Softmax(-1)
        self.bottleneck1 = nn.Conv2d(c1//2, c2//2, 3, 1, 1, bias=False)
        self.bottleneck2 = nn.Conv2d(c1//2, c2//2, 3, 1, 1, bias=False)
        self.se = SE_Block(c2, reduction)

    def forward(self, x):
        x_left_ori,x_right_ori = x[:, :3, :, :], x[:, 3:, :, :]
        x_left = x_left_ori * 0.5
        x_right = x_right_ori * 0.5

        x_mask_left = torch.mul(self.mask_map_r(x_left), x_left)
        x_mask_right = torch.mul(self.mask_map_i(x_right), x_right)

        out_IR = self.bottleneck1(x_mask_right + x_right_ori)
        out_RGB = self.bottleneck2(x_mask_left + x_left_ori)  # RGB
        out = self.se(torch.cat([out_RGB, out_IR], 1))

        return out

class IN(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x

class Multiin(nn.Module):  # stereo attention block
    def __init__(self, out=1):
        super().__init__()
        self.out = out

    def forward(self, x):
        x1, x2 = x[:, :3, :, :], x[:, 3:, :, :]
        if self.out == 1:
            x = x1
        else:
            x = x2
        return x
class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))

class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck with 2 convolutions module with arguments ch_in, ch_out, number, shortcut,
        groups, expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))

class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth wise separable convolutional block in RepVGG architecture."""

    def __init__(self, ed) -> None:
        """
        Initialize RepVGGDW module.

        Args:
            ed (int): Input and output channels.
        """
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Perform a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        """
        Perform a forward pass of the RepVGGDW block without fusing the convolutions.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """
        Fuse the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1

class CIB(nn.Module):
    """
    Conditional Identity Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """
        Initialize the CIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            e (float): Expansion ratio.
            lk (bool): Whether to use RepVGGDW.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):
        """
        Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """
    C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use local key connection. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """
        Initialize C2fCIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of CIB modules.
            shortcut (bool): Whether to use shortcut connection.
            lk (bool): Whether to use local key connection.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))

class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """
        Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """
        Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))

class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        """
        Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """
        Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        """
        Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """
    PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1, c2, e=0.5):
        """
        Initialize PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        """
        Execute forward pass in PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """
    C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """
        Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """
        Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))
    
# Lan- cai tien C2PSA

# ---------------------------------------------------------------------
# DropPath (stochastic depth)
# ---------------------------------------------------------------------
class DropPath1(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep)
        return x * rand / keep

class ConvFFN1(nn.Module):
    def __init__(self, c, expand=2.0, drop_path=0.0, act=nn.SiLU):
        super().__init__()
        hidden = int(c * expand)
        self.pw1 = Conv(c, hidden, 1, 1)
        self.dw  = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False)
        self.bn  = nn.BatchNorm2d(hidden)
        self.act = act(inplace=True)
        self.pw2 = Conv(hidden, c, 1, 1, act=False)
        self.drop_path = DropPath(drop_path)
    def forward(self, x):
        idn = x
        x = self.pw1(x)
        x = self.act(self.bn(self.dw(x)))
        x = self.pw2(x)
        return idn + self.drop_path(x)

# ==========================
# AttentionMS+ : cross-scale (×2, ×4) + local, gating động cực nhẹ
# ==========================
class AttentionMS1(nn.Module):
    def __init__(self, dim, num_heads=8, attn_ratio=0.5, use_local_dilated=True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.key_dim   = int(self.head_dim * attn_ratio)
        self.scale     = self.key_dim ** -0.5

        # Q,K,V
        self.q_proj = Conv(dim, num_heads * self.key_dim, 1, act=False)
        self.k_proj = Conv(dim, num_heads * self.key_dim, 1, act=False)
        self.v_proj = Conv(dim, num_heads * self.head_dim, 1, act=False)

        # Local detail: DWConv3x3 + (tuỳ chọn) DWConv3x3 dilated d=2, p=2
        self.local_dw3 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.local_bn3 = nn.BatchNorm2d(dim)
        self.use_local_dilated = use_local_dilated
        if use_local_dilated:
            self.local_dw3_d2 = nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False)
            self.local_bn3_d2 = nn.BatchNorm2d(dim)
        self.local_pw = Conv(dim, dim, 1, 1)

        # Positional (DWConv 3x3)
        self.pe = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)

        # Gating động theo ảnh cho out2, out4: GAP(x) -> MLP nhỏ -> 2 weights
        self.beta = nn.Parameter(torch.tensor([0.0, -0.5]))  # bias học được (khởi tạo nghiêng về ×2)
        self.gate_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # [B,C,1,1]
            nn.Flatten(1),                      # [B,C]
            nn.Linear(dim, 32, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(32, 2, bias=True)         # [B,2] ~ (w2, w4)
        )

        self.proj = Conv(dim, dim, 1, act=False)

    def _shape(self, x, B, H, W, Ckv):
        return x.view(B, self.num_heads, Ckv, H * W)

    def _attend_to_scale(self, q, k, v, Hq, Wq):
        attn = (q.transpose(-2, -1) @ k) * self.scale            # [B,h,Nq,Nk]
        attn = attn.softmax(dim=-1)
        out  = (v @ attn.transpose(-2, -1))                      # [B,h,dv,Nq]
        out  = out.view(q.shape[0], self.num_heads, v.shape[2], Hq, Wq)
        return out.flatten(1, 2)                                  # [B,C,Hq,Wq]

    def forward(self, x):
        B, C, H, W = x.shape

        # Q full-res
        q = self._shape(self.q_proj(x), B, H, W, self.key_dim)

        # K,V @ ×2
        x2 = F.avg_pool2d(x, 2, 2)
        k2 = self._shape(self.k_proj(x2), B, x2.shape[2], x2.shape[3], self.key_dim)
        v2 = self._shape(self.v_proj(x2), B, x2.shape[2], x2.shape[3], self.head_dim)
        out2 = self._attend_to_scale(q, k2, v2, H, W)

        # K,V @ ×4
        x4 = F.avg_pool2d(x2, 2, 2)
        k4 = self._shape(self.k_proj(x4), B, x4.shape[2], x4.shape[3], self.key_dim)
        v4 = self._shape(self.v_proj(x4), B, x4.shape[2], x4.shape[3], self.head_dim)
        out4 = self._attend_to_scale(q, k4, v4, H, W)

        # Local detail
        loc = self.local_bn3(self.local_dw3(x))
        if self.use_local_dilated:
            loc = loc + self.local_bn3_d2(self.local_dw3_d2(x))
        loc = F.silu(loc, inplace=True)
        loc = self.local_pw(loc)

        # Positional bias
        pos = self.pe(x)

        # Gating động: w = sigmoid(MLP(x) + beta)
        w2w4 = torch.sigmoid(self.gate_mlp(x) + self.beta)       # [B,2] in [0,1]
        w2 = w2w4[:, 0].view(B, 1, 1, 1)
        w4 = w2w4[:, 1].view(B, 1, 1, 1)

        y = loc + w2 * out2 + w4 * out4 + pos
        return self.proj(y)

class PSABlock1(nn.Module):
    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True, drop_path=0.0):
        super().__init__()
        self.add  = shortcut
        self.attn = AttentionMS(c, num_heads=num_heads, attn_ratio=attn_ratio, use_local_dilated=True)
        self.ffn  = ConvFFN(c, expand=2.0, drop_path=drop_path)
    def forward(self, x):
        if self.add:
            x = x + self.attn(x)
            x = x + self.ffn(x)
        else:
            x = self.ffn(self.attn(x))
        return x

class PSA1(nn.Module):
    def __init__(self, c1, c2, e=0.5, drop_path=0.0):
        super().__init__()
        assert c1 == c2
        self.c   = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        heads = max(1, self.c // 64)
        self.attn = PSABlock(self.c, attn_ratio=0.5, num_heads=heads, drop_path=drop_path)
        self.ffn  = ConvFFN(self.c, expand=2.0, drop_path=drop_path)
    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))

class C2PSA1(nn.Module):
    def __init__(self, c1, c2, n=1, e=0.5, drop_path=0.0):
        super().__init__()
        assert c1 == c2
        self.c   = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        dplist = [0.0] if n <= 1 else [drop_path * i / (n - 1) for i in range(n)]
        heads = max(1, self.c // 64)
        self.m = nn.Sequential(*(
            PSABlock(self.c, attn_ratio=0.5, num_heads=heads, drop_path=dplist[i])
            for i in range(n)
        ))
    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))

# ==========================

class SCDown(nn.Module):
    """
    SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1, c2, k, s):
        """
        Initialize SCDown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        """
        Apply convolution and downsampling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Downsampled output tensor.
        """
        return self.cv2(self.cv1(x))
class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))

class AAttn(nn.Module):
    """
    Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim, num_heads, area=1):
        """
        Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided, default is 1.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x):
        """
        Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, C, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """
    Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        """
        Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        """
        Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """
    Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(self, c1, c2, n=1, a2=True, area=1, residual=False, mlp_ratio=2.0, e=0.5, g=1, shortcut=True):
        """
        Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x):
        """
        Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, len(self.gamma), 1, 1) * y
        return y

class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False))  # pw-linear
        self.shortcut = nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1,
                                                                            act=False)) if s == 2 else nn.Identity()

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1, c2, s=1, e=4):
        """Initialize convolution with given parameters."""
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x):
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1, c2, s=1, is_first=False, n=1, e=4):
        """Initializes the ResNetLayer given arguments."""
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(Conv(c1, c2, k=7, s=2, p=3, act=True),
                                       nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x):
        """Forward pass through the ResNet layer."""
        return self.layer(x)
    
class Add(nn.Module):
    #  Add two tensors
    def __init__(self, arg):
        super(Add, self).__init__()
        self.arg = arg

    def forward(self, x):
        final = torch.add(x[0], x[1])
        return final
    
class Add2(nn.Module):
    #  x + transformer[0] or x + transformer[1]
    def __init__(self, c1, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        if self.index == 0:
            # final = torch.add(x[0], x[1][0])
            # final1 = torch.add(x[0], x[1][1])
            # final2 = torch.add(final, final1)
            # map_rgb = torch.unsqueeze(torch.mean(final2, 1), 1)
            # score2 = F.interpolate(map_rgb, size=(40, 40), mode="bilinear", align_corners=True)
            # score2 = np.squeeze(torch.sigmoid(score2).cpu().data.numpy())
            # depth = (score2 - score2.min()) / (score2.max() - score2.min())
            # feature_img = cv2.applyColorMap(np.uint8(255 * depth), cv2.COLORMAP_JET)
            # plt.imshow(feature_img)
            # plt.show()
            # plt.savefig("29.png")
            return torch.add(x[0], x[1][0])
        elif self.index == 1:
            #print("x[0].shape:", x[0].shape)
            #print("x[1][1].shape:", x[1][1].shape)
            x1 = list(x[1])

            # Resize x1[1] về cùng spatial size với x[0] nếu cần
            if x[0].shape[2:] != x1[1].shape[2:]:
                x1[1] = F.interpolate(x1[1], size=x[0].shape[2:], mode='bilinear', align_corners=False)

            # Cộng sau khi đã khớp shape
            out = x[0] + x1[1]  # hoặc torch.add(x[0], x1[1]) cũng được
            #out = torch.add(x[0], x[1][1])
            # map_rgb = torch.unsqueeze(torch.mean(out, 1), 1)
            # score2 = F.interpolate(map_rgb, size=(40, 40), mode="bilinear", align_corners=True)
            # score2 = np.squeeze(torch.sigmoid(score2).cpu().data.numpy())
            # depth = (score2 - score2.min()) / (score2.max() - score2.min())
            # feature_img = cv2.applyColorMap(np.uint8(255 * depth), cv2.COLORMAP_JET)
            # plt.imshow(feature_img)
            # plt.show()
            # plt.savefig("30.png")
            return out

        # return torch.add(x[0], x[1])
# TGF cai tien (Ket hop FRM)
class ECAAttention(nn.Module):
    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)                                 # (B,C,1,1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))       # (B,1,C)
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)  # (B,C,1,1)
        return x * y.expand_as(x)

# ---------- MHSA + SRA (KV) ----------
class SelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, Ha: int, Wa: int, sr_ratio: int = 1,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.C = d_model
        self.Ha, self.Wa = Ha, Wa
        self.num_heads = num_heads
        self.dk = d_model // num_heads
        self.scale = self.dk ** -0.5
        self.sr = max(1, int(sr_ratio))

        self.q_proj  = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=True)

        if self.sr > 1:
            self.sr_conv = nn.Conv2d(d_model, d_model, kernel_size=self.sr, stride=self.sr, padding=0, bias=False)
            self.sr_bn   = nn.BatchNorm2d(d_model)
        else:
            self.sr_conv = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj      = nn.Linear(d_model, d_model, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def _tokens_to_map(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C), N = 2*Ha*Wa -> (B, C, 2Ha, Wa)
        B, N, C = x.shape
        assert N == 2 * self.Ha * self.Wa
        return x.view(B, 2 * self.Ha, self.Wa, C).permute(0, 3, 1, 2).contiguous()

    def _map_to_tokens(self, x_map: torch.Tensor) -> torch.Tensor:
        # (B, C, Hs, Ws) -> (B, Ns, C)
        B, C, Hs, Ws = x_map.shape
        return x_map.permute(0, 2, 3, 1).reshape(B, Hs * Ws, C).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q_proj(x)  # (B,N,C)

        if self.sr_conv is not None:
            x_map = self._tokens_to_map(x)               # (B,C,2Ha,Wa)
            x_sr  = self.sr_bn(self.sr_conv(x_map))      # (B,C,2Ha/s,Wa/s)
            kv_in = self._map_to_tokens(x_sr)            # (B,Ns,C)
        else:
            kv_in = x                                    # (B,N,C)

        kv = self.kv_proj(kv_in)
        k, v = kv.chunk(2, dim=-1)  # (B,Ns,C)

        def split_heads(t):
            B_, Nt, Ct = t.shape
            return t.view(B_, Nt, self.num_heads, self.dk).permute(0, 2, 1, 3).contiguous()

        q = split_heads(q)  # (B,h,N, dk)
        k = split_heads(k)  # (B,h,Ns,dk)
        v = split_heads(v)  # (B,h,Ns,dk)

        attn = (q @ k.transpose(-2, -1)) * self.scale     # (B,h,N,Ns)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out  = attn @ v                                   # (B,h,N,dk)

        out = out.transpose(1, 2).reshape(B, N, C)        # (B,N,C)
        out = self.proj_drop(self.proj(out))
        return out

# ---------- DW-MLP ----------
class DW_MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, Ha: int, Wa: int, drop: float = 0.0):
        super().__init__()
        self.Ha, self.Wa = Ha, Wa
        self.conv1 = nn.Conv2d(in_features, hidden_features, 1, bias=True)
        self.dw    = nn.Conv2d(hidden_features, hidden_features, 3, padding=1, groups=hidden_features, bias=True)
        self.act   = nn.GELU()
        self.conv2 = nn.Conv2d(hidden_features, in_features, 1, bias=True)
        self.drop  = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        assert N == 2 * self.Ha * self.Wa
        x = x.permute(0, 2, 1).reshape(B, C, 2 * self.Ha, self.Wa)
        x = self.act(self.dw(self.conv1(x)))
        x = self.conv2(x)
        x = x.flatten(2).transpose(1, 2)
        return self.drop(x)

# ---------- Transformer Block ----------
class myTransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, Ha: int, Wa: int,
                 block_exp: int = 2, attn_drop: float = 0.0, resid_drop: float = 0.0, sr_ratio: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = SelfAttention(d_model, num_heads, Ha, Wa, sr_ratio, attn_drop, resid_drop)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp   = DW_MLP(d_model, block_exp * d_model, Ha, Wa, drop=resid_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# ---------- Cross-Modal Gating (FRM-like, anchor resolution) ----------
class CrossModalGating(nn.Module):
    def __init__(self, dim: int, reduction: int = 4, lambda_c: float = 0.3, lambda_s: float = 0.3):
        super().__init__()
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        mid = max(1, dim // reduction)

        # Channel weights: MLP trên vector pooled (avg + max) của concat [rgb, ir]
        self.ch_mlp = nn.Sequential(
            nn.Linear(dim * 4, dim), nn.ReLU(inplace=True),
            nn.Linear(dim, dim * 2), nn.Sigmoid()
        )
        # Spatial weights: 1x1 -> mid -> 1x1 -> 2 channels (sigmoid)
        self.sp_mlp = nn.Sequential(
            nn.Conv2d(dim * 2, mid, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 2, 1, bias=True), nn.Sigmoid()
        )

    def forward(self, xr: torch.Tensor, xi: torch.Tensor):
        # xr, xi: (B, C, Ha, Wa)
        B, C, Ha, Wa = xr.shape
        x_cat = torch.cat([xr, xi], dim=1)      # (B, 2C, Ha, Wa)

        # Channel weights
        avg = torch.mean(x_cat, dim=[2, 3])     # (B, 2C)
        maxp = F.adaptive_max_pool2d(x_cat, 1).view(B, 2 * C)  # (B, 2C)
        ch = self.ch_mlp(torch.cat([avg, maxp], dim=1))        # (B, 2C)
        ch = ch.view(B, 2, C, 1, 1)                            # (B,2,C,1,1)
        w_c_rgb = ch[:, 0]; w_c_ir = ch[:, 1]                 # (B,C,1,1) mỗi cái

        # Spatial weights
        sp = self.sp_mlp(x_cat)                                # (B,2,Ha,Wa)
        w_s_rgb = sp[:, 0:1, :, :]                             # (B,1,Ha,Wa)
        w_s_ir  = sp[:, 1:1+1, :, :]

        # Gated residual exchange
        xr_out = xr + self.lambda_c * w_c_ir * xi + self.lambda_s * w_s_ir * xi
        xi_out = xi + self.lambda_c * w_c_rgb * xr + self.lambda_s * w_s_rgb * xr
        return xr_out, xi_out

class TGF(nn.Module):
    def __init__(self, d_model: int, vert_anchors: int, horz_anchors: int, n_layer: int,
                 num_heads: int = 4, block_exp: int = 2, embd_drop: float = 0.0,
                 attn_drop: float = 0.0, resid_drop: float = 0.0, sr_ratio: int = 2,
                 gate_reduction: int = 4, lambda_c: float = 0.3, lambda_s: float = 0.3):
        super().__init__()
        self.C = d_model
        self.Ha, self.Wa = vert_anchors, horz_anchors
        self.N = 2 * self.Ha * self.Wa

        self.pos_emb = nn.Parameter(torch.zeros(1, self.N, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        blocks = []
        for _ in range(n_layer):
            blocks.append(myTransformerBlock(d_model, num_heads, self.Ha, self.Wa,
                                             block_exp=block_exp, attn_drop=attn_drop,
                                             resid_drop=resid_drop, sr_ratio=sr_ratio))
        self.trans_blocks = nn.Sequential(*blocks)
        self.ln_f  = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(embd_drop)
        self.pool  = nn.AdaptiveAvgPool2d((self.Ha, self.Wa))

        # Cross-Modal Gating (FRM-like, nhẹ @ (Ha,Wa))
        self.xgate = CrossModalGating(dim=d_model, reduction=gate_reduction,
                                      lambda_c=lambda_c, lambda_s=lambda_s)

        # ECA trên ghép kênh 2C @ (Ha,Wa)
        self.eca = ECAAttention(d_model * 2)
        # Mapping groups=2 để tách lại 2 modality (giảm 1/2 tham số so với 2 conv độc lập)
        self.map_pair = nn.Conv2d(d_model * 2, d_model * 2, kernel_size=1, groups=2, bias=True)

    def forward(self, x):
        rgb, ir = x  # (B,C,H,W)
        B, C, H, W = rgb.shape
        assert C == self.C

        # 1) Anchor pooling
        rgb_p = self.pool(rgb)   # (B,C,Ha,Wa)
        ir_p  = self.pool(ir)

        # 2) Token hóa
        rgb_tok = rgb_p.flatten(2).transpose(1, 2)  # (B,Ha*Wa,C)
        ir_tok  = ir_p.flatten(2).transpose(1, 2)
        tokens  = torch.cat([rgb_tok, ir_tok], dim=1)  # (B,N,C)

        # 3) Transformer
        t = self.drop(tokens + self.pos_emb)     # (B,N,C)
        t = self.trans_blocks(t)                 # (B,N,C)
        t = self.ln_f(t)

        # 4) Reshape -> 2 map @ (Ha,Wa)
        t = t.view(B, 2, self.Ha * self.Wa, C).permute(0, 1, 3, 2).contiguous()
        rgb_map = t[:, 0].view(B, C, self.Ha, self.Wa)
        ir_map  = t[:, 1].view(B, C, self.Ha, self.Wa)

        # 5) Cross-Modal Gating (FRM-like, nhẹ)
        rgb_map, ir_map = self.xgate(rgb_map, ir_map)

        # 6) ECA + mapping groups=2
        all_map = torch.cat([rgb_map, ir_map], dim=1)  # (B,2C,Ha,Wa)
        all_map = self.eca(all_map)
        all_map = self.map_pair(all_map)               # (B,2C,Ha,Wa)

        rgb_out, ir_out = torch.chunk(all_map, 2, dim=1)  # (B,C,Ha,Wa) x2

        # 7) Upsample về (H,W)
        rgb_out = F.interpolate(rgb_out, size=(H, W), mode='bilinear', align_corners=False)
        ir_out  = F.interpolate(ir_out,  size=(H, W), mode='bilinear', align_corners=False)
        return rgb_out, ir_out
class EMA(nn.Module):
   
    def __init__(self,
                 c1: int,
                 c2: int = None,
                 groups: int = 4,
                 dw_kernel: int = 3,
                 use_shuffle: bool = True,
                 scales: tuple = (1, 2, 4)):
        super().__init__()
        # --- chuẩn hóa kênh & tham số ---
        channels = c2 if c2 is not None else c1
        assert channels > 0, "EMA: channels must be > 0"
        if isinstance(scales, list):  # YAML có thể cho list
            scales = tuple(scales)
        assert len(scales) >= 1, "EMA: scales must have at least one element"
        self.c = channels
        self.g = max(1, int(groups))
        self.gc = channels // self.g
        self.use_shuffle = bool(use_shuffle)
        self.scales = scales

        # --- depthwise conv cho mỗi nhánh scale ---
        p = (dw_kernel - 1) // 2
        self.dw_convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=dw_kernel, padding=p, groups=channels, bias=False)
            for _ in self.scales
        ])
        # fuse len(scales)*C -> C
        self.fuse = nn.Conv2d(channels * len(self.scales), channels, kernel_size=1, bias=False)

        # khối tạo attention HxW (lightweight)
        self.attn_proj1 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.attn_dw    = nn.Conv2d(channels, channels, kernel_size=dw_kernel, padding=p, groups=channels, bias=False)
        self.attn_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.act = nn.Sigmoid()

        # trộn nhóm sau cùng (tùy chọn)
        self.mix = nn.Conv2d(channels, channels, kernel_size=1, groups=self.g, bias=False)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    @staticmethod
    def _channel_shuffle(x, groups: int):
        if groups <= 1:
            return x
        b, c, h, w = x.size()
        x = x.view(b, groups, c // groups, h, w).transpose(1, 2).contiguous()
        return x.view(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        feats = []
        for i, s in enumerate(self.scales):
            xi = x
            if s > 1:
                xi = F.avg_pool2d(xi, kernel_size=s, stride=s, ceil_mode=False)
            xi = self.dw_convs[i](xi)
            if s > 1:
                xi = F.interpolate(xi, size=(h, w), mode='bilinear', align_corners=False)
            feats.append(xi)

        ms = torch.cat(feats, dim=1)   # (B, len(scales)*C, H, W)
        ms = self.fuse(ms)             # (B, C, H, W)

        if self.use_shuffle:
            ms = self._channel_shuffle(ms, self.g)

        attn = self.attn_proj1(ms)
        attn = self.attn_dw(attn)
        attn = self.attn_proj2(attn)
        attn = self.act(attn)

        y = x * attn + x
        y = self.mix(y)
        return y
    
from torch import Tensor

def _make_mult(x, m=8):
    return max(m, int(x + m - 1) // m * m)  # làm tròn lên bội số m

class ConvBNAct(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, p=None, g=1, bias=False, d=1, act='silu'):
        super().__init__()
        if p is None: p = d * (k - 1) // 2
        self.conv = nn.Conv2d(c_in, c_out, k, s, p, groups=g, bias=bias, dilation=d)
        self.bn   = nn.BatchNorm2d(c_out)
        if act == 'relu':   self.act = nn.ReLU(inplace=True)
        elif act == 'lrelu':self.act = nn.LeakyReLU(0.1, inplace=True)
        elif act == 'hswish': self.act = nn.Hardswish()
        else:               self.act = nn.SiLU(inplace=True)
    def forward(self, x): return self.act(self.bn(self.conv(x)))

class DWConv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, d=1, act='silu'):
        super().__init__()
        self.dw = ConvBNAct(c_in, c_in, k=k, s=s, g=c_in, d=d, act=act)
        self.pw = ConvBNAct(c_in, c_out, k=1, s=1, act=act)
    def forward(self, x): return self.pw(self.dw(x))

class MSFEMFastUnit(nn.Module):
    
    def __init__(self, C: int, Cm: int, act='silu'):
        super().__init__()
        # chia đều cho 3 nhánh, làm tròn từng nhánh theo bội số 8
        c_each = max(1, Cm // 3)
        # phân phối dư cho nhánh A
        cA = _make_mult(c_each + (Cm - 3*c_each), 8)
        cB = _make_mult(c_each, 8)
        cC = _make_mult(c_each, 8)
        Cm_eff = cA + cB + cC  # tổng chính xác dùng để fuse

        self.stem = ConvBNAct(C, Cm_eff, k=1, act=act)
        self.a = ConvBNAct(Cm_eff, cA, k=1, act=act)
        self.b = DWConv(Cm_eff, cB, k=3, d=1, act=act)
        self.c = DWConv(Cm_eff, cC, k=5, d=1, act=act)  # nhanh hơn dilation
        self.fuse = ConvBNAct(Cm_eff, C, k=1, act=act)
        self.res  = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        z = self.stem(x)
        m = torch.cat([self.a(z), self.b(z), self.c(z)], dim=1)
        y = self.fuse(m)
        return y + self.res(x)

class CAFEM(nn.Module):
    
    def __init__(self, c1:int, c2:int, n:int=1, c3k:bool=False, e:float=0.5, g:int=1,
                 shortcut:bool=True, act:str='silu'):
        super().__init__()
        self.align = ConvBNAct(c1, c2, k=1, act=act) if c1 != c2 else nn.Identity()
        Cm = _make_mult(int(round(c2 * float(e))), 8)  # ép bội số 8
        blocks = [MSFEMFastUnit(c2, Cm, act=act) for _ in range(max(1, int(n)))]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        x = self.align(x)
        return self.blocks(x)

