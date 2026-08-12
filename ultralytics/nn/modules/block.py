# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

from einops import rearrange

from ..modules.conv import Conv, DWConv
# from ..modules.block import C2f, Bottleneck

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock

__all__ = ('DFL', 'HGBlock', 'HGStem', 'SPP', 'SPPF', 'C1', 'C2', 'C3', 'C2f', 'C3x', 'C3TR', 'C3Ghost',
           'GhostBottleneck', 'Bottleneck', 'BottleneckCSP', 'Proto', 'RepC3', 'ConvNormLayer', 'BasicBlock',
           'LiftingDWT2d', 'BottleNeck', 'Blocks',
           'ResNetBlock', 'ResNetLayer', 'AHFG', 'CAFF', 'FAN',
           'FrequencyDescriptor', 'RouterNetwork', 'FGCCBlock',
           'WeightedFusion', 'ASFF', 'ASFF_3', 'FGF', 'FGCCBlock_fixedab', 'FGCCBlock_haar')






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


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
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

################################### RT-DETR PResnet ###################################
def get_activation(act: str, inpace: bool=True):
    '''get activation
    '''
    act = act.lower()
    
    if act == 'silu':
        m = nn.SiLU()

    elif act == 'relu':
        m = nn.ReLU()

    elif act == 'leaky_relu':
        m = nn.LeakyReLU()

    elif act == 'silu':
        m = nn.SiLU()
    
    elif act == 'gelu':
        m = nn.GELU()
        
    elif act is None:
        m = nn.Identity()
    
    elif isinstance(act, nn.Module):
        m = act

    else:
        raise RuntimeError('')  

    if hasattr(m, 'inplace'):
        m.inplace = inpace
    
    return m 

class ConvNormLayer(nn.Module):
    def __init__(self, ch_in, ch_out, kernel_size, stride, padding=None, bias=False, act=None):
        super().__init__()
        self.conv = nn.Conv2d(
            ch_in, 
            ch_out, 
            kernel_size, 
            stride, 
            padding=(kernel_size-1)//2 if padding is None else padding, 
            bias=bias)
        self.norm = nn.BatchNorm2d(ch_out)
        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))
    
    def forward_fuse(self, x):
        """Perform transposed convolution of 2D data."""
        return self.act(self.conv(x))

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d'):
        super().__init__()

        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act) 


    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)
        
        out = out + short
        out = self.act(out)

        return out


class LiftingDWT2d(nn.Module):
    """Learnable 2D DWT via Lifting Scheme.

    Replaces the fixed Haar wavelet with learnable predict (P) and update (U)
    operators. Perfect reconstruction is guaranteed regardless of what P/U learn.

    Forward:  B×C×H×W  → 4 × B×C×H/2×W/2  (LL, LH, HL, HH)
    Inverse:  4 × B×C×H/2×W/2  → B×C×H×W
    """

    def __init__(self, channels):
        super().__init__()
        # Horizontal lifting
        self.P_h = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.U_h = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        # Vertical lifting — low path
        self.P_v_lo = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.U_v_lo = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        # Vertical lifting — high path
        self.P_v_hi = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.U_v_hi = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            for name, m in self.named_children():
                if not isinstance(m, nn.Conv2d):
                    continue
                nn.init.zeros_(m.weight)
                if 'P_' in name:
                    m.weight[:, :, 1, 1] = 1.0   # P=identity → detail = odd - even  (Haar)
                elif 'U_' in name:
                    m.weight[:, :, 1, 1] = 0.5   # U=0.5×    → approx = even + detail/2 (Haar)

    def forward(self, x):
        B, C, H, W = x.shape
        # Horizontal lifting
        even_h = x[:, :, :, 0::2]
        odd_h = x[:, :, :, 1::2]
        detail_h = odd_h - self.P_h(even_h)
        approx_h = even_h + self.U_h(detail_h)

        # Vertical lifting — low path (approx_h)
        even_lo = approx_h[:, :, 0::2, :]
        odd_lo = approx_h[:, :, 1::2, :]
        LH = odd_lo - self.P_v_lo(even_lo)
        LL = even_lo + self.U_v_lo(LH)

        # Vertical lifting — high path (detail_h)
        even_hi = detail_h[:, :, 0::2, :]
        odd_hi = detail_h[:, :, 1::2, :]
        HH = odd_hi - self.P_v_hi(even_hi)
        HL = even_hi + self.U_v_hi(HH)

        return LL, LH, HL, HH

    def inverse(self, LL, LH, HL, HH):
        # Invert vertical — low path
        even_lo = LL - self.U_v_lo(LH)
        odd_lo = LH + self.P_v_lo(even_lo)
        approx_h = self._interleave_rows(even_lo, odd_lo)

        # Invert vertical — high path
        even_hi = HL - self.U_v_hi(HH)
        odd_hi = HH + self.P_v_hi(even_hi)
        detail_h = self._interleave_rows(even_hi, odd_hi)

        # Invert horizontal
        even_h = approx_h - self.U_h(detail_h)
        odd_h = detail_h + self.P_h(even_h)
        return self._interleave_cols(even_h, odd_h)

    @staticmethod
    def _interleave_rows(even, odd):
        B, C, H, W = even.shape
        out = even.new_empty(B, C, H * 2, W)
        out[:, :, 0::2, :] = even
        out[:, :, 1::2, :] = odd
        return out

    @staticmethod
    def _interleave_cols(even, odd):
        B, C, H, W = even.shape
        out = even.new_empty(B, C, H, W * 2)
        out[:, :, :, 0::2] = even
        out[:, :, :, 1::2] = odd
        return out


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d'):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out 

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act) 

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    def __init__(self, ch_in, ch_out, block, count, stage_num, act='relu',
                 input_resolution=None, sr_ratio=None, kernel_size=None,
                 kan_name=None, variant='d'):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            kwargs = dict(
                stride=2 if i == 0 and stage_num != 2 else 1,
                shortcut=False if i == 0 else True,
                variant=variant,
                act=act,
            )
            if input_resolution is not None and sr_ratio is not None:
                kwargs.update(input_resolution=input_resolution, sr_ratio=sr_ratio)
            if kernel_size is not None:
                kwargs['kernel_size'] = kernel_size
            if kan_name is not None:
                kwargs['kan_name'] = kan_name

            self.blocks.append(block(ch_in, ch_out, **kwargs))
            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1: int, c2: int, s: int = 1, e: int = 4):
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1: int, c2: int, s: int = 1, is_first: bool = False, n: int = 1, e: int = 4):
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


# ---------- Frequency-Aware Neck modules ----------


class AHFG(nn.Module):
    """Adaptive High-Frequency Gate.

    Per-channel gating that learns which frequency channels carry useful
    small-object information after HFEB backbone features are fused by FPN.
    SE-style: GAP → FC → ReLU → FC → Sigmoid → element-wise multiply.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        hidden = max(c2 // 4, 16)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c1, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, c2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.gap(x))


class CAFF(nn.Module):
    """Cross-scale Adaptive Frequency Fusion.

    Replaces the plain Concat in FPN/PAN with a learned per-channel blend.
    Takes two feature maps (upsampled top-down + lateral) and computes a
    channel-wise gate that controls how much each source contributes.

    Input:  list [x_up, x_lateral]  (both B×C×H×W)
    Output: B×C×H×W  (blended, same spatial / channel as each input)
    """

    def __init__(self, c: int):
        super().__init__()
        hidden = max(c // 4, 16)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c * 2, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_list):
        x_up, x_lat = x_list
        feat = torch.cat([x_up, x_lat], dim=1)
        gate = self.fc(self.gap(feat))
        return x_up * gate + x_lat * (1 - gate)


class FAN(nn.Module):
    """Frequency-Aware Neck.

    Combines AHFG + CAFF: first gates each input branch independently,
    then cross-fuses the gated branches with a learned blend.
    Replaces the plain Concat in FPN/PAN.

    Input:  list [x_up, x_lateral]
    Output: B×C×H×W
    """

    def __init__(self, c: int):
        super().__init__()
        self.ahfg_up = AHFG(c, c)
        self.ahfg_lat = AHFG(c, c)
        self.caff = CAFF(c)

    def forward(self, x_list):
        x_up, x_lat = x_list
        x_up = self.ahfg_up(x_up)
        x_lat = self.ahfg_lat(x_lat)
        return self.caff([x_up, x_lat])


# ==================== FGCC: Frequency-guided Conditional Computation ====================
#
# Paradigm:  Frequency decides per-position enhancement strategy — not "where to compute"
#            but "how to compute".
# Pipeline:  LiftingDWT → FrequencyDescriptor → Router(α,β) → Spatial Expert + Frequency Expert
#
# Two complementary experts:
#   Spatial Expert   — 3×3 Conv           (structure, semantics, large objects)
#   Frequency Expert — LH/HL/HH DWConv → IDWT  (edges, textures, small objects)
#
# Router:  wavelet stats + LL → per-position α, β ∈ [0, 2]
#   Y = X + α·F_spatial + β·F_freq
#   Low-freq region → α↑ β↓  (rely on spatial)
#   High-freq region → β↑ α↓  (rely on frequency enhancement)
#
# No Gumbel, no hard routing, no extra loss.  Detection loss drives α, β allocation.


class FrequencyDescriptor(nn.Module):
    """Extract compact frequency descriptor from wavelet subbands.

    For each subband (LL, LH, HL, HH) three statistics are computed:
        μ     – mean activation
        E     – energy  (||F||²)
        H     – entropy (Gaussian approximation, 0.5·log(2πeσ²))

    The 4×3 = 12 scalars are projected to a ``hidden_dim`` embedding.
    """

    def __init__(self, channels: int, hidden_dim: int | None = None):
        super().__init__()
        self.hidden = hidden_dim or max(channels // 4, 16)
        self.fc = nn.Sequential(
            nn.Linear(12, self.hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.hidden, self.hidden),
        )

    def forward(self, LL, LH, HL, HH):
        scalars = []
        for subband in (LL, LH, HL, HH):
            # subband:  B×C×h×w
            mu = subband.mean(dim=[2, 3]).mean(dim=1, keepdim=True)          # B×1
            energy = (subband ** 2).mean(dim=[2, 3]).mean(dim=1, keepdim=True)  # B×1
            var = subband.var(dim=[2, 3], unbiased=False)
            entropy = 0.5 * torch.log(2 * torch.pi * torch.e * var.clamp(min=1e-8))
            entropy = entropy.mean(dim=1, keepdim=True)                      # B×1
            scalars.extend([mu, energy, entropy])

        stats = torch.cat(scalars, dim=1)   # B×12
        return self.fc(stats)               # B×hidden


class RouterNetwork(nn.Module):
    """Per-position adaptive weight predictor: α (spatial weight), β (freq weight).

    LL (B×C×h×w)  →  Conv1×1 → FiLM-cond (from freq_embed)  →  2-ch logits
        →  bilinear↑ to feat resolution
        →  sigmoid × 2  →  α, β ∈ [0, 2]

    Parameters
    ----------
    channels : int
        Number of feature channels (C).
    hidden_dim : int | None
        Frequency embedding dimension (default ``max(C//4, 16)``).
    """

    def __init__(self, channels: int, hidden_dim: int | None = None):
        super().__init__()
        self.channels = channels
        self.hidden = hidden_dim or max(channels // 4, 16)

        self.spatial_reduce = nn.Conv2d(channels, 8, 1)
        self.spatial_cond = nn.Linear(self.hidden, 8)
        self.head = nn.Sequential(
            nn.Conv2d(8, 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 2, 1),
        )

    def forward(self, freq_embed, LL, feat_hw):
        sp = self.spatial_reduce(LL)                                       # B×8×h×w
        cond = self.spatial_cond(freq_embed).unsqueeze(-1).unsqueeze(-1)   # B×8×1×1
        sp = sp + cond                                                     # FiLM

        logits = self.head(sp)                                             # B×2×h×w
        logits_up = F.interpolate(logits, size=feat_hw, mode='bilinear',
                                  align_corners=False)                    # B×2×H×W

        # α, β ∈ [0, 2] — multiplicative weights
        alpha = torch.sigmoid(logits_up[:, 0:1]) * 2.0                    # B×1×H×W
        beta = torch.sigmoid(logits_up[:, 1:2]) * 2.0                     # B×1×H×W

        return alpha, beta


class FGCCBlock(nn.Module):
    """Frequency-guided Conditional Computation Block.

    Replaces ``BasicBlock``.  Wavelet stats drive per-position α, β weights
    that blend a Spatial Expert (3×3 Conv) and a Frequency Expert
    (LH/HL/HH enhancement via learnable DWT inverse):

        Y = X + α·F_spatial + β·F_freq

    Signature compatible with ``BasicBlock`` — directly usable inside ``Blocks``.

    Parameters
    ----------
    ch_in, ch_out : int
        Input / output channels.
    stride : int
        Conv stride for the first 3×3.
    shortcut : bool
        Whether the residual connection is identity (True) or projected (False).
    act : str
        Activation name (forwarded to ``get_activation``).
    variant : str
        Shortcut variant, same semantics as ``BasicBlock``.
    """

    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='d'):
        super().__init__()
        self.shortcut = shortcut

        # --- Shortcut projection ---
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        # --- Main branch ---
        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.lifting = LiftingDWT2d(ch_out)
        self.descriptor = FrequencyDescriptor(ch_out)
        self.router = RouterNetwork(ch_out)

        # Spatial Expert: standard 3×3 Conv
        self.spatial_conv = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)

        # Frequency Expert: enhance high-frequency subbands
        self.freq_lh = DWConv(ch_out, ch_out, 3)
        self.freq_hl = DWConv(ch_out, ch_out, 3)
        self.freq_hh = Conv(ch_out, ch_out, 1)
        self.hh_gate = nn.Parameter(torch.zeros(1, ch_out, 1, 1))

        self.act = nn.Identity() if act is None else get_activation(act)

        # Per-block normalised HH energy for F-GIoU loss (set in forward, read externally)
    def forward(self, x):
        out = self.branch2a(x)

        # Pad to even spatial dims for DWT
        h_orig, w_orig = out.shape[2:]
        ph, pw = h_orig % 2, w_orig % 2
        out_pad = F.pad(out, (0, pw, 0, ph)) if (ph or pw) else out
        hp, wp = out_pad.shape[2:]

        # Frequency analysis → router → α, β
        LL, LH, HL, HH = self.lifting(out_pad)

        freq_embed = self.descriptor(LL, LH, HL, HH)
        alpha, beta = self.router(freq_embed, LL, (hp, wp))

        # Spatial Expert
        F_s = self.spatial_conv(out_pad)

        # Frequency Expert: enhance LH/HL/HH, gate HH, IDWT back
        lh = self.freq_lh(LH)
        hl = self.freq_hl(HL)
        hh = self.freq_hh(HH) * self.hh_gate.sigmoid()
        F_f = self.lifting.inverse(LL, lh, hl, hh)

        # Adaptive residual: frequency decides the blend
        out = out_pad + alpha * F_s + beta * F_f

        # Crop back
        if ph or pw:
            out = out[:, :, :h_orig, :w_orig]

        # Residual
        short = x if self.shortcut else self.short(x)
        out = out + short
        out = self.act(out)

        return out


# ==================== FGCC ablation variants ====================




class FGCCBlock_fixedab(FGCCBlock):
    """FGCCBlock with α=1, β=1 fixed — frequency-enhanced, no guidance."""
    expansion = 1

    def forward(self, x):
        out = self.branch2a(x)
        h_orig, w_orig = out.shape[2:]
        ph, pw = h_orig % 2, w_orig % 2
        out_pad = F.pad(out, (0, pw, 0, ph)) if (ph or pw) else out
        LL, LH, HL, HH = self.lifting(out_pad)
        lh = self.freq_lh(LH)
        hl = self.freq_hl(HL)
        hh = self.freq_hh(HH) * self.hh_gate.sigmoid()
        F_f = self.lifting.inverse(LL, lh, hl, hh)
        F_s = self.spatial_conv(out_pad)
        out = out_pad + 1.0 * F_s + 1.0 * F_f           # fixed equal blend
        if ph or pw:
            out = out[:, :, :h_orig, :w_orig]
        short = x if self.shortcut else self.short(x)
        out = out + short
        return self.act(out)


class FGCCBlock_haar(FGCCBlock):
    """FGCCBlock with fixed Haar DWT instead of learnable LiftingDWT."""
    expansion = 1

    def forward(self, x):
        out = self.branch2a(x)
        h_orig, w_orig = out.shape[2:]
        ph, pw = h_orig % 2, w_orig % 2
        out_pad = F.pad(out, (0, pw, 0, ph)) if (ph or pw) else out
        hp, wp = out_pad.shape[2:]
        # Fixed Haar DWT
        lo = out_pad[:, :, :, 0::2]
        hi = out_pad[:, :, :, 1::2]
        L = lo + hi
        H = lo - hi
        LL = L[:, :, 0::2, :] + L[:, :, 1::2, :]
        LH = L[:, :, 0::2, :] - L[:, :, 1::2, :]
        HL = H[:, :, 0::2, :] + H[:, :, 1::2, :]
        HH = H[:, :, 0::2, :] - H[:, :, 1::2, :]
        freq_embed = self.descriptor(LL, LH, HL, HH)
        alpha, beta = self.router(freq_embed, LL, (hp, wp))
        F_s = self.spatial_conv(out_pad)
        lh = self.freq_lh(LH)
        hl = self.freq_hl(HL)
        hh = self.freq_hh(HH) * self.hh_gate.sigmoid()
        F_f = self.lifting.inverse(LL, lh, hl, hh)
        out = out_pad + alpha * F_s + beta * F_f
        if ph or pw:
            out = out[:, :, :h_orig, :w_orig]
        short = x if self.shortcut else self.short(x)
        out = out + short
        return self.act(out)


# ==================== Neck modules ====================


class WeightedFusion(nn.Module):
    """BiFPN-style fast normalised fusion for 2 inputs.

    out = (w1·x1 + w2·x2) / (w1 + w2 + ε)

    Weights are per-channel (B×C×1×1) so the fusion adapts to channel
    importance — more expressive than BiFPN's original scalar weights.

    Replaces ``Concat`` + ``RepC3`` at each FPN / PAN fusion point.

    Parameters
    ----------
    c : int
        Number of channels (both inputs must have the same C).
    """

    def __init__(self, c: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(1, c, 1, 1))
        self.w2 = nn.Parameter(torch.ones(1, c, 1, 1))
        self.eps = 1e-4

    def forward(self, x_list):
        x1, x2 = x_list
        w1 = torch.relu(self.w1)
        w2 = torch.relu(self.w2)
        return (w1 * x1 + w2 * x2) / (w1 + w2 + self.eps)


class ASFF(nn.Module):
    """Adaptive Spatial Feature Fusion — per-pixel weighted blend of 3 scales.

    All three inputs must have the same spatial resolution (resize beforehand
    with bilinear interpolation).  Output has the same shape.

    Parameters
    ----------
    c : int
        Number of channels (all inputs share the same C).
    """

    def __init__(self, c: int):
        super().__init__()
        self.compress = nn.Conv2d(c * 3, c, 1)
        self.weight_conv = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 3, 1),
        )

    def forward(self, x_list):
        """x_list: [P3, P4, P5] at same spatial size."""
        fused = torch.cat(x_list, dim=1)
        fused = self.compress(fused)
        weights = self.weight_conv(fused)          # B×3×H×W
        weights = F.softmax(weights, dim=1)        # α, β, γ per pixel

        out = (weights[:, 0:1] * x_list[0] +
               weights[:, 1:2] * x_list[1] +
               weights[:, 2:3] * x_list[2])
        return out


class ASFF_3(nn.Module):
    """ASFF applied at all three output levels (P3, P4, P5).

    Each level obtains per-pixel fusion weights after the other two levels
    are resized to match its spatial resolution.

    Parameters
    ----------
    c : int
        Number of channels (all inputs share the same C).
    """

    def __init__(self, c: int):
        super().__init__()
        self.asff_p3 = ASFF(c)
        self.asff_p4 = ASFF(c)
        self.asff_p5 = ASFF(c)

    def forward(self, p3, p4, p5):
        # P3 level
        size_p3 = p3.shape[2:]
        p4_to_p3 = F.interpolate(p4, size=size_p3, mode='bilinear', align_corners=False)
        p5_to_p3 = F.interpolate(p5, size=size_p3, mode='bilinear', align_corners=False)
        p3_out = self.asff_p3([p3, p4_to_p3, p5_to_p3])

        # P4 level
        size_p4 = p4.shape[2:]
        p3_to_p4 = F.interpolate(p3, size=size_p4, mode='bilinear', align_corners=False)
        p5_to_p4 = F.interpolate(p5, size=size_p4, mode='bilinear', align_corners=False)
        p4_out = self.asff_p4([p3_to_p4, p4, p5_to_p4])

        # P5 level
        size_p5 = p5.shape[2:]
        p3_to_p5 = F.interpolate(p3, size=size_p5, mode='bilinear', align_corners=False)
        p4_to_p5 = F.interpolate(p4, size=size_p5, mode='bilinear', align_corners=False)
        p5_out = self.asff_p5([p3_to_p5, p4_to_p5, p5])

        return p3_out, p4_out, p5_out


class FGF(nn.Module):
    """Frequency-Guided Fusion — spatial gate driven by local variance.

    Replaces ``Concat`` / ``WeightedFusion`` / ``CAFF`` at each neck fusion
    point with a per-position blend controlled by a physics-based frequency
    proxy (local variance, i.e. σ²).

    Input  — 2-tensor list: [x_up, x_lat]   (both B×C×H×W)
    Output — B×C×H×W

    Parameters
    ----------
    c : int
        Number of channels (both inputs share C).
    """

    def __init__(self, c: int):
        super().__init__()
        # Learnable gate: 2-ch (var_up + var_lat) → 1-ch spatial weight
        self.gate_conv = nn.Sequential(
            nn.Conv2d(2, 8, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )
        self._var_up = 0.
        self._var_lat = 0.
        self._gate_mean = 0.5

    @staticmethod
    def _local_variance(x):
        """Compute per-channel local variance → mean across channels → B×1×H×W."""
        mu = F.avg_pool2d(x, 3, 1, 1)                       # local mean
        var = F.avg_pool2d((x - mu) ** 2, 3, 1, 1)         # local variance (σ²)
        return var.mean(dim=1, keepdim=True)                # B×1×H×W

    def forward(self, x_list):
        x_up, x_lat = x_list

        var_up = self._local_variance(x_up)                  # B×1×H×W
        var_lat = self._local_variance(x_lat)                # B×1×H×W

        gate = self.gate_conv(torch.cat([var_up, var_lat], dim=1))  # B×1×H×W

        # Monitoring
        self._var_up = var_up.mean().detach()
        self._var_lat = var_lat.mean().detach()
        self._gate_mean = gate.mean().detach()

        return gate * x_lat + (1. - gate) * x_up


