# /*---------------------------------------------------------------------------------------------
#  * Copyright (c) 2025 STMicroelectronics.
#  * All rights reserved.
#  *
#  * This software is licensed under terms that can be found in the LICENSE file in
#  * the root directory of this software component.
#  * If no LICENSE file comes with this software, it is provided AS-IS.
#  *--------------------------------------------------------------------------------------------*/


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


def _split_decay_params(module):
    wd_params, nowd_params = [], []
    for _, m in module.named_modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            wd_params.append(m.weight)
            if m.bias is not None:
                nowd_params.append(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nowd_params += list(m.parameters())
    return wd_params, nowd_params


class TuckerConv2d(nn.Sequential):
    """Low-rank conv: 1x1 reduce -> kxk core -> 1x1 expand (submodule keys 0/1/2)."""

    def __init__(self, in_chan, out_chan, rank, kernel_size=3, stride=1, padding=1):
        rank_in, rank_out = min(in_chan, rank), min(out_chan, rank)
        super().__init__(
            nn.Conv2d(in_chan, rank_in, kernel_size=1, bias=False),
            nn.Conv2d(rank_in, rank_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.Conv2d(rank_out, out_chan, kernel_size=1, bias=False),
        )


def _conv(in_chan, out_chan, ks, stride, padding, rank=None):
    if rank is None:
        return nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False)
    return TuckerConv2d(in_chan, out_chan, rank, kernel_size=ks, stride=stride, padding=padding)


# ------------------------------------------------------------------ STDCNet813 backbone

class ConvX(nn.Module):
    def __init__(self, in_planes, out_planes, kernel=3, stride=1, rank=None):
        super().__init__()
        self.conv = _conv(in_planes, out_planes, kernel, stride, kernel // 2, rank)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class CatBottleneck(nn.Module):
    """STDC Cat block (block_num=4); ``ranks`` are the Tucker ranks of conv_list[1..3]."""

    def __init__(self, in_planes, out_planes, ranks, stride=1):
        super().__init__()
        self.conv_list = nn.ModuleList()
        self.stride = stride
        if stride == 2:
            self.avd_layer = nn.Sequential(
                nn.Conv2d(out_planes // 2, out_planes // 2, kernel_size=3, stride=2, padding=1,
                          groups=out_planes // 2, bias=False),
                nn.BatchNorm2d(out_planes // 2),
            )
            self.skip = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

        self.conv_list.append(ConvX(in_planes, out_planes // 2, kernel=1))
        self.conv_list.append(ConvX(out_planes // 2, out_planes // 4, rank=ranks[0]))
        self.conv_list.append(ConvX(out_planes // 4, out_planes // 8, rank=ranks[1]))
        self.conv_list.append(ConvX(out_planes // 8, out_planes // 8, rank=ranks[2]))

    def forward(self, x):
        out_list = []
        out1 = self.conv_list[0](x)

        for idx, conv in enumerate(self.conv_list[1:]):
            if idx == 0:
                if self.stride == 2:
                    out = conv(self.avd_layer(out1))
                else:
                    out = conv(out1)
            else:
                out = conv(out)
            out_list.append(out)

        if self.stride == 2:
            out1 = self.skip(out1)
        out_list.insert(0, out1)

        return torch.cat(out_list, dim=1)


class STSTDCNet813(nn.Module):
    def __init__(self, pretrain_model='', use_conv_last=False):
        super().__init__()
        self.use_conv_last = use_conv_last
        self.features = nn.Sequential(
            ConvX(3, 32, 3, 2),
            ConvX(32, 64, 3, 2),
            CatBottleneck(64, 256, ranks=(64, 32, 32), stride=2),
            CatBottleneck(256, 256, ranks=(64, 32, 32)),
            CatBottleneck(256, 512, ranks=(72, 64, 64), stride=2),
            CatBottleneck(512, 512, ranks=(72, 64, 64)),
            CatBottleneck(512, 1024, ranks=(64, 72, 72), stride=2),
            CatBottleneck(1024, 1024, ranks=(56, 64, 72)),
        )
        self.conv_last = ConvX(1024, 1024, 1, 1)
        # ImageNet classifier head: unused for segmentation, kept so checkpoints load strictly.
        self.fc = nn.Linear(1024, 1024, bias=False)
        self.bn = nn.BatchNorm1d(1024)
        self.linear = nn.Linear(1024, 1000, bias=False)

        self.x2 = nn.Sequential(self.features[:1])
        self.x4 = nn.Sequential(self.features[1:2])
        self.x8 = nn.Sequential(self.features[2:4])
        self.x16 = nn.Sequential(self.features[4:6])
        self.x32 = nn.Sequential(self.features[6:])

        if pretrain_model:
            print('use pretrain model {}'.format(pretrain_model))
            self.init_weight(pretrain_model)
        else:
            self.init_params()

    def init_weight(self, pretrain_model):
        state_dict = torch.load(pretrain_model, map_location="cpu")["state_dict"]
        self_state_dict = self.state_dict()
        # Dense ImageNet weights of the Tucker-factorized convs have no counterpart and are skipped.
        self_state_dict.update({k: v for k, v in state_dict.items()
                                if k in self_state_dict and v.shape == self_state_dict[k].shape})
        self.load_state_dict(self_state_dict)

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        feat2 = self.x2(x)
        feat4 = self.x4(feat2)
        feat8 = self.x8(feat4)
        feat16 = self.x16(feat8)
        feat32 = self.x32(feat16)
        if self.use_conv_last:
            feat32 = self.conv_last(feat32)

        return feat2, feat4, feat8, feat16, feat32


# ------------------------------------------------------------------ BiSeNet heads

class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, rank=None):
        super().__init__()
        self.conv = _conv(in_chan, out_chan, ks, stride, padding, rank)
        self.bn = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU()
        self.init_weight()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan, mid_chan, n_classes, rank):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1, rank=rank)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)
        self.init_weight()

    def forward(self, x):
        return self.conv_out(self.conv(x))

    def init_weight(self):
        nn.init.kaiming_normal_(self.conv_out.weight, a=1)

    def get_params(self):
        return _split_decay_params(self)


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan, rank):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1, rank=rank)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()
        nn.init.kaiming_normal_(self.conv_atten.weight, a=1)

    def forward(self, x):
        feat = self.conv(x)
        atten = F.adaptive_avg_pool2d(feat, (1, 1))
        atten = self.sigmoid_atten(self.bn_atten(self.conv_atten(atten)))
        return feat * atten


class ContextPath(nn.Module):
    def __init__(self, pretrain_model='', use_conv_last=False):
        super().__init__()
        self.backbone = STSTDCNet813(pretrain_model=pretrain_model, use_conv_last=use_conv_last)
        self.arm16 = AttentionRefinementModule(512, 128, rank=56)
        self.arm32 = AttentionRefinementModule(1024, 128, rank=40)
        self.conv_head32 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1, rank=72)
        self.conv_head16 = ConvBNReLU(128, 128, ks=3, stride=1, padding=1, rank=64)
        self.conv_avg = ConvBNReLU(1024, 128, ks=1, stride=1, padding=0)

    def forward(self, x):
        feat2, feat4, feat8, feat16, feat32 = self.backbone(x)

        avg = self.conv_avg(F.adaptive_avg_pool2d(feat32, (1, 1)))
        avg_up = F.interpolate(avg, size=feat32.shape[-2:], mode='nearest')

        feat32_sum = self.arm32(feat32) + avg_up
        feat32_up = F.interpolate(feat32_sum, size=feat16.shape[-2:], mode='nearest')
        feat32_up = self.conv_head32(feat32_up)

        feat16_sum = self.arm16(feat16) + feat32_up
        feat16_up = F.interpolate(feat16_sum, size=feat8.shape[-2:], mode='nearest')
        feat16_up = self.conv_head16(feat16_up)

        return feat2, feat4, feat8, feat16, feat16_up, feat32_up

    def get_params(self):
        return _split_decay_params(self)


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.convblk = ConvBNReLU(in_chan, out_chan, ks=1, stride=1, padding=0)
        self.conv1 = nn.Conv2d(out_chan, out_chan // 4, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4, out_chan, kernel_size=1, stride=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        nn.init.kaiming_normal_(self.conv1.weight, a=1)
        nn.init.kaiming_normal_(self.conv2.weight, a=1)

    def forward(self, fsp, fcp):
        feat = self.convblk(torch.cat([fsp, fcp], dim=1))
        atten = F.adaptive_avg_pool2d(feat, (1, 1))
        atten = self.sigmoid(self.conv2(self.relu(self.conv1(atten))))
        return feat * atten + feat

    def get_params(self):
        return _split_decay_params(self)


class STSTDCv1(nn.Module):
    """STDC1-Seg with the ~6M "fast" Tucker decomposition baked into the architecture."""

    def __init__(self, n_classes, pretrain_model='', use_boundary_2=False, use_boundary_4=False,
                 use_boundary_8=False, use_conv_last=False):
        super().__init__()
        self.use_boundary_2 = use_boundary_2
        self.use_boundary_4 = use_boundary_4
        self.use_boundary_8 = use_boundary_8
        self.cp = ContextPath(pretrain_model, use_conv_last=use_conv_last)

        self.ffm = FeatureFusionModule(256 + 128, 256)
        self.conv_out = BiSeNetOutput(256, 256, n_classes, rank=56)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes, rank=64)
        self.conv_out32 = BiSeNetOutput(128, 64, n_classes, rank=64)

        self.conv_out_sp16 = BiSeNetOutput(512, 64, 1, rank=64)
        self.conv_out_sp8 = BiSeNetOutput(256, 64, 1, rank=64)
        self.conv_out_sp4 = BiSeNetOutput(64, 64, 1, rank=64)
        self.conv_out_sp2 = BiSeNetOutput(32, 64, 1, rank=64)

    def forward(self, x):
        H, W = x.size()[2:]

        feat_res2, feat_res4, feat_res8, feat_res16, feat_cp8, feat_cp16 = self.cp(x)

        feat_out_sp2 = self.conv_out_sp2(feat_res2)
        feat_out_sp4 = self.conv_out_sp4(feat_res4)
        feat_out_sp8 = self.conv_out_sp8(feat_res8)

        feat_fuse = self.ffm(feat_res8, feat_cp8)

        feat_out = self.conv_out(feat_fuse)
        feat_out16 = self.conv_out16(feat_cp8)
        feat_out32 = self.conv_out32(feat_cp16)

        feat_out = F.interpolate(feat_out, (H, W), mode='nearest')
        feat_out16 = F.interpolate(feat_out16, (H, W), mode='nearest')
        feat_out32 = F.interpolate(feat_out32, (H, W), mode='nearest')

        if self.use_boundary_2 and self.use_boundary_4 and self.use_boundary_8:
            return feat_out, feat_out16, feat_out32, feat_out_sp2, feat_out_sp4, feat_out_sp8

        if (not self.use_boundary_2) and self.use_boundary_4 and self.use_boundary_8:
            return feat_out, feat_out16, feat_out32, feat_out_sp4, feat_out_sp8

        if (not self.use_boundary_2) and (not self.use_boundary_4) and self.use_boundary_8:
            return feat_out, feat_out16, feat_out32, feat_out_sp8

        if (not self.use_boundary_2) and (not self.use_boundary_4) and (not self.use_boundary_8):
            return feat_out, feat_out16, feat_out32

    def get_params(self):
        wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
        for _, child in self.named_children():
            child_wd_params, child_nowd_params = child.get_params()
            if isinstance(child, (FeatureFusionModule, BiSeNetOutput)):
                lr_mul_wd_params += child_wd_params
                lr_mul_nowd_params += child_nowd_params
            else:
                wd_params += child_wd_params
                nowd_params += child_nowd_params
        return wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params


if __name__ == "__main__":
    net = STSTDCv1(n_classes=171, use_boundary_8=True).eval()
    print(f"params: {sum(p.numel() for p in net.parameters()) / 1e6:.3f} M")
    with torch.no_grad():
        outs = net(torch.randn(1, 3, 320, 320))
    print("forward OK; output shapes:", [tuple(o.shape) for o in outs])
