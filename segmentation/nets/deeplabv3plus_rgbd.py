# src/arm_pole_repair/segmentation/nets/deeplabv3plus_rgbd.py
"""
DeepLabV3+ RGB-D 双分支架构

双分支设计（优于早期融合）：
1. RGB 分支：预训练 ResNet50，提取高层语义特征
2. 几何分支：轻量卷积网络，提取几何特征（高度残差、深度梯度、曲率、法向差异）
3. 融合点：在 ASPP 之前进行多尺度特征融合

几何特征（4通道）：
- 高度残差 (Height Residual): 相对局部参考面的高度差
- 深度梯度 (Depth Gradient): 深度变化的剧烈程度
- 表面曲率 (Curvature): 局部凹凸性
- 法向差异 (Normal Difference): 相对参考法向的偏差

参考: Chen et al. "Encoder-Decoder with Atrous Separable Convolution for
      Semantic Image Segmentation" (ECCV 2018)

用法:
    from arm_pole_repair.segmentation.nets import build_model
    model = build_model("deeplabv3plus_rgbd", in_channels=7, out_channels=1)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision.models.resnet as tv_res
    _HAS_TORCHVISION = True
except ImportError:
    _HAS_TORCHVISION = False


# ================================================================
# 双分支主干网络
# ================================================================

class DualBranchBackbone(nn.Module):
    """
    双分支主干网络

    RGB 分支：使用预训练 ResNet50，提取多尺度语义特征
    几何分支：轻量卷积网络，提取几何特征

    输出多层特征用于 ASPP 多尺度融合
    """
    def __init__(self, geom_channels=4, pretrained=True):
        super().__init__()
        # geom_channels: 几何特征通道数 (4=几何特征, 1=原始深度)

        # ========== RGB 分支 (使用预训练 ResNet50) ==========
        if pretrained:
            weights = "DEFAULT"
        else:
            weights = None
        resnet = tv_res.resnet50(weights=weights)

        # 去掉最后 fc 和 avgpool
        self.rgb_conv1 = resnet.conv1
        self.rgb_bn1 = resnet.bn1
        self.rgb_relu = resnet.relu
        self.rgb_maxpool = resnet.maxpool
        self.rgb_layer1 = resnet.layer1  # 输出 256 通道
        self.rgb_layer2 = resnet.layer2  # 输出 512 通道
        self.rgb_layer3 = resnet.layer3  # 输出 1024 通道
        self.rgb_layer4 = resnet.layer4  # 输出 2048 通道

        # ========== 几何分支 (轻量网络) ==========
        # geom_channels: 4 (高度残差, 深度梯度, 曲率, 法向差异) 或 1 (原始深度)
        self.geom_conv1 = nn.Sequential(
            nn.Conv2d(geom_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.geom_conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.geom_conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.geom_conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        # ========== 特征融合层 (带 Dropout 增加稳定性) ==========
        self.fuse_layer3 = nn.Sequential(
            nn.Conv2d(1024 + 128, 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),  # 添加 Dropout
        )
        self.fuse_layer4 = nn.Sequential(
            nn.Conv2d(2048 + 256, 2048, kernel_size=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),  # 添加 Dropout
        )

    def forward(self, rgb, geom):
        # ========== RGB 分支前向传播 ==========
        x = self.rgb_conv1(rgb)
        x = self.rgb_bn1(x)
        x = self.rgb_relu(x)
        x = self.rgb_maxpool(x)  # (B, 64, H/4, W/4)

        x = self.rgb_layer1(x)  # (B, 256, H/4, W/4)
        low_level_feat = x

        x = self.rgb_layer2(x)  # (B, 512, H/8, W/8)
        x = self.rgb_layer3(x)  # (B, 1024, H/16, W/16)
        rgb_layer3 = x

        x = self.rgb_layer4(x)  # (B, 2048, H/32, W/32)
        rgb_layer4 = x

        # ========== 几何分支前向传播 ==========
        if geom is not None:
            g = self.geom_conv1(geom)   # (B, 32, H, W)
            g = F.max_pool2d(g, 2)      # (B, 32, H/2, W/2)

            g = self.geom_conv2(g)      # (B, 64, H/2, W/2)
            g = F.max_pool2d(g, 2)       # (B, 64, H/4, W/4)

            g = self.geom_conv3(g)      # (B, 128, H/4, W/4)
            g = F.max_pool2d(g, 2)      # (B, 128, H/8, W/8)
            geom_layer3 = g

            g = self.geom_conv4(g)      # (B, 256, H/8, W/8)
            geom_layer4 = g

            # ========== 多尺度特征融合 ==========
            geom_layer3_up = F.interpolate(
                geom_layer3, size=rgb_layer3.shape[-2:], mode='bilinear', align_corners=False
            )
            fused_layer3 = self.fuse_layer3(
                torch.cat([rgb_layer3, geom_layer3_up], dim=1)
            )

            geom_layer4_up = F.interpolate(
                geom_layer4, size=rgb_layer4.shape[-2:], mode='bilinear', align_corners=False
            )
            fused_layer4 = self.fuse_layer4(
                torch.cat([rgb_layer4, geom_layer4_up], dim=1)
            )
        else:
            fused_layer3 = rgb_layer3
            fused_layer4 = rgb_layer4

        return {
            'low_level': low_level_feat,
            'layer3': fused_layer3,
            'layer4': fused_layer4,
        }


# ================================================================
# 标准 ResNet50 主干（3通道纯RGB）
# ================================================================

class RGBBackbone(nn.Module):
    """标准 ResNet50 主干网络（3通道）"""
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights = "DEFAULT"
        else:
            weights = None
        resnet = tv_res.resnet50(weights=weights)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        low_level = self.layer1(x)
        x = self.layer2(low_level)
        x = self.layer3(x)
        layer3 = x
        x = self.layer4(x)
        layer4 = x

        return {
            'low_level': low_level,
            'layer3': layer3,
            'layer4': layer4,
        }


# ================================================================
# ASPP 模块
# ================================================================

class ASPPConv(nn.Sequential):
    """Atrous Separable Convolution"""
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPPPooling(nn.Sequential):
    """Global Average Pooling branch"""
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling"""
    def __init__(self, in_channels, out_channels, atrous_rates=(6, 12, 18)):
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        modules += [ASPPConv(in_channels, out_channels, r) for r in atrous_rates]
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels,
                       kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        res = [conv(x) for conv in self.convs]
        res = torch.cat(res, dim=1)
        return self.project(res)


# ================================================================
# Decoder
# ================================================================

class DeepLabV3PlusDecoder(nn.Module):
    """DeepLabV3+ Decoder Head"""
    def __init__(self, low_level_channels, num_classes, low_level_channels_proj=48):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(low_level_channels, low_level_channels_proj,
                       kernel_size=1, bias=False),
            nn.BatchNorm2d(low_level_channels_proj),
            nn.ReLU(inplace=True),
        )
        self.aspp = ASPP(2048, 256)
        self.decoder = nn.Sequential(
            nn.Conv2d(low_level_channels_proj + 256, 256, kernel_size=3,
                       padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, features, low_level_feat):
        x = self.aspp(features)
        x = F.interpolate(x, size=low_level_feat.shape[-2:],
                          mode="bilinear", align_corners=False)
        low = self.project(low_level_feat)
        x = torch.cat([x, low], dim=1)
        return self.decoder(x)


# ================================================================
# 主模型
# ================================================================

class DeepLabV3PlusRGBD(nn.Module):
    """
    DeepLabV3+ RGB-D 双分支分割模型

    双分支设计：
    1. RGB 分支：使用预训练 ResNet50 提取高层语义特征
    2. 几何分支：轻量卷积网络提取几何特征（高度残差、深度梯度、曲率、法向差异）
    3. 融合：多尺度特征融合，在 ASPP 之前进行

    参数:
        in_channels: 输入通道数
            - 3: RGB only
            - 4: RGB + 原始深度
            - 7: RGB + 几何特征 (4通道)
        out_channels: 输出分割类别数 (默认 1)
        pretrained: 是否加载 ImageNet 预训练权重 (默认 True)
    """
    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 1,
        pretrained: bool = True,
    ):
        super().__init__()
        if not _HAS_TORCHVISION:
            raise ImportError("torchvision is required for DeepLabV3PlusRGBD. "
                              "Install: pip install torchvision")

        self.in_channels = in_channels
        self.out_channels = out_channels

        if in_channels == 3:
            # 纯 RGB 模式
            self.backbone = RGBBackbone(pretrained=pretrained)
        else:
            # 双分支模式
            geom_channels = in_channels - 3  # 4 或 1
            self.backbone = DualBranchBackbone(geom_channels=geom_channels, pretrained=pretrained)

        # Decoder
        self.decoder = DeepLabV3PlusDecoder(
            low_level_channels=256,
            num_classes=out_channels,
            low_level_channels_proj=48,
        )

    def forward(self, x):
        input_size = x.shape[-2:]
        rgb = x[:, :3]

        if self.in_channels == 3:
            # 纯 RGB
            features = self.backbone(rgb)
        else:
            # 双分支
            geom = x[:, 3:]
            features = self.backbone(rgb, geom)

        # Decoder
        logits = self.decoder(features['layer4'], features['low_level'])

        # 上采样回原始分辨率
        logits = F.interpolate(logits, size=input_size,
                               mode="bilinear", align_corners=False)
        return logits


def build_deeplabv3plus_rgbd(**kwargs):
    """工厂函数，与 build_model() 接口兼容"""
    return DeepLabV3PlusRGBD(**kwargs)
