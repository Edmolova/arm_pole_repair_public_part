# src/arm_pole_repair/segmentation/nets/__init__.py
"""
模型注册表 — 统一模型构建接口

支持的网络:
    unet_attention  — U-Net with Attention Gates (默认坑槽检测)
    unet_vgg       — U-Net with VGG16 encoder
    unet_resnet50  — U-Net with ResNet50 encoder
    deeplabv3plus  — DeepLabV3+ with ResNet50 backbone
    segformer      — SegFormer-B0 (轻量 transformer)

用法:
    from arm_pole_repair.segmentation.nets import build_model
    model = build_model("unet_attention", in_channels=3, out_channels=1)
    model = build_model("deeplabv3plus", in_channels=3, out_channels=1, pretrained=False)
    model = build_model("segformer", in_channels=3, out_channels=1)
"""
from arm_pole_repair.segmentation.nets.unetpro import UNetAttention
from arm_pole_repair.segmentation.nets.unet import Unet as UNetVGG
from arm_pole_repair.segmentation.nets.deeplabv3plus import DeepLabV3Plus
from arm_pole_repair.segmentation.nets.deeplabv3plus_rgbd import DeepLabV3PlusRGBD
from arm_pole_repair.segmentation.nets.segformer import SegFormer
from arm_pole_repair.segmentation.nets.depth_unet import DepthAwareUNet
from arm_pole_repair.segmentation.nets.depth_unet_aspp import DepthAwareUNetASPP
from arm_pole_repair.segmentation.nets.attention import AttentionGate

__all__ = [
    "build_model",
    "list_models",
    "UNetAttention",
    "UNetVGG",
    "DeepLabV3Plus",
    "DeepLabV3PlusRGBD",
    "SegFormer",
    "DepthAwareUNet",
    "DepthAwareUNetASPP",
    "AttentionGate",
]

_REGISTRY = {
    # key: (class, default_kwargs)
    # 统一参数名: in_channels, out_channels
    "unet_attention": (UNetAttention, {"in_channels": 3, "out_channels": 1}),
    "unet_vgg":       (UNetVGG,       {"num_classes": 1, "backbone": "vgg", "pretrained": False}),
    "unet_resnet50":  (UNetVGG,       {"num_classes": 2, "backbone": "resnet50", "pretrained": False}),
    "deeplabv3plus":  (DeepLabV3Plus, {"in_channels": 3, "out_channels": 1}),
    # DeepLabV3+ RGB-D：使用早期融合层处理4通道输入
    "deeplabv3plus_rgbd": (DeepLabV3PlusRGBD, {"in_channels": 4, "out_channels": 1}),
    "deeplabv3plus_rgbd_geom": (DeepLabV3PlusRGBD, {"in_channels": 7, "out_channels": 1}),
    "segformer":      (SegFormer,      {"in_channels": 3, "num_classes": 1}),
    # 深度感知网络：RGB-D 4通道输入，多任务输出
    "depth_unet":     (DepthAwareUNet, {"in_channels": 4, "out_channels": 1}),
    # Depth UNet + ASPP：双分支RGB-D编码器 + ASPP多尺度模块
    "depth_unet_aspp": (DepthAwareUNetASPP, {"in_channels": 4, "out_channels": 1}),
    "depth_unet_aspp_geom": (DepthAwareUNetASPP, {"in_channels": 7, "out_channels": 1}),
    # 别名
    "unet":           (UNetAttention, {"in_channels": 3, "out_channels": 1}),
    "attention":      (UNetAttention, {"in_channels": 3, "out_channels": 1}),
    "deeplabv3+":     (DeepLabV3Plus, {"in_channels": 3, "out_channels": 1}),
    "rgbd":           (DeepLabV3PlusRGBD, {"in_channels": 4, "out_channels": 1}),
}


def list_models():
    """返回所有可用模型名称"""
    return list(_REGISTRY.keys())


def _translate_kwargs(cls, kwargs: dict) -> dict:
    """
    统一参数名映射。
    所有调用方使用统一的 in_channels / out_channels，
    这里翻译成各模型特定的参数名。
    """
    in_ch = kwargs.pop("in_channels", 3)
    out_ch = kwargs.pop("out_channels", 1)

    # 自动检测模型需要的参数名
    import inspect
    sig = inspect.signature(cls.__init__)
    param_names = list(sig.parameters.keys())

    translated = {}
    if "in_channels" in param_names:
        translated["in_channels"] = in_ch
    if "out_channels" in param_names:
        translated["out_channels"] = out_ch
    if "num_classes" in param_names:
        # out_channels -> num_classes，+1 是因为模型输出含背景类
        translated["num_classes"] = out_ch + 1
    if "in_ch" in param_names:
        translated["in_ch"] = in_ch
    if "num_classes" in param_names and "num_classes" not in translated:
        translated["num_classes"] = out_ch

    # 合并剩余 kwargs
    translated.update(kwargs)
    return translated


def build_model(name: str, **kwargs):
    """
    根据名称构建分割模型。

    参数:
        name: 模型名称 (不区分大小写)
        **kwargs: 统一参数名 in_channels, out_channels

    返回:
        torch.nn.Module
    """
    key = name.lower()
    if key not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise ValueError(
            f"Unknown model: '{name}'. Available: {available}"
        )

    cls, defaults = _REGISTRY[key]
    # defaults 基础 + kwargs 覆盖
    merged = {**defaults, **kwargs}
    # 翻译统一参数名 -> 模型特定参数名
    params = _translate_kwargs(cls, merged)
    return cls(**params)
