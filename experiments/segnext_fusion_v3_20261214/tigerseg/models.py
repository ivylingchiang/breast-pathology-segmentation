import segmentation_models_pytorch as smp


def build_model(config, pretrained=True):
    architecture = config["architecture"]
    if architecture == "phikon_v2_upernet":
        from .pfm_models import PhikonV2AdapterUPerNet
        return PhikonV2AdapterUPerNet(config, pretrained=pretrained and bool(config.get("encoder_weights", True)))
    if architecture == "dual_scale_phikon_v2":
        from .pfm_models import DualScalePhikonUPerNet
        return DualScalePhikonUPerNet(config, pretrained=pretrained and bool(config.get("encoder_weights", True)))
    if architecture == "multi_scale_phikon_v2":
        from .pfm_models import MultiScalePhikonUPerNet
        return MultiScalePhikonUPerNet(config, pretrained=pretrained and bool(config.get("encoder_weights", True)))
    if architecture in {"timm_pathology_upernet", "dual_scale_timm_upernet"}:
        from .pfm_models import TimmPathologyUPerNet
        return TimmPathologyUPerNet(config, pretrained=pretrained and bool(config.get("encoder_weights", True)))
    if architecture == "class_probability_fusion":
        from .fusion import ClassProbabilityFusion, fusion_layout
        fusion_layout(config)
        return ClassProbabilityFusion([build_model(c, pretrained=False) for c in config["member_configs"]], config)
    if architecture == "segnext_context":
        from .segnext import SegNeXtContext
        return SegNeXtContext(config, pretrained=pretrained and bool(config.get("encoder_weights")))
    if architecture == "nnunet2d":
        from .research_models import NNUNet2D
        if config.get("encoder_weights"):
            raise ValueError("The nnU-Net course adapter trains from scratch; encoder_weights must be null")
        return NNUNet2D(config)
    if architecture == "dual_scale_unet":
        from .research_models import DualScaleUNet
        return DualScaleUNet(config, pretrained=pretrained)
    if architecture == "segnext_small":
        from .segnext import SegNeXtSmall
        return SegNeXtSmall(pretrained=pretrained and bool(config.get("encoder_weights")))
    if config["architecture"] in {"biototem_van", "van_upernet", "aivis_uper", "probability_ensemble"}:
        from .competition_models import BiototemVAN, AivisSegmentation, ProbabilityEnsemble
        if config["architecture"] in {"biototem_van", "van_upernet"}:
            return BiototemVAN(pretrained and bool(config["encoder_weights"]),
                               standard_uper=config["architecture"] == "van_upernet")
        if config["architecture"] == "aivis_uper":
            return AivisSegmentation(pretrained and bool(config["encoder_weights"]))
        if any(c["architecture"] in {"probability_ensemble", "class_probability_fusion"} for c in config["member_configs"]):
            raise ValueError("Nested ensembles are unsupported")
        scales = {c.get("context_scale", 1) for c in config["member_configs"]}
        if len(scales) != 1 or config.get("context_scale", 1) not in scales:
            raise ValueError("Ensemble members must use the same context_scale/input signature")
        return ProbabilityEnsemble([build_model(c, pretrained=False) for c in config["member_configs"]])
    kwargs = dict(
        encoder_name=config["encoder"],
        encoder_weights=config["encoder_weights"] if pretrained else None,
        in_channels=3,
        classes=4,
        activation=None,
    )
    if config["architecture"] == "unet":
        return smp.Unet(**kwargs)
    if config["architecture"] == "deeplabv3plus":
        return smp.DeepLabV3Plus(**kwargs, encoder_output_stride=16)
    if config["architecture"] == "unetplusplus":
        return smp.UnetPlusPlus(**kwargs)
    if config["architecture"] == "fpn":
        return smp.FPN(**kwargs)
    if config["architecture"] == "segformer":
        return smp.Segformer(**kwargs)
    raise ValueError(f"Unknown architecture: {config['architecture']}")
