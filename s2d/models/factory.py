"""One config-to-model mapping for training, evaluation and analysis."""
from s2d.models.sparse2dense import SparseToDense

IN_CHANNELS = {"rgb": 3, "d": 1, "rgbd": 4}


def build_model(cfg, pretrained=False):
    """按 Config 构造模型，训练 / 评估 / 分析共用这一处映射。

    所有模型字段（基础结构、TASK2 的 invalid-point / learned-upsample 消融、
    network-ablation 的 multiscale / skips / refiner）都由
    Config.model_kwargs 汇总，避免三处入口各自拼参数而漂移。
    """
    return SparseToDense(**cfg.model_kwargs(pretrained=pretrained))
