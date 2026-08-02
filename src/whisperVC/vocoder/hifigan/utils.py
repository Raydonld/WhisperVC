from torch.nn.utils import weight_norm


def init_weights(module, mean: float = 0.0, std: float = 0.01) -> None:
    if "Conv" in module.__class__.__name__:
        module.weight.data.normal_(mean, std)


def apply_weight_norm(module) -> None:
    if "Conv" in module.__class__.__name__:
        weight_norm(module)


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)
