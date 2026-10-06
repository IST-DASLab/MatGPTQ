"""vLLM plugin serving MatGPTQ checkpoints (pack_matgptq_for_vllm.py) through the kernel; SLICE_LEVEL picks the bitwidth."""
import os

import torch
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs

from matgptq_cuda.matgptq_linear import SERVABLE_BITWIDTHS, MatGPTQLinear


@register_quantization_config("matgptq_quant")
class MatGPTQConfig(QuantizationConfig):
    """An 8-bit MatGPTQ master checkpoint, sliced at load time and served by the kernel."""

    def __init__(self, bitwidth: int, group_size: int = 128, modules_to_not_convert: list[str] | None = None):
        super().__init__()
        if bitwidth not in SERVABLE_BITWIDTHS:
            raise ValueError(f"the kernel serves bitwidths {SERVABLE_BITWIDTHS}, not {bitwidth}")
        self.bitwidth = bitwidth
        self.group_size = group_size
        self.modules_to_not_convert = modules_to_not_convert or ["lm_head", "norm"]

    def get_name(self) -> str:
        return "matgptq_quant"

    def get_supported_act_dtypes(self) -> list:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "MatGPTQConfig":
        if int(config.get("master_bitwidth", 8)) != 8:
            raise ValueError("the kernel serves 8-bit masters only")
        if "inference_uniform_bitwidth" not in config:
            raise ValueError("this checkpoint predates pack_matgptq_for_vllm.py (lookahead slices, .scales); "
                             "re-quantize and pack it")
        packed = int(config["inference_uniform_bitwidth"])
        bitwidth = int(os.environ.get("SLICE_LEVEL", packed))
        if bitwidth != packed:
            # the weight sizes depend on the bitwidth, but vLLM's torch.compile cache key does
            # not see SLICE_LEVEL: a graph cached at another bitwidth would be reused and fail
            os.environ.setdefault("VLLM_DISABLE_COMPILE_CACHE", "1")
        print(f"[matgptq] serving {bitwidth}-bit slices of the 8-bit master")
        return cls(bitwidth, int(config.get("group_size", 128)), config.get("modules_to_not_convert"))

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if any(prefix.endswith(m) or f".{m}." in prefix for m in self.modules_to_not_convert):
            return UnquantizedLinearMethod()
        return MatGPTQLinearMethod(self)


class MatGPTQLinearMethod(LinearMethodBase):

    def __init__(self, config: MatGPTQConfig):
        super().__init__()
        self.config = config

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        rows, cols = sum(output_partition_sizes), input_size_per_partition
        groups = 1 if self.config.group_size == -1 else cols // self.config.group_size
        layer.register_parameter("qweight", ModelWeightParameter(
            data=torch.empty(rows, cols, dtype=torch.uint8), input_dim=1, output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader")))
        for name in ("q_coeff", "zero"):
            p = Parameter(torch.empty(rows, groups, dtype=torch.float16), requires_grad=False)
            set_weight_attrs(p, {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "pack_factor": 1}
                             | extra_weight_attrs)
            layer.register_parameter(name, p)
        perm = Parameter(torch.empty(cols, dtype=torch.int32), requires_grad=False)
        set_weight_attrs(perm, {"input_dim": 0} | extra_weight_attrs)
        layer.register_parameter("perm", perm)

    def process_weights_after_loading(self, layer) -> None:
        bits, dtype = self.config.bitwidth, layer.params_dtype
        scale, zero, perm = layer.q_coeff.data.to(dtype), layer.zero.data, layer.perm.data.long()
        zeros = None if bool((zero == 128).all()) else zero
        layer.matgptq = MatGPTQLinear(layer.qweight.data >> (8 - bits), scale, bits, self.config.group_size, zeros)
        if perm.max() >= len(perm):  # a tensor-parallel shard holds global indices no local gather can use
            raise ValueError("the MatGPTQ kernel plugin supports tensor_parallel_size=1 only")
        identity = torch.equal(perm, torch.arange(len(perm), device=perm.device))
        layer.matgptq_perm = None if identity else Parameter(perm, requires_grad=False)
        for name in ("qweight", "q_coeff", "zero", "perm"):
            delattr(layer, name)

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if layer.matgptq_perm is not None:
            x2 = x2[:, layer.matgptq_perm]
        y = layer.matgptq(x2).view(*x.shape[:-1], -1)
        if bias is not None:
            y += bias
        return y
