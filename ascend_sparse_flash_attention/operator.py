import torch

from .kernel import attention


def sparse_flash_attention(
    query, key, value, sparseIndices, scaleValue, inputLayout="BSND", is_causal=False
):
    """Compute online attention over the supplied key positions."""
    tensors = (query, key, value, sparseIndices)
    if query.device.type != "npu" or any(x.device != query.device for x in tensors):
        raise ValueError("all inputs must be on the same Ascend NPU")
    if query.dtype not in (torch.float16, torch.bfloat16) or not (
        query.dtype == key.dtype == value.dtype
    ):
        raise TypeError("query, key and value must have a common FP16 or BF16 dtype")
    if sparseIndices.dtype != torch.int32:
        raise TypeError("sparseIndices must be int32")
    if inputLayout not in ("BSND", "BNSD") or any(x.ndim != 4 for x in tensors):
        raise ValueError("expected rank-four BSND or BNSD tensors")
    with torch.npu.device(query.device):
        if inputLayout == "BNSD":
            return attention(query, key, value, sparseIndices, scaleValue, is_causal)
        q, k, v, indices = (x.transpose(1, 2) for x in tensors)
        result = attention(q, k, v, indices, scaleValue, is_causal)
        return result.transpose(1, 2)
