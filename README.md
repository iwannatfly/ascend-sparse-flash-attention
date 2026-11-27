# SparseFlashAttention

在昇腾 NPU 上按稀疏索引计算分组查询注意力。

## 昇腾实现

每个查询位置通过 `sparseIndices` 指定可访问的键。来自同一 KV 头的多个查询头共享这组索引，计算量随给定索引数变化。

- 在 NPU 上对索引排序。注意力内核过滤越界项、相邻重复项，并可叠加右下角对齐的因果掩码。
- 仅加载选中的键和值，在 Triton-Ascend 内核中分块完成点积、在线 Softmax 归一化与值加权。没有有效键的输出行为零。
- 将值维度分为最多 128 个元素的子块，限制片上缓冲占用。支持键和值的头维度不同，以及 `BSND`、`BNSD` 布局。

## 接口与使用

`sparse_flash_attention(query, key, value, sparseIndices, scaleValue, inputLayout="BSND", is_causal=False)` 支持 FP16、BF16 的 Q/K/V 和 INT32 稀疏索引。以 BSND 为例，索引形状为 `[批次, 查询长度, KV 头数, 每行索引数]`。

在已配置 CANN、PyTorch、torch_npu 和 Triton-Ascend 的昇腾 Linux 环境中，从仓库根目录安装。

```bash
python -m pip install --no-deps .
```

```python
import torch
import torch_npu
from ascend_sparse_flash_attention import sparse_flash_attention

q = torch.randn((1, 32, 4, 64), device="npu", dtype=torch.float16)
k = torch.randn((1, 64, 1, 64), device="npu", dtype=q.dtype)
v = k[..., :32]
indices = torch.arange(8, device="npu", dtype=torch.int32).view(1, 1, 1, 8)
indices = indices.expand(1, 32, 1, 8).contiguous()
y = sparse_flash_attention(q, k, v, indices, scaleValue=64**-0.5)
# 输出形状为 [1, 32, 4, 32]。
```

[布局与接口](ascend_sparse_flash_attention/operator.py) · [稀疏注意力内核](ascend_sparse_flash_attention/kernel.py) · [索引排序](ascend_sparse_flash_attention/sorting.py)


## 接口来源

算子接口来自 CANN Bench。仓库保留原始接口定义和随附许可。 [接口定义](spec/proto.yaml) · [上游版本](https://gitcode.com/cann/cann-bench/tree/be5b09b86dd25b9315d60c7d2ad9c6613d11d913/tasks/level4/sparse_flash_attention) · [许可证](LICENSE)
