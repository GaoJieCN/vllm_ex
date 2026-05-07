# 配套代码索引

本章所有可运行示例。建议**按目录顺序**学习，每个目录都对应一节文档。

```
code/
├── 01_metrics/                    # \u4e0e\u300a02_metrics.md\u300b\u914d\u5957
│   ├── allclose_demo.py           #   torch.allclose \u7684\u624b\u628a\u624b\u4f8b\u5b50
│   └── error_metrics.py           #   4 \u4e2a\u8bef\u5dee\u6307\u6807\u7684\u5b9e\u73b0\u4e0e\u9a8c\u8bc1
│
├── 02_reference/                  # \u4e0e\u300a03_reference_setup.md\u300b\u914d\u5957
│   └── run_hf_reference.py        #   \u7528 HuggingFace \u8dd1\u53c2\u8003\uff0c\u4fdd\u5b58 logits/hidden_states
│
├── 03_hooks/                      # \u4e0e\u300a04_hooks_layerwise.md\u300b\u914d\u5957
│   ├── basic_hook.py              #   \u6700\u5c0f forward hook \u4f8b\u5b50
│   └── named_hooks.py             #   LayerwiseRecorder \u5de5\u5177\u7c7b + demo
│
└── 04_alignment/                  # \u4e0e\u300a05_practice_align_mlp.md\u300b\u914d\u5957
    ├── build_mlp_model.py         #   1. \u6784\u9020 MLP \u6a21\u578b\u5e76\u4fdd\u5b58\u4e3a HF \u683c\u5f0f
    ├── hf_layerwise.py            #   2. HF \u4fa7\u8dd1\u5e76\u6536\u96c6\u6bcf\u5c42\u5f20\u91cf
    ├── vllm_layerwise.py          #   3. vLLM \u4fa7\u8dd1\u5e76\u6536\u96c6\u6bcf\u5c42\u5f20\u91cf
    └── compare_layerwise.py       #   4. \u6bd4\u5bf9\u4e24\u8fb9\u4e2d\u95f4\u5f20\u91cf
```

## \u5feb\u901f\u8d77\u6b65

```bash
# 0. \u4f9d\u8d56
pip install torch transformers safetensors numpy

# 1. \u5148\u770b\u61c2\u6307\u6807
python code/01_metrics/allclose_demo.py
python code/01_metrics/error_metrics.py

# 2. \u770b\u61c2 forward hook
python code/03_hooks/basic_hook.py
python code/03_hooks/named_hooks.py

# 3. \u8dd1\u4e00\u904d\u5b8c\u6574\u7684\u7aef\u5230\u7aef\u5bf9\u7cbe\u5ea6\uff08\u9700\u5728\u88c5\u4e86 vLLM \u7684\u73af\u5883\u4e2d\uff09
cd code/04_alignment
python build_mlp_model.py
python hf_layerwise.py
python vllm_layerwise.py        # \u9700 GPU
python compare_layerwise.py
```

> `code/02_reference/run_hf_reference.py` \u662f\u4e3a\u300a\u771f\u5b9e\u5927\u6a21\u578b\u300b\uff08\u5982 Qwen3\uff09\u51c6\u5907\u7684\u53c2\u8003\u8f93\u51fa\u811a\u672c\uff0c\u5728 04_alignment \u7684 MLP \u4f8b\u5b50\u91cc\u4e0d\u9700\u8981\u7528\u3002\u5b83\u4f5c\u4e3a "\u4f60\u4ee5\u540e\u53d1\u5e03\u81ea\u5df1\u63a5\u5165\u7684\u6a21\u578b\u65f6"\u7684\u6a21\u677f\u3002

## \u8bbe\u8ba1\u539f\u5219

- \u6240\u6709\u4ee3\u7801\u90fd\u662f**\u72ec\u7acb\u53ef\u8fd0\u884c**\uff0c\u4e0d\u9700\u8981\u989d\u5916\u914d\u7f6e\u3002
- \u6240\u6709\u4ee3\u7801\u6ce8\u91ca\u5747\u4e3a\u4e2d\u6587\u3002
- \u6bcf\u4e2a\u811a\u672c\u9876\u90e8\u90fd\u6709 docstring \u8bf4\u660e\u672c\u6587\u4ef6\u662f\u5e72\u4ec0\u4e48\u7684\u3001\u4e0e\u54ea\u4e00\u8282\u6587\u6863\u914d\u5957\u3002
