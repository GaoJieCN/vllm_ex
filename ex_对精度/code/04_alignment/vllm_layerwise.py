"""与第 5 节 Step 3b 配套。

本脚本: 用 vLLM 侧的 MLPForCausalLM 跑一次 forward，挂 hook 收集每层张量，
保存到 vllm_outputs.pt。

前置:
    1. vLLM 仓库里已经按"模型加载"章节添加了 vllm/model_executor/models/mlp.py
       和 registry.py 里的注册项。
    2. 已经运行 build_mlp_model.py 生成了 mlp_model/ 目录。

直接运行 (需 GPU + 已装 vLLM):
    python vllm_layerwise.py
"""
import torch
from vllm import LLM, SamplingParams


def get_pytorch_model(llm: LLM) -> torch.nn.Module:
    """从 vLLM 的 LLM 对象中钻进去拿到底层 PyTorch model。

    vLLM 不同版本路径可能略有差异；下面是 v1 engine + 单卡的常见写法。
    如果失败，可以先 print(dir(...)) 看看哪个属性合适。
    """
    engine = llm.llm_engine                # AsyncLLM / LLMEngine
    core = engine.engine_core              # EngineCore
    executor = core.model_executor         # Executor
    worker = executor.driver_worker        # 单卡情况下的 driver worker
    runner = worker.model_runner           # GPUModelRunner
    return runner.model                    # 真正的 nn.Module: MLPForCausalLM


def collect_vllm_outputs(model_dir: str, save_path: str) -> None:
    # "对精度三件套":
    #   dtype="float32"          → 跳出 dtype 差异
    #   enforce_eager=True       → 跳出 CUDA Graph 路径
    #   tensor_parallel_size=1   → 跳出分片张量问题
    llm = LLM(
        model=model_dir,
        dtype="float32",
        enforce_eager=True,
        tensor_parallel_size=1,
    )
    pytorch_model = get_pytorch_model(llm)
    print(f"[vLLM] 拿到 PyTorch model: {type(pytorch_model).__name__}")

    # 调试时可以打开下面这段看看 vLLM 一侧的 module 名字
    # for name, _ in pytorch_model.named_modules():
    #     print("    ", name)

    # 名字映射: vLLM 一侧 → 我们想用来比对的"统一名"（与 HF 一致）
    # MLPForCausalLM 的 self.model = MLPModel(...)，所以子层多一层 "model." 前缀
    # 注意: vLLM 的 MLPModel 里激活函数变量名叫 self.act（HF 里叫 self.relu）
    targets = {
        "model.embed_tokens": "embed_tokens",
        "model.fc1":          "fc1",
        "model.act":          "relu",
        "model.fc2":          "fc2",
    }

    captured: dict[str, torch.Tensor] = {}

    def make_hook(canonical_name: str):
        def hook(module, inputs, output):
            # vLLM 的 RowParallelLinear forward 返回 (output, bias) tuple，要拆包
            if isinstance(output, tuple):
                output = output[0]
            captured[canonical_name] = output.detach().clone().cpu()
        return hook

    handles = []
    for name, mod in pytorch_model.named_modules():
        if name in targets:
            handles.append(mod.register_forward_hook(make_hook(targets[name])))
    print(f"[vLLM] 已注册 {len(handles)} 个 forward hook")

    # 触发 forward: 直接传 prompt_token_ids，绕过 tokenizer
    sampling = SamplingParams(max_tokens=1, temperature=0.0)
    _ = llm.generate(
        prompt_token_ids=[[1, 2, 3, 4, 5, 6, 7, 8]],
        sampling_params=sampling,
    )

    for h in handles:
        h.remove()

    payload = {
        "input_ids":     torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long),
        "intermediates": captured,
    }
    torch.save(payload, save_path)
    print(f"[vLLM] 已保存到 {save_path}")
    for name, t in captured.items():
        print(f"[vLLM]   {name:<14s}.output shape = {tuple(t.shape)}")


if __name__ == "__main__":
    collect_vllm_outputs("./mlp_model", "./vllm_outputs.pt")
