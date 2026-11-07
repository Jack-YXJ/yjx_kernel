"""只选择原题，不生成更小输入或从旧轨迹读取解法。"""
from pathlib import Path
import re

from baseline.config import KB, digest

def task(source_file):
    """按 KernelBench 仓库相对路径加载原题，由 level/题号生成稳定身份。"""
    match = (re.fullmatch(r"KernelBench/level([1-9]\d*)/([1-9]\d*)_[^/\\]+\.py", source_file)
             if isinstance(source_file, str) else None)
    if match is None:
        raise ValueError(f"题目路径须为 KernelBench/levelN/题号_名称.py：{source_file!r}")
    path = (KB / source_file).resolve()
    if not path.is_relative_to(KB.resolve()):
        raise ValueError(f"题目路径超出 KernelBench 仓库：{source_file!r}")
    if not path.is_file():
        raise ValueError(f"题目文件不存在：{source_file}")
    level, number = map(int, match.groups())
    source = path.read_bytes()
    return {"task_id": f"L{level}_P{number}", "number": number,
            "source_file": source_file,
            "reference_sha256": digest(source), "source": source.decode("utf-8")}


def initial_source(problem):
    # V0 为原题 PyTorch eager；正式提交仍必须提供 ModelNew。
    return problem["source"] + "\nModelNew = Model\n"


def construct_candidate(directory: Path, *, seed=42):
    """与官方 eval 的性能输入/初始化一致；profile 不实例化 reference。"""
    import torch
    from kernelbench.eval import (load_original_model_and_inputs,
        load_custom_model_with_tempfile, _process_input_tensor, set_seed)

    _, get_init_inputs, get_inputs = load_original_model_and_inputs(
        (directory / "reference.py").read_text(encoding="utf-8"), {})
    device = torch.device("cuda:0")
    set_seed(seed)
    init = [_process_input_tensor(x, device, "triton", torch.float32)
            for x in get_init_inputs()]
    cls, temporary = load_custom_model_with_tempfile(
        (directory / "kernel.py").read_text(encoding="utf-8"))
    set_seed(seed)
    model = cls(*init).to(device=device, dtype=torch.float32)
    set_seed(seed)
    inputs = [_process_input_tensor(x, device, "triton", torch.float32)
              for x in get_inputs()]
    return model, inputs, temporary
