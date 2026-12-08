from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

TASK_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "L1_P47": {
        "task_id": "L1_P47",
        "family": "Reduction",
        "role": "train",
        "status": "active",
        "filename": "47_Sum_reduction_over_a_dimension.py",
        "relative_path": "level1/47_Sum_reduction_over_a_dimension.py",
        "sha256": "537d2ff381740bdb54b5208f82187564f6733a30df918edbbf7a49d64bef17ab",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned reference accepts positive rank-3 dense tensors, reducing dimension 1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P48": {
        "task_id": "L1_P48",
        "family": "Reduction",
        "role": "train",
        "status": "active",
        "filename": "48_Mean_reduction_over_a_dimension.py",
        "relative_path": "level1/48_Mean_reduction_over_a_dimension.py",
        "sha256": "5fedf7c91096731d6d0edf00ade5b31b835c07e39be159512446fb4479fd5b35",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned reference accepts positive rank-3 dense tensors, reducing dimension 1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P49": {
        "task_id": "L1_P49",
        "family": "Reduction",
        "role": "legacy_dev_exposed",
        "status": "active",
        "filename": "49_Max_reduction_over_a_dimension.py",
        "relative_path": "level1/49_Max_reduction_over_a_dimension.py",
        "sha256": "12982f0f62a711d355a4f037edff6b92581032bec387e5b40f3e0d8c384f9b9f",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned reference accepts positive rank-3 dense tensors, reducing dimension 1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P51": {
        "task_id": "L1_P51",
        "family": "Reduction",
        "role": "held_out",
        "status": "active",
        "filename": "51_Argmax_over_a_dimension.py",
        "relative_path": "level1/51_Argmax_over_a_dimension.py",
        "sha256": "d6a2057c4c95a9737985b2b8ffda23595f812557c26a2263fec8edd594c61fbe",
        "dtype": "float32",
        "output_dtype": "int64",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned KernelBench reference accepts positive rank-3 FP32 tensors, returning int64 argmax along dim=1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P52": {
        "task_id": "L1_P52",
        "family": "Reduction",
        "role": "held_out",
        "status": "active",
        "filename": "52_Argmin_over_a_dimension.py",
        "relative_path": "level1/52_Argmin_over_a_dimension.py",
        "sha256": "e1764caddce33679126f225b4da455a95978be85ccf79a372e3ef549ee35ba8f",
        "dtype": "float32",
        "output_dtype": "int64",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned KernelBench reference accepts positive rank-3 FP32 tensors, returning int64 argmin along dim=1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P53": {
        "task_id": "L1_P53",
        "family": "Reduction",
        "role": "held_out",
        "status": "active",
        "filename": "53_Min_reduction_over_a_dimension.py",
        "relative_path": "level1/53_Min_reduction_over_a_dimension.py",
        "sha256": "db0c4b3f62e99ffc3a2cacd10c919db886f49c6ec9d97b9fc1ce14ff1e0925a7",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [128, 4096, 4095],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1, 1], [2, 1, 33], [2, 33, 31], [2, 257, 33]],
        "legality": "Pinned KernelBench reference accepts positive rank-3 FP32 tensors, reducing min along dim=1.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P34": {
        "task_id": "L1_P34",
        "family": "Norm",
        "role": "train",
        "status": "disabled_compile_error",
        "filename": "34_InstanceNorm.py",
        "relative_path": "level1/34_InstanceNorm.py",
        "sha256": "2e0d8b3c14a731ba9051a7487949e6bcb52e36eee6b707499cdc670332aedcad",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [112, 64, 512, 512],
        "init_inputs": [64],
        "boundary_shapes": [[1, 2, 3, 5], [2, 4, 17, 33], [2, 8, 33, 65], [3, 16, 31, 37]],
        "legality": "Pinned KernelBench stateless InstanceNorm2d (affine=False, track_running_stats=False) on rank-4 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P36": {
        "task_id": "L1_P36",
        "family": "Norm",
        "role": "train",
        "status": "active",
        "filename": "36_RMSNorm_.py",
        "relative_path": "level1/36_RMSNorm_.py",
        "sha256": "8f6ee1b9ee212f3cee1069eff2b7935482713c99596b1024801868065e5a2b1d",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [112, 64, 512, 512],
        "init_inputs": [64],
        "boundary_shapes": [[1, 2, 3, 5], [2, 4, 17, 33], [2, 8, 33, 65], [3, 16, 31, 37]],
        "legality": "Pinned KernelBench stateless RMSNorm over dim=1 on rank-4 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P37": {
        "task_id": "L1_P37",
        "family": "Norm",
        "role": "train",
        "status": "active",
        "filename": "37_FrobeniusNorm_.py",
        "relative_path": "level1/37_FrobeniusNorm_.py",
        "sha256": "cf45f93a2a75102fdcc78a77833cbf6a2f40080fec5c7437ff1471b4092360ba",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [112, 64, 512, 512],
        "init_inputs": [],
        "boundary_shapes": [[1, 2, 3, 5], [2, 4, 17, 33], [2, 8, 33, 65], [3, 16, 31, 37]],
        "legality": "Pinned KernelBench stateless Frobenius normalization on rank-4 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P38": {
        "task_id": "L1_P38",
        "family": "Norm",
        "role": "train",
        "status": "active",
        "filename": "38_L1Norm_.py",
        "relative_path": "level1/38_L1Norm_.py",
        "sha256": "02d29f98ba28001a4274fe713bf0b985ffc088aef1e83581ad11e4dbe239dfda",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [32768, 65535],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "Pinned KernelBench stateless L1 normalization over dim=1 on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P39": {
        "task_id": "L1_P39",
        "family": "Norm",
        "role": "held_out",
        "status": "active",
        "filename": "39_L2Norm_.py",
        "relative_path": "level1/39_L2Norm_.py",
        "sha256": "fb8153fbe2a50679fcbbc3114f46c4157547138679fb6ecbabec0497e90a55c3",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [32768, 65535],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "Pinned KernelBench stateless L2 normalization over dim=1 on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P88": {
        "task_id": "L1_P88",
        "family": "Elementwise",
        "role": "train",
        "status": "active",
        "filename": "88_MinGPTNewGelu.py",
        "relative_path": "level1/88_MinGPTNewGelu.py",
        "sha256": "4c715023579e2edc7d7af2a6799ea6cb9ef1b9278670cfbe2d0e61d111003c4f",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [8192, 8192],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [3, 257], [5, 4095]],
        "legality": "Pinned KernelBench stateless multi-op MinGPTNewGelu on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P89": {
        "task_id": "L1_P89",
        "family": "Scan",
        "role": "train",
        "status": "active",
        "filename": "89_cumsum.py",
        "relative_path": "level1/89_cumsum.py",
        "sha256": "24eea19436dc41aa36ae3364b422d784c4f20175903f894e06beeb9cff15c02d",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [32768, 32768],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "Pinned KernelBench stateless cumulative sum along dim=1 on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P91": {
        "task_id": "L1_P91",
        "family": "Scan",
        "role": "train",
        "status": "active",
        "filename": "91_cumsum_reverse.py",
        "relative_path": "level1/91_cumsum_reverse.py",
        "sha256": "170f4bb30f01abdec9b149d78a816e66bdc93967253ade8244dca1b8372038fd",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [32768, 32768],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "Pinned KernelBench stateless reverse cumulative sum along dim=1 on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P92": {
        "task_id": "L1_P92",
        "family": "Scan",
        "role": "held_out",
        "status": "active",
        "filename": "92_cumsum_exclusive.py",
        "relative_path": "level1/92_cumsum_exclusive.py",
        "sha256": "ec1551c196130f5d7fae707f0750016c35b988e76aa3f1657da4347f463ced86",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [32768, 32768],
        "init_inputs": [1],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "Pinned KernelBench stateless exclusive cumulative sum along dim=1 on rank-2 FP32 tensor.",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P23": {
        "task_id": "L1_P23",
        "family": "Norm_Softmax",
        "role": "train",
        "status": "active_adapted",
        "filename": "23_Softmax.py",
        "relative_path": "level1/23_Softmax.py",
        "sha256": "c9fa418447f2d64d5aeb4763d817137c1cb5a6b411a580f0b6291a7b29301d75",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [4096, 393216],
        "proposed_adapted_shape": [64, 32768],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "KernelBench原题get_inputs为torch.rand(4096, 393216)，单张量6.44GiB，get_init_inputs为空列表。原题直接运行会导致内存暴涨。若采用[64, 32768]属于非原题adapted合同，必须显式声明且未获正式批准备案前禁止注册执行。",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P24": {
        "task_id": "L1_P24",
        "family": "Norm_Softmax",
        "role": "held_out",
        "status": "active_adapted",
        "filename": "24_LogSoftmax.py",
        "relative_path": "level1/24_LogSoftmax.py",
        "sha256": "2aa5cac0c12474ed17fad018fee6ccbb09ca7d200ece7981bb8a608200b81fb8",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [4096, 393216],
        "proposed_adapted_shape": [64, 32768],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [4, 257], [7, 1023]],
        "legality": "KernelBench原题get_inputs为torch.rand(4096, 393216)，单张量6.44GiB，get_init_inputs为空列表。若采用[64, 32768]属于非原题adapted合同，禁止作为原题合同注册运行。",
        "input_signature": "single_fp32_tensor",
    },
    "L1_P25": {
        "task_id": "L1_P25",
        "family": "Elementwise",
        "role": "train",
        "status": "active_adapted",
        "filename": "25_Swish.py",
        "relative_path": "level1/25_Swish.py",
        "sha256": "dbc25cc89be043065594c2882809b129a442af34ecdc280b9be2bc04597d653a",
        "dtype": "float32",
        "distribution": "torch.rand_cuda_uniform_0_1",
        "original_shape": [4096, 393216],
        "proposed_adapted_shape": [64, 32768],
        "init_inputs": [],
        "boundary_shapes": [[1, 1], [2, 33], [3, 257], [5, 4095]],
        "legality": "KernelBench原题get_inputs为torch.rand(4096, 393216)，单张量6.44GiB，get_init_inputs为空列表。若采用[64, 32768]属于非原题adapted合同，禁止作为原题合同注册运行。",
        "input_signature": "single_fp32_tensor",
    },
}

STANDARD_TOLERANCES: Dict[str, Dict[str, float]] = {
    "float64": {"atol": 1e-07, "rtol": 1e-07},
    "float32": {"atol": 0.0001, "rtol": 0.0001},
    "float16": {"atol": 0.01, "rtol": 0.01},
    "bfloat16": {"atol": 0.02, "rtol": 0.02},
    "int64": {"atol": 0.0, "rtol": 0.0},
    "int32": {"atol": 0.0, "rtol": 0.0},
    "bool": {"atol": 0.0, "rtol": 0.0},
}


def get_task_definition(task_id: str) -> Dict[str, Any]:
    if task_id not in TASK_DEFINITIONS:
        raise KeyError(f"Unknown task_id: {task_id}. Available: {sorted(TASK_DEFINITIONS.keys())}")
    return copy.deepcopy(TASK_DEFINITIONS[task_id])


def list_registered_tasks(include_disabled: bool = False) -> List[str]:
    if include_disabled:
        return sorted(TASK_DEFINITIONS.keys())
    return sorted(identifier for identifier, definition in TASK_DEFINITIONS.items()
                  if definition.get("status") in ("active", "active_adapted"))


def reference_path(task_id: str, base_dir: Optional[Path] = None) -> Path:
    task = get_task_definition(task_id)
    rel = Path(task["relative_path"])
    if base_dir is not None:
        return Path(base_dir) / rel
    return rel


def build_contract(task_id: str, eval_tier: str = "final") -> Dict[str, Any]:
    if task_id not in TASK_DEFINITIONS:
        raise ValueError(f"Unknown task_id: {task_id}. Must be in {sorted(TASK_DEFINITIONS.keys())}")
    task = TASK_DEFINITIONS[task_id]
    if task.get("status") not in ("active", "active_adapted"):
        raise ValueError(
            f"Task {task_id} status is '{task.get('status')}'. "
            "KernelBench原题尺寸为[4096, 393216]，未完成明确非原题合同批准备案前暂禁进入正式运行。"
        )
    if eval_tier not in ("inner", "final"):
        raise ValueError(f"eval_tier must be 'inner' or 'final', got: {eval_tier}")

    if eval_tier == "inner":
        random_trials = 2
        fresh_candidate_processes = 1
        warmup = 5
        measure = 25
    else:
        random_trials = 5
        fresh_candidate_processes = 2
        warmup = 10
        measure = 100

    input_rule = {
        "name": f"{task['family'].lower()}_{task_id.lower()}_v2",
        "dtype": task["dtype"],
        "distribution": task["distribution"],
        "original_shape": list(task.get("proposed_adapted_shape", task["original_shape"])),
        "init_inputs": list(task["init_inputs"]),
        "boundary_shapes": [list(shape) for shape in task["boundary_shapes"]],
        "legality": ("User-approved playbook adapted workload: single FP32 rank-2 tensor, "
                     "uniform [0,1], [64,32768], not original KernelBench workload."
                     if task.get("status") == "active_adapted" else task["legality"]),
        "references": {
            task["sha256"]: task_id,
        },
    }

    contract: Dict[str, Any] = {
        "contract_id": f"yjx-kernel-{task_id.lower()}-{eval_tier}-v2",
        "task_id": task_id,
        "eval_tier": eval_tier,
        "output_dtype": task.get("output_dtype", "float32"),
        "freeze_status": "registered_frozen",
        "schema_version": 2,
        "random_trials": random_trials,
        "fresh_candidate_processes": fresh_candidate_processes,
        "warmup": warmup,
        "measure": measure,
        "statistic": "median",
        "timing": "cuda_events_device_sync_before_end",
        "l2_flush_bytes": 268435456,
        "timed_shape": "adapted" if task.get("status") == "active_adapted" else "original",
        "candidate_aggregation": "independent_retest",
        "timing_input": "repeat_0_case_0_for_all_implementations",
        "compile": {"backend": "inductor", "mode": "default", "fullgraph": True},
        "allow_tf32": False,
        "finite_only": True,
        "require_runtime_audit": True,
        "isolation": "linux_bwrap_empty_root_v1",
        "process_timeout_seconds": 1800,
        "tolerances": copy.deepcopy(STANDARD_TOLERANCES),
        "input_rule": input_rule,
    }
    return contract
