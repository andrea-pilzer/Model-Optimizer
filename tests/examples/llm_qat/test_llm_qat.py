# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import pytest
from _test_utils.examples.run_command import run_example_command

# Mapping from backend name to accelerate config file
BACKEND_CONFIGS = {
    "fsdp2": "configs/accelerate/fsdp2.yaml",
    "ddp": "configs/accelerate/ddp.yaml",
    "deepspeed": "configs/accelerate/deepspeed.yaml",
}

# Backends that need gradient checkpointing
GRADIENT_CHECKPOINTING_BACKENDS = {"ddp", "deepspeed"}


# fmt: off
def _run_quantize(extra_cmd_args: list[str]):
    run_example_command(
        [
            "python", "quantize.py",
            "--dataset_config", "configs/dataset/blend_test.yaml",
            *extra_cmd_args,
        ],
        "llm_qat",
    )


def _run_train(extra_cmd_args: list[str], backend: str = "fsdp2"):
    config_file = BACKEND_CONFIGS[backend]
    gradient_args = (
        ["--gradient_checkpointing", "True"]
        if backend in GRADIENT_CHECKPOINTING_BACKENDS
        else []
    )
    run_example_command(
        [
            "accelerate", "launch",
            "--config-file", config_file,
            "train.py",
            "--dataset_config", "configs/dataset/blend_test.yaml",
            "--fsdp_transformer_layer_cls_to_wrap", "Qwen3DecoderLayer",
            "--num_train_epochs", "0.3",
            "--learning_rate", "1e-5",
            "--save_steps", "5",
            "--eval_steps", "5",
            "--train_samples", "256",
            "--eval_samples", "64",
            *gradient_args,
            *extra_cmd_args,
        ],
        "llm_qat",
        setup_free_port=True,
    )

@pytest.mark.parametrize("backend", [
    "fsdp2",
    "deepspeed",
    "ddp",
])
def test_qwen3_qat_nvfp4(tiny_qwen3_path, tmp_path, backend):
    ptq_output_dir = tmp_path / "ptq"
    qat_output_dir = tmp_path / "qat"

    # Step 1: Quantize
    _run_quantize(
        [
            "--model_name_or_path", tiny_qwen3_path,
            "--recipe", "general/ptq/nvfp4_default-fp8_kv",
            "--calib_size", "64",
            "--quantize_output_dir", str(ptq_output_dir),
        ],
    )

    # Step 2: QAT
    _run_train(
        [
            "--model_name_or_path", str(ptq_output_dir),
            "--do_train", "True",
            "--output_dir", str(qat_output_dir),
        ],
        backend=backend,
    )

def test_qwen3_lora_qat_nvfp4(tiny_qwen3_path, tmp_path):
    ptq_output_dir = tmp_path / "ptq"

    # Step 1: Quantize
    _run_quantize(
        [
            "--model_name_or_path", tiny_qwen3_path,
            "--recipe", "general/ptq/nvfp4_default-fp8_kv",
            "--calib_size", "64",
            "--quantize_output_dir", str(ptq_output_dir),
        ],
    )

    # Step 2: LoRA QAT
    _run_train(
        [
            "--model_name_or_path", str(ptq_output_dir),
            "--do_train", "True",
            "--lora", "True",
            "--output_dir", str(tmp_path / "lora_qat"),
        ],
        backend="fsdp2",
    )


@pytest.mark.parametrize("backend", [
    "fsdp2",
    "deepspeed",
])
def test_llama_qad_nvfp4(tiny_llama_path, tmp_path, backend):
    ptq_output_dir = tmp_path / "ptq"
    qad_output_dir = tmp_path / "qad"

    # Step 1: Quantize student
    _run_quantize(
        [
            "--model_name_or_path", tiny_llama_path,
            "--recipe", "general/ptq/nvfp4_default-fp8_kv",
            "--calib_size", "64",
            "--quantize_output_dir", str(ptq_output_dir),
        ],
    )

    # Step 2: QAD (quantization-aware distillation)
    _run_train(
        [
            "--model_name_or_path", str(ptq_output_dir),
            "--do_train", "True",
            "--output_dir", str(qad_output_dir),
            "--distill", "True",
            "--teacher_model", tiny_llama_path,
        ],
        backend=backend,
    )


def test_qwen3_qlora_nvfp4(tiny_qwen3_path, tmp_path):
    ptq_output_dir = tmp_path / "ptq"

    # Step 1: Quantize with compression for QLoRA
    _run_quantize(
        [
            "--model_name_or_path", tiny_qwen3_path,
            "--recipe", "general/ptq/nvfp4_default-fp8_kv",
            "--calib_size", "64",
            "--compress", "True",
            "--quantize_output_dir", str(ptq_output_dir),
        ],
    )

    # Step 2: QLoRA training
    _run_train(
        [
            "--model_name_or_path", str(ptq_output_dir),
            "--do_train", "True",
            "--lora", "True",
            "--output_dir", str(tmp_path / "qlora"),
        ],
        backend="ddp",
    )
