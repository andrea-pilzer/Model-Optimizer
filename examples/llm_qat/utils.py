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

import gc
import types
from functools import partial

import torch
import transformers
from peft import LoraConfig, TaskType
from transformers import default_data_collator


def make_supervised_data_module(
    dataset_config: str,
    tokenizer: transformers.PreTrainedTokenizer,
    train_samples: int = 0,
    eval_samples: int = 0,
) -> dict:
    """Make dataset and collator for supervised fine-tuning.

    Loads a dataset blend from a YAML config file, tokenizes with distributed
    rank-sharding, and returns train/eval datasets with a data collator.

    Args:
        dataset_config: Path to a dataset blend YAML config file.
        tokenizer: HuggingFace tokenizer instance.
        train_samples: Override train_samples from config. 0 = use config value.
        eval_samples: Override eval_samples from config. 0 = use config value.
    """
    from dataset_utils import build_blend_dataset, load_blend_config

    config = load_blend_config(dataset_config)
    if train_samples > 0:
        config.train_samples = train_samples
    if eval_samples > 0:
        config.eval_samples = eval_samples

    max_length = getattr(tokenizer, "model_max_length", 4096)
    ds = build_blend_dataset(config, tokenizer, max_length)

    return {
        "train_dataset": ds["train"],
        "eval_dataset": ds["test"],
        "data_collator": default_data_collator,
    }


def get_lora_config():
    return LoraConfig(
        r=8,
        target_modules=[
            "q_proj",
            "o_proj",
            "k_proj",
            "v_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type=TaskType.CAUSAL_LM,
    )


def monkey_patch_training_step_to_fix_memory_leak(trainer):
    def new_func(original_f_name, trainer, *args, **kwargs):
        gc.collect()
        return getattr(trainer, original_f_name)(*args, **kwargs)

    for f_name in ["training_step", "prediction_step", "_load_best_model"]:
        setattr(trainer, "_original_" + f_name, getattr(trainer, f_name))
        setattr(
            trainer, f_name, types.MethodType(partial(new_func, "_original_" + f_name), trainer)
        )


def get_metrics_with_perplexity(metrics):
    """Add perplexity to the metrics."""
    if "eval_loss" in metrics:
        metrics["perplexity"] = float(torch.exp(torch.tensor(metrics["eval_loss"])))
    return metrics
