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

"""Dataset blend utilities for QAT/QAD training.

Provides YAML-driven dataset blending with:
- Multiple dataset sources with configurable ratios
- Chat tokenization via apply_chat_template (correct assistant-only label masking)
- Pretrain tokenization for plain text datasets
- Distributed rank-aware loading and tokenization with disk caching
- Multi-process tokenization via ``num_proc`` (scales with local GPU count)
- Streaming dataset loading to avoid full downloads

Usage as standalone CLI (pre-tokenize and cache):

    python dataset_utils.py \\
        --config configs/dataset/blend.yaml \\
        --tokenizer meta-llama/Llama-3.1-8B-Instruct \\
        --max_length 4096

Schema reference: See configs/dataset/README.md
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import datasets
import torch
import yaml
from transformers.trainer_pt_utils import LabelSmoother

from modelopt.torch.utils import print_rank_0
from modelopt.torch.utils.distributed import DistributedProcessGroup

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

IGNORE_TOKEN_ID = LabelSmoother.ignore_index


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DatasetSourceConfig:
    """Configuration for a single dataset source in a blend.

    See configs/dataset/README.md for full schema.
    """

    hf_path: str
    ratio: float
    split: str | dict[str, float] = ""
    dataset_kwargs: dict = field(default_factory=dict)
    apply_chat_template: bool = True
    chat_key: str = "messages"
    category: str = ""

    def __post_init__(self):
        if not self.split:
            raise ValueError(f"{self.hf_path}: 'split' is required")


@dataclass
class BlendConfig:
    """Top-level configuration for a dataset blend.

    See configs/dataset/README.md for full schema.
    """

    train_samples: int
    eval_samples: int
    cache_dir: str = ""
    shuffle: bool = True
    shuffle_buffer: int = 10000
    num_proc: int = 16
    sources: list[DatasetSourceConfig] = field(default_factory=list)


@dataclass
class ParallelConfig:
    """Parallelism strategy for dataset processing.

    Combines distributed rank-level sharding with intra-rank multi-process
    tokenization via ``num_proc``. The ``effective_num_proc`` property auto-scales
    workers per rank based on ``local_world_size`` to avoid CPU over-subscription.
    """

    num_proc: int = 16
    rank: int = 0
    world_size: int = 1

    @property
    def local_world_size(self) -> int:
        """Ranks on this node (from ``LOCAL_WORLD_SIZE`` env var set by torchrun/SLURM)."""
        lws = os.environ.get("LOCAL_WORLD_SIZE")
        if lws:
            return int(lws)
        if self.is_distributed:
            print_rank_0(
                f"WARNING: LOCAL_WORLD_SIZE not set in distributed mode. "
                f"Falling back to global world_size={self.world_size} (assumes single node)."
            )
            return self.world_size  # conservative: avoids over-subscription
        return 1

    @property
    def effective_num_proc(self) -> int | None:
        """Workers per rank, scaled by local (per-node) rank count.

        Returns ``None`` when sequential processing is appropriate (``num_proc <= 1``
        after scaling), which tells HF ``datasets.map()`` to use the main process.
        """
        lws = self.local_world_size
        n = max(1, self.num_proc // lws) if lws > 1 else self.num_proc
        return n if n > 1 else None

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_blend_config(config_path: str) -> BlendConfig:
    """Parse a dataset blend YAML file into a :class:`BlendConfig`."""
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    sources = [DatasetSourceConfig(**s) for s in raw.pop("sources", [])]
    return BlendConfig(**raw, sources=sources)


def _normalize_ratios(sources: list[DatasetSourceConfig]) -> list[float]:
    """Return normalized ratio weights summing to 1.0."""
    total = sum(s.ratio for s in sources)
    if total <= 0:
        raise ValueError("Sum of source ratios must be > 0")
    return [s.ratio / total for s in sources]


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------


def _is_dist_initialized() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _dist_rank_world() -> tuple[int, int]:
    if not _is_dist_initialized():
        return 0, 1
    return torch.distributed.get_rank(), torch.distributed.get_world_size()


def _barrier():
    if _is_dist_initialized():
        torch.distributed.barrier()


# ---------------------------------------------------------------------------
# Tokenization functions
# ---------------------------------------------------------------------------


def make_chat_tokenize_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    chat_key: str = "messages",
):
    """Create a tokenize function for chat datasets using ``apply_chat_template``.

    Uses ``return_assistant_tokens_mask=True`` so that only assistant tokens
    contribute to the training loss.
    """

    def tokenize(sample):
        messages = sample.get(chat_key)
        if not messages:
            # Return a skip-able sample (all tokens masked)
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            return {
                "input_ids": [pad_id] * max_length,
                "attention_mask": [0] * max_length,
                "labels": [IGNORE_TOKEN_ID] * max_length,
            }

        try:
            result = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )
        except Exception as e:
            print_rank_0(f"WARNING: Failed to tokenize sample: {e}. Skipping.")
            pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
            return {
                "input_ids": [pad_id] * max_length,
                "attention_mask": [0] * max_length,
                "labels": [IGNORE_TOKEN_ID] * max_length,
            }

        input_ids = result["input_ids"]
        assistant_masks = result["assistant_masks"]
        labels = [tid if mask else IGNORE_TOKEN_ID for tid, mask in zip(input_ids, assistant_masks)]
        return {
            "input_ids": input_ids,
            "attention_mask": result["attention_mask"],
            "labels": labels,
        }

    return tokenize


def make_pretrain_tokenize_fn(
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
):
    """Create a tokenize function for plain text (pretraining-style).

    All non-padding tokens are trainable (labels = input_ids).
    """

    def tokenize(sample):
        text = sample.get("text", "")
        if not text:
            # Try common fallbacks
            text = sample.get("article", "") or sample.get("content", "")

        input_ids = tokenizer.encode(text, add_special_tokens=True)[:max_length]
        cur_len = len(input_ids)

        pad_token = tokenizer.pad_token_id or tokenizer.eos_token_id
        if pad_token is None:
            raise ValueError("Tokenizer must provide either pad_token_id or eos_token_id")

        attention_mask = [1] * cur_len + [0] * (max_length - cur_len)
        labels = list(input_ids) + [IGNORE_TOKEN_ID] * (max_length - cur_len)
        input_ids = list(input_ids) + [pad_token] * (max_length - cur_len)

        return {
            "input_ids": input_ids[:max_length],
            "attention_mask": attention_mask[:max_length],
            "labels": labels[:max_length],
        }

    return tokenize


# ---------------------------------------------------------------------------
# Dataset loading (streaming, rank-aware)
# ---------------------------------------------------------------------------


def _parse_split_spec(split_spec: str | dict[str, float]) -> dict[str, float]:
    """Parse a split specification into {split_name: weight} dict.

    Examples:
        "train"          -> {"train": 1.0}
        "code,math,stem" -> {"code": 1.0, "math": 1.0, "stem": 1.0}
        {code: 3, math: 2} -> {"code": 3.0, "math": 2.0}
    """
    if isinstance(split_spec, dict):
        return {k: float(v) for k, v in split_spec.items()}
    parts = [p.strip() for p in str(split_spec).split(",") if p.strip()]
    return dict.fromkeys(parts, 1.0)


def _stream_samples(
    hf_path: str,
    split_name: str,
    num_samples: int,
    shuffle: bool,
    shuffle_buffer: int,
    rank: int = 0,
    world_size: int = 1,
    dataset_kwargs: dict | None = None,
) -> list[dict]:
    """Stream this rank's portion of ``num_samples`` from a single split.

    When ``world_size > 1``, each rank loads only its shard of the data:
    - Local datasets: O(1) random access via ``select()``
    - Streaming datasets: ``skip(offset).take(per_rank)`` (skips without storing)
    """
    per_rank = num_samples // world_size
    offset = rank * per_rank
    if rank == world_size - 1:
        per_rank = num_samples - offset  # last rank gets remainder

    is_local = os.path.exists(hf_path)
    t0 = time.time()

    if is_local:
        print_rank_0(f"\tLoading local dataset {hf_path}...")
        ds = datasets.load_from_disk(hf_path)
        if isinstance(ds, datasets.DatasetDict):
            ds = ds[split_name]
        if shuffle:
            ds = ds.shuffle(seed=42)
        end = min(offset + per_rank, len(ds))
        result = list(ds.select(range(offset, end)))
        print_rank_0(f"\tFetched {len(result)} samples in {time.time() - t0:.1f}s")
        return result

    print_rank_0(f"\tStreaming {hf_path} [{split_name}]...")
    load_kwargs: dict = {"split": split_name, "streaming": True}
    load_kwargs.update(dataset_kwargs or {})
    ds = datasets.load_dataset(hf_path, **load_kwargs)
    if shuffle:
        ds = ds.shuffle(seed=42, buffer_size=shuffle_buffer)
    print_rank_0(f"\tFetching {per_rank} samples (rank {rank})...")
    try:
        result = list(ds.skip(offset).take(per_rank))
    except (TypeError, ValueError, Exception) as e:
        print_rank_0(
            f"\tWARNING: Failed to stream {hf_path} [{split_name}]: {e}. Skipping this split."
        )
        return []
    print_rank_0(f"\tFetched {len(result)} samples in {time.time() - t0:.1f}s")
    return result


def _load_source_samples(
    source: DatasetSourceConfig,
    num_samples: int,
    shuffle: bool,
    shuffle_buffer: int,
    rank: int = 0,
    world_size: int = 1,
) -> list[dict]:
    """Load raw samples from a single source (all splits combined), rank-aware."""
    split_weights = _parse_split_spec(source.split)
    total_weight = sum(split_weights.values())

    all_samples = []
    remaining = num_samples
    split_items = list(split_weights.items())

    for i, (split_name, weight) in enumerate(split_items):
        if i == len(split_items) - 1:
            n = remaining  # last split gets the remainder
        else:
            n = max(1, round(weight / total_weight * num_samples))
            remaining -= n

        samples = _stream_samples(
            source.hf_path,
            split_name,
            n,
            shuffle,
            shuffle_buffer,
            rank,
            world_size,
            dataset_kwargs=source.dataset_kwargs,
        )
        print_rank_0(
            f"  {source.hf_path} [{split_name}]: requested {n}, got {len(samples)}"
            f" (rank {rank}/{world_size})"
        )
        all_samples.extend(samples)

    return all_samples


# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

_dataset_cache: dict[str, datasets.DatasetDict] = {}


def _build_cache_path(config: BlendConfig, tokenizer_name: str, max_length: int) -> str:
    """Build a deterministic cache path for the blend config."""
    if config.cache_dir:
        base = config.cache_dir
    else:
        base = tempfile.gettempdir()

    # Hash key from config signature
    sig = f"{tokenizer_name}|{max_length}|{config.train_samples}|{config.eval_samples}"
    for s in config.sources:
        sig += f"|{s.hf_path}|{s.ratio}|{s.split}|{s.dataset_kwargs}"
    cache_key = hashlib.sha1(sig.encode()).hexdigest()[:12]

    tok_name = tokenizer_name.replace("/", "_")
    return os.path.join(
        base,
        f"llm_qat_{tok_name}_train{config.train_samples}_eval{config.eval_samples}_{cache_key}",
    )


def _is_non_empty_dir(path: str) -> bool:
    return os.path.isdir(path) and bool(os.listdir(path))


def _load_cached_dataset(cache_path: str) -> datasets.DatasetDict | None:
    """Try to load from in-memory or disk cache. Returns ``None`` if not cached."""
    if cache_path in _dataset_cache:
        print_rank_0(f"Using in-memory cached dataset: {cache_path}")
        return _dataset_cache[cache_path]

    if _is_non_empty_dir(cache_path):
        if os.path.exists(os.path.join(cache_path, "dataset_dict.json")):
            print_rank_0(f"Using disk-cached dataset: {cache_path}")
            _dataset_cache[cache_path] = datasets.load_from_disk(cache_path)
            return _dataset_cache[cache_path]

    return None


# ---------------------------------------------------------------------------
# Helper: concatenate dataset parts
# ---------------------------------------------------------------------------

_EMPTY_TOKENIZED = {"input_ids": [], "attention_mask": [], "labels": []}


def _concat_parts(parts: list[datasets.Dataset]) -> datasets.Dataset:
    """Concatenate non-empty dataset parts, returning an empty dataset if all are empty."""
    non_empty = [p for p in parts if len(p) > 0]
    if not non_empty:
        return datasets.Dataset.from_dict(_EMPTY_TOKENIZED)
    if len(non_empty) == 1:
        return non_empty[0]
    return datasets.concatenate_datasets(non_empty)


# ---------------------------------------------------------------------------
# Helper: load all source samples (rank-aware)
# ---------------------------------------------------------------------------


def _load_all_source_samples(
    config: BlendConfig,
    norm_ratios: list[float],
    parallel: ParallelConfig,
) -> tuple[list[dict], list[dict], list[tuple[int, int]]]:
    """Load raw samples from all sources for this rank.

    Returns:
        (rank_train_samples, rank_eval_samples, source_counts) where
        ``source_counts[i] = (n_train, n_eval)`` for indexing into the flat lists.
    """
    total = config.train_samples + config.eval_samples

    all_train: list[dict] = []
    all_eval: list[dict] = []
    source_counts: list[tuple[int, int]] = []

    print_rank_0(f"Loading {len(config.sources)} sources into blend...")

    num_sources = len(config.sources)
    for idx, (source, norm_ratio) in enumerate(zip(config.sources, norm_ratios), 1):
        # Global counts for this source
        source_total = max(1, round(norm_ratio * total))
        source_train = max(1, round(norm_ratio * config.train_samples))

        cat_label = f" [{source.category}]" if source.category else ""
        print_rank_0(
            f"Source [{idx}/{num_sources}]: {source.hf_path}{cat_label}"
            f" (ratio={norm_ratio:.3f}, n={source_total})"
        )

        # Stream combined samples, then split into train/eval per rank's portion
        train_ratio = source_train / source_total if source_total > 0 else 0.8
        samples = _load_source_samples(
            source,
            source_total,
            config.shuffle,
            config.shuffle_buffer,
            parallel.rank,
            parallel.world_size,
        )
        n_train = max(1, round(train_ratio * len(samples)))
        actual_train = samples[:n_train]
        actual_eval = samples[n_train:]

        all_train.extend(actual_train)
        all_eval.extend(actual_eval)
        source_counts.append((len(actual_train), len(actual_eval)))

    local_counts = (len(all_train), len(all_eval))
    group = DistributedProcessGroup(group=None)
    total_train, total_eval = DistributedProcessGroup.get_dist_syncd_obj(
        local_counts, group, op=lambda objs: (sum(t for t, _ in objs), sum(e for _, e in objs))
    )
    print_rank_0(f"Total raw samples: train={total_train}, eval={total_eval}")
    return all_train, all_eval, source_counts


# ---------------------------------------------------------------------------
# Helper: tokenize a single source split
# ---------------------------------------------------------------------------


def _tokenize_source_split(
    source: DatasetSourceConfig,
    raw_samples: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    parallel: ParallelConfig,
) -> datasets.Dataset:
    """Tokenize raw samples for a single source and split.

    Data is already rank-specific (loaded by ``_load_all_source_samples``),
    so no sharding is needed here. Uses ``parallel.effective_num_proc`` for
    multi-process tokenization.
    """
    if source.apply_chat_template:
        tokenize_fn = make_chat_tokenize_fn(tokenizer, max_length, chat_key=source.chat_key)
    else:
        tokenize_fn = make_pretrain_tokenize_fn(tokenizer, max_length)

    ds = datasets.Dataset.from_list(raw_samples)
    if len(ds) == 0:
        return datasets.Dataset.from_dict(_EMPTY_TOKENIZED)

    print_rank_0(
        f"\tTokenizing {len(raw_samples)} samples (num_proc={parallel.effective_num_proc})..."
    )
    return ds.map(
        tokenize_fn,
        remove_columns=list(ds.features),
        num_proc=parallel.effective_num_proc,
        desc=f"Tokenizing {source.hf_path} rank {parallel.rank}/{parallel.world_size}",
    )


# ---------------------------------------------------------------------------
# Helper: merge distributed shards
# ---------------------------------------------------------------------------


def _merge_distributed_shards(
    cache_path: str,
    local_train: datasets.Dataset,
    local_eval: datasets.Dataset,
    parallel: ParallelConfig,
) -> datasets.DatasetDict:
    """Save per-rank tokenized data, merge on rank 0, and return the full dataset.

    Each rank saves its local data to a temp directory. Rank 0 loads all shards
    (using thread-parallel I/O) and merges them into the final cache.
    """
    print_rank_0(f"\tSaving rank {parallel.rank} data to disk...")
    temp_dir = os.path.join(cache_path, "temp")
    rank_path = os.path.join(temp_dir, f"rank_{parallel.rank}")
    os.makedirs(rank_path, exist_ok=True)
    datasets.DatasetDict({"train": local_train, "test": local_eval}).save_to_disk(rank_path)

    _barrier()

    # Rank 0: merge all ranks with thread-parallel loading
    if parallel.rank == 0:

        def load_rank(r: int) -> datasets.DatasetDict:
            return datasets.load_from_disk(os.path.join(temp_dir, f"rank_{r}"))

        print_rank_0(f"\tMerging {parallel.world_size} shards...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, parallel.world_size)) as pool:
            all_shards = list(pool.map(load_rank, range(parallel.world_size)))

        merged = {
            split: _concat_parts([s[split] for s in all_shards]) for split in ["train", "test"]
        }
        result = datasets.DatasetDict(merged)
        result.save_to_disk(cache_path)

        shutil.rmtree(temp_dir, ignore_errors=True)
        print_rank_0(
            f"Cached blended dataset to {cache_path}"
            f" (train={len(merged['train'])}, eval={len(merged['test'])})"
        )

    _barrier()

    return datasets.load_from_disk(cache_path)


# ---------------------------------------------------------------------------
# Core: build blended dataset
# ---------------------------------------------------------------------------


def build_blend_dataset(
    config: BlendConfig,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
) -> datasets.DatasetDict:
    """Build a blended, tokenized dataset from a :class:`BlendConfig`.

    Returns a ``DatasetDict`` with ``"train"`` and ``"test"`` splits.
    """
    tokenizer_name = getattr(tokenizer, "name_or_path", "unknown")
    cache_path = _build_cache_path(config, tokenizer_name, max_length)

    cached = _load_cached_dataset(cache_path)
    if cached is not None:
        return cached

    rank, world_size = _dist_rank_world()
    parallel = ParallelConfig(num_proc=config.num_proc, rank=rank, world_size=world_size)

    if rank == 0:
        os.makedirs(cache_path, exist_ok=True)
    _barrier()

    norm_ratios = _normalize_ratios(config.sources)
    all_train, all_eval, source_counts = _load_all_source_samples(config, norm_ratios, parallel)

    print_rank_0(f"Tokenizing {len(config.sources)} sources...")
    train_parts: list[datasets.Dataset] = []
    eval_parts: list[datasets.Dataset] = []
    offset_t, offset_e = 0, 0

    for source, (nt, ne) in zip(config.sources, source_counts):
        for split_name, samples, parts in [
            ("train", all_train[offset_t : offset_t + nt], train_parts),
            ("test", all_eval[offset_e : offset_e + ne], eval_parts),
        ]:
            if samples:
                parts.append(
                    _tokenize_source_split(source, samples, tokenizer, max_length, parallel)
                )
        offset_t += nt
        offset_e += ne

    local_train = _concat_parts(train_parts)
    local_eval = _concat_parts(eval_parts)

    print_rank_0("Merging distributed shards...")
    result = _merge_distributed_shards(cache_path, local_train, local_eval, parallel)
    _dataset_cache[cache_path] = result
    return result


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------


def main():
    import argparse

    import transformers

    parser = argparse.ArgumentParser(description="Pre-tokenize and cache a dataset blend.")
    parser.add_argument("--config", required=True, help="Path to dataset blend YAML config")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer name or path")
    parser.add_argument("--max_length", type=int, default=4096, help="Max sequence length")
    args = parser.parse_args()

    config = load_blend_config(args.config)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.tokenizer, model_max_length=args.max_length
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = build_blend_dataset(config, tokenizer, args.max_length)
    print(f"Train: {len(ds['train'])}, Eval: {len(ds['test'])}")


if __name__ == "__main__":
    main()
