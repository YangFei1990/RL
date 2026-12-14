# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from nemo_rl.models.generation.vllm.config import normalize_vllm_refit_config
from nemo_rl.weight_sync.factory import create_weight_synchronizer
from nemo_rl.weight_sync.training_engine_weight_synchronizer import (
    TrainingEngineWeightSynchronizer,
    validate_training_engine_refit_support,
)


def _master_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "policy": {
            "training_engine": {"recipe": "qwen35_text_rl_16gpu_gb200_bf16"},
            "megatron_cfg": {"enabled": True},
            "offload_policy_before_refit": False,
            "generation": {
                "backend": "vllm",
                "refit_transport": "training_engine",
                "colocated": {"enabled": False},
                "vllm_cfg": {
                    "tensor_parallel_size": 2,
                    "pipeline_parallel_size": 1,
                    "expert_parallel_size": 1,
                    "precision": "auto",
                    "kv_cache_dtype": "auto",
                    "refit_prequantize": False,
                },
            },
        }
    }
    for key, value in overrides.items():
        section = cfg["policy"]
        parts = key.split(".")
        for part in parts[:-1]:
            section = section[part]
        section[parts[-1]] = value
    return cfg


def test_config_and_factory_dispatch_training_engine_refit():
    cfg = _master_config()
    assert normalize_vllm_refit_config(cfg["policy"]["generation"]) is None
    validate_training_engine_refit_support(cfg)

    policy = SimpleNamespace(cfg=cfg["policy"])
    generation = SimpleNamespace(cfg=cfg["policy"]["generation"])
    sync = create_weight_synchronizer(
        policy=policy,
        generation=generation,
        generation_backend="vllm",
        colocated=False,
        train_cluster=MagicMock(),
        inference_cluster=MagicMock(),
        refit_timeout_s=90.0,
    )
    assert isinstance(sync, TrainingEngineWeightSynchronizer)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"training_engine": None}, "requires policy.training_engine"),
        ({"generation.colocated.enabled": True}, "non-colocated generation"),
        (
            {"generation.backend": "sglang"},
            "only supports policy.generation.backend='vllm'",
        ),
        ({"generation.vllm_cfg.pipeline_parallel_size": 2}, "pipeline_parallel_size=1"),
        ({"generation.vllm_cfg.kv_cache_dtype": "fp8"}, "refittable FP8 KV cache"),
        ({"generation.vllm_cfg.refit_prequantize": True}, "refit_prequantize=true"),
    ],
)
def test_validate_training_engine_refit_support_rejects_unsupported_configs(
    override, match
):
    with pytest.raises(ValueError, match=match):
        validate_training_engine_refit_support(_master_config(**override))


def test_training_engine_weight_synchronizer_lifecycle():
    policy = MagicMock()
    policy.prepare_rollout_refit.return_value = (
        b'{"nccl_id":"abc","plan":{}}',
        "/opt/Megatron-Bridge/src/megatron/bridge/engine/refit.py",
    )
    policy.connect_rollout_refit.return_value = ["train_conn"]
    policy.refit_to_rollout.return_value = ["train_refit"]

    generation = MagicMock()
    generation.cfg = _master_config()["policy"]["generation"]
    generation.connect_training_engine_refit.return_value = ["gen_conn"]
    generation.receive_training_engine_refit.return_value = ["gen_refit"]

    inference_cluster = MagicMock()
    inference_cluster.world_size.return_value = 4

    sync = TrainingEngineWeightSynchronizer(
        policy=policy,
        generation=generation,
        train_cluster=MagicMock(),
        inference_cluster=inference_cluster,
        refit_timeout_s=90.0,
    )
    assert sync.is_stale

    with pytest.raises(RuntimeError, match="init_communicator"):
        sync.sync_weights()

    with patch(
        "nemo_rl.weight_sync.training_engine_weight_synchronizer.ray.get"
    ) as mock_get:
        mock_get.side_effect = lambda refs: [True for _ in refs]
        sync.init_communicator()

        expected_layout = {
            "world_size": 4,
            "tensor_parallel_size": 2,
            "expert_parallel_size": 1,
        }
        policy.prepare_rollout_refit.assert_called_once_with(
            layout=expected_layout,
            execution_batch_bytes=None,
        )
        generation.connect_training_engine_refit.assert_called_once_with(
            ticket=b'{"nccl_id":"abc","plan":{}}',
            layout=expected_layout,
            refit_module_path="/opt/Megatron-Bridge/src/megatron/bridge/engine/refit.py",
        )

        with pytest.raises(NotImplementedError, match="KV-cache scales"):
            sync.sync_weights(kv_scales={"k": 1.0})

        sync.sync_weights()
        assert not sync.is_stale
        policy.refit_to_rollout.assert_called_once_with(refit_timeout_s=90.0)
        generation.receive_training_engine_refit.assert_called_once_with(
            refit_timeout_s=90.0
        )

        sync.shutdown()
        generation.close_training_engine_refit.assert_called_once_with()
