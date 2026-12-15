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


def _policy_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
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
                "is_mx": False,
                "kv_cache_dtype": "auto",
                "refit_prequantize": False,
            },
            "vllm_kwargs": {},
        },
    }
    for key, value in overrides.items():
        section = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            section = section[part]
        section[parts[-1]] = value
    return cfg


def test_config_and_factory_dispatch_training_engine_refit():
    # Setup paths (GRPO / SingleController) hold a Pydantic MasterConfig whose .policy
    # attribute is passed to validate_training_engine_refit_support.
    master = SimpleNamespace(policy=_policy_config())
    assert normalize_vllm_refit_config(master.policy["generation"]) is None
    validate_training_engine_refit_support(master.policy)

    policy = SimpleNamespace(cfg=master.policy)
    generation = SimpleNamespace(cfg=master.policy["generation"])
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
        ({"generation.vllm_cfg.precision": "fp8"}, "FP8 rollout models"),
        ({"generation.vllm_cfg.is_mx": True}, "FP8 rollout models"),
        ({"generation.vllm_cfg.kv_cache_dtype": "fp8"}, "refittable FP8 KV cache"),
        ({"generation.vllm_cfg.refit_prequantize": True}, "refit_prequantize=true"),
        ({"generation.vllm_kwargs.enable_eplb": True}, "enable_eplb=true"),
    ],
)
def test_validate_training_engine_refit_support_rejects_unsupported_configs(
    override, match
):
    with pytest.raises(ValueError, match=match):
        validate_training_engine_refit_support(_policy_config(**override))


def test_vllm_backend_rejects_fp8_and_nonlinear_ep_before_connect():
    from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension

    def _make_ext(is_fp8: bool, moe_modules: list[Any]):
        ext = object.__new__(VllmInternalWorkerExtension)
        model = SimpleNamespace(modules=lambda: moe_modules)
        ext.model_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(),
            get_model=lambda: model,
        )
        return ext, is_fp8

    with patch(
        "nemo_rl.models.generation.vllm.quantization.fp8.is_fp8_model",
        return_value=True,
    ):
        ext, _ = _make_ext(True, [])
        with pytest.raises(ValueError, match="FP8 vLLM rollout models"):
            ext._validate_training_engine_refit_model(
                {"world_size": 2, "tensor_parallel_size": 1, "expert_parallel_size": 1}
            )

    with patch(
        "nemo_rl.models.generation.vllm.quantization.fp8.is_fp8_model",
        return_value=False,
    ):
        round_robin = SimpleNamespace(
            use_ep=True,
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(enable_eplb=False)
            ),
            expert_map_manager=SimpleNamespace(placement_strategy="round_robin"),
        )
        ext, _ = _make_ext(False, [round_robin])
        with pytest.raises(ValueError, match="requires linear vLLM expert placement"):
            ext._validate_training_engine_refit_model(
                {"world_size": 2, "tensor_parallel_size": 1, "expert_parallel_size": 2}
            )

        dynamic_eplb = SimpleNamespace(
            use_ep=True,
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(enable_eplb=True)
            ),
            expert_map_manager=SimpleNamespace(placement_strategy="linear"),
        )
        ext, _ = _make_ext(False, [dynamic_eplb])
        with pytest.raises(ValueError, match="enable_eplb=True"):
            ext._validate_training_engine_refit_model(
                {"world_size": 2, "tensor_parallel_size": 1, "expert_parallel_size": 2}
            )

        linear = SimpleNamespace(
            use_ep=True,
            moe_config=SimpleNamespace(
                moe_parallel_config=SimpleNamespace(enable_eplb=False)
            ),
            expert_map_manager=SimpleNamespace(placement_strategy="linear"),
        )
        ext, _ = _make_ext(False, [linear])
        ext._validate_training_engine_refit_model(
            {"world_size": 2, "tensor_parallel_size": 1, "expert_parallel_size": 2}
        )


def test_training_engine_weight_synchronizer_lifecycle():
    policy = MagicMock()
    policy.prepare_rollout_refit.return_value = (
        b'{"nccl_id":"abc","plan":{}}',
        "/opt/Megatron-Bridge/src/megatron/bridge/engine/refit.py",
    )
    policy.connect_rollout_refit.return_value = ["train_conn"]
    policy.refit_to_rollout.return_value = ["train_refit"]

    generation = MagicMock()
    generation.cfg = _policy_config()["generation"]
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
