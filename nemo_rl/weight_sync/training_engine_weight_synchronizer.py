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

"""Weight synchronizer backed by Megatron-Bridge ``TrainingEngine`` NCCL M2N refit.

Drives the two-phase control-plane-agnostic handshake:
1. ``init_communicator()`` calls ``policy.prepare_rollout_refit(layout)`` (trainer-only
   collective returning an opaque JSON ``ticket: bytes`` packing the ``RefitPlan`` and
   128-byte NCCL ``UniqueId``), then dispatches ``policy.connect_rollout_refit()`` and
   ``generation.connect_training_engine_refit(ticket, layout)`` concurrently via Ray.
2. ``sync_weights()`` dispatches ``policy.refit_to_rollout()`` and
   ``generation.receive_training_engine_refit()`` concurrently.
"""

from collections.abc import Mapping
from contextlib import nullcontext
from typing import Any, Optional

import ray

from nemo_rl.models.generation.vllm.config import REFITTABLE_FP8_KV_CACHE_DTYPES
from nemo_rl.utils.timer import Timer
from nemo_rl.weight_sync.interfaces import WeightSynchronizer


def validate_training_engine_refit_support(policy_cfg: Mapping[str, Any]) -> None:
    """Validate setup preconditions for ``refit_transport='training_engine'``."""
    generation_cfg = policy_cfg.get("generation") or {}
    colocated_cfg = generation_cfg.get("colocated") or {}
    vllm_cfg = generation_cfg.get("vllm_cfg") or {}
    vllm_kwargs = generation_cfg.get("vllm_kwargs") or {}

    errors: list[str] = []
    if not policy_cfg.get("training_engine"):
        errors.append(
            "policy.generation.refit_transport='training_engine' requires "
            "policy.training_engine to be configured."
        )
    if colocated_cfg.get("enabled", True):
        errors.append(
            "policy.generation.refit_transport='training_engine' requires "
            "non-colocated generation (policy.generation.colocated.enabled=false)."
        )
    backend = generation_cfg.get("backend")
    if backend != "vllm":
        errors.append(
            "policy.generation.refit_transport='training_engine' only supports "
            f"policy.generation.backend='vllm', got {backend!r}."
        )
    if vllm_cfg.get("pipeline_parallel_size", 1) != 1:
        errors.append(
            "policy.generation.refit_transport='training_engine' requires "
            "vllm_cfg.pipeline_parallel_size=1."
        )
    precision = vllm_cfg.get("precision")
    if precision == "fp8" or vllm_cfg.get("is_mx", False):
        errors.append(
            "policy.generation.refit_transport='training_engine' does not support "
            f"FP8 rollout models yet (precision={precision!r}, is_mx={vllm_cfg.get('is_mx', False)!r})."
        )
    kv_cache_dtype = str(vllm_cfg.get("kv_cache_dtype", "auto"))
    if kv_cache_dtype in REFITTABLE_FP8_KV_CACHE_DTYPES:
        errors.append(
            "policy.generation.refit_transport='training_engine' does not support "
            f"refittable FP8 KV cache (kv_cache_dtype={kv_cache_dtype!r})."
        )
    if vllm_cfg.get("refit_prequantize", False):
        errors.append(
            "policy.generation.refit_transport='training_engine' does not support "
            "vllm_cfg.refit_prequantize=true."
        )
    if vllm_kwargs.get("enable_eplb", False):
        errors.append(
            "policy.generation.refit_transport='training_engine' does not support "
            "dynamic vLLM expert load balancing (enable_eplb=true)."
        )
    if errors:
        raise ValueError(
            "Invalid refit_transport='training_engine' configuration:\n- "
            + "\n- ".join(errors)
        )


class TrainingEngineWeightSynchronizer(WeightSynchronizer):
    """Non-colocated NCCL M2N synchronizer delegating planning and transport to ``TrainingEngine``."""

    def __init__(
        self,
        policy: Any,
        generation: Any,
        train_cluster: Any,
        inference_cluster: Any,
        refit_timeout_s: Optional[float] = None,
        *,
        offload_policy_before_refit: bool = False,
        execution_batch_bytes: Optional[int] = None,
    ) -> None:
        del train_cluster
        self._policy = policy
        self._generation = generation
        self._inference_cluster = inference_cluster
        self._refit_timeout_s = refit_timeout_s
        self._offload_policy_before_refit = offload_policy_before_refit
        self._execution_batch_bytes = execution_batch_bytes
        self._is_stale = True
        self._initialized = False

    @property
    def is_stale(self) -> bool:
        return self._is_stale

    def _rollout_layout(self) -> dict[str, int]:
        vllm_cfg = self._generation.cfg["vllm_cfg"]
        return {
            "world_size": self._inference_cluster.world_size(),
            "tensor_parallel_size": int(vllm_cfg["tensor_parallel_size"]),
            "expert_parallel_size": int(vllm_cfg["expert_parallel_size"]),
        }

    def init_communicator(self) -> None:
        layout = self._rollout_layout()
        ticket, refit_module_path = self._policy.prepare_rollout_refit(
            layout=layout,
            execution_batch_bytes=self._execution_batch_bytes,
        )
        futures_train = self._policy.connect_rollout_refit()
        futures_gen = self._generation.connect_training_engine_refit(
            ticket=ticket,
            layout=layout,
            refit_module_path=refit_module_path,
        )
        ray.get(futures_train + futures_gen)
        self._initialized = True

    def sync_weights(
        self,
        *,
        timer: Optional[Timer] = None,
        kv_scales: Optional[dict[str, float]] = None,
    ) -> Optional[dict[str, float]]:
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 KV-cache scales are not supported by refit_transport='training_engine'."
            )
        if not self._initialized:
            raise RuntimeError(
                "TrainingEngineWeightSynchronizer.init_communicator() must be called before sync_weights()."
            )

        ctx = timer.time("weight_sync") if timer is not None else nullcontext()
        with ctx:
            if self._offload_policy_before_refit:
                self._policy.offload_before_refit()

            futures_train = self._policy.refit_to_rollout(
                refit_timeout_s=self._refit_timeout_s,
            )
            futures_gen = self._generation.receive_training_engine_refit(
                refit_timeout_s=self._refit_timeout_s,
            )
            ray.get(futures_train)
            results = ray.get(futures_gen)

            if not all(results):
                raise RuntimeError(
                    "TrainingEngine M2N weight synchronization failed on one or more generation workers: "
                    f"{results}"
                )

            if self._offload_policy_before_refit:
                self._policy.offload_after_refit()

        self._is_stale = False
        return None

    def shutdown(self) -> None:
        if self._initialized:
            self._generation.close_training_engine_refit()
            self._initialized = False
