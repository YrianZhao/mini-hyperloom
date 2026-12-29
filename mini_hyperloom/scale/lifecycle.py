"""vLLM 0.20.2 TP=1 worker with an explicit distributed shutdown boundary."""

import torch.distributed as dist
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.v1.worker.gpu_worker import Worker


class SingleCardWorker(Worker):
    """Change shutdown only. No change to loading, scheduling or forward execution."""

    def shutdown(self):
        if getattr(self, "_mh_released", False):
            return
        super().shutdown()
        if dist.is_initialized():
            if dist.get_world_size() != 1:
                raise RuntimeError("refusing non-local distributed shutdown")
            destroy_model_parallel()
            destroy_distributed_environment()
            if dist.is_initialized():
                raise RuntimeError("worker process group still alive")
            print("MH_SINGLE_CARD_GROUP_RELEASED", flush=True)
        self._mh_released = True
