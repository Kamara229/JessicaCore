"""Single physical inference composition; previous TRAIN code unchanged."""
from contextlib import contextmanager
from .nra_runtime import tiled_nra
from .attention_tiled import attention_scope
from .packed_runtime import PackedRuntime
from ..training.last_head import last_position_head
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope

@contextmanager
def runtime_scope(st,l6,balance):
    with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),last_position_head(st[0]),tiled_nra(st),attention_scope(st[0]):
        yield
