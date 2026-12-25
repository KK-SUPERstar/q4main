"""Cluster-only stub for llguidance.

Slurm DCU/CPU nodes run glibc 2.28 while llguidance/_lib.abi3.so requires
GLIBC_2.30, so the real package cannot be imported there. vLLM imports it
unconditionally through vllm.v1.structured_output, which blocks *any* import of
vllm.model_executor on those nodes.

This stub only satisfies module import + class-body annotations. Guided
decoding (structured output) is NOT available when this stub is on
PYTHONPATH; greedy sampling is unaffected and no numeric path changes.
"""


class _Unavailable:
    def __init__(self, *a, **k):
        raise RuntimeError(
            "llguidance stub active (cluster glibc shim): structured output disabled"
        )


class LLMatcher(_Unavailable):
    @staticmethod
    def grammar_from_json_schema(*a, **k):
        raise RuntimeError("llguidance stub: guided decoding unavailable")

    @staticmethod
    def validate_grammar(*a, **k):
        raise RuntimeError("llguidance stub: guided decoding unavailable")


class LLTokenizer(_Unavailable):
    pass


class StructTag(_Unavailable):
    @staticmethod
    def to_grammar(*a, **k):
        raise RuntimeError("llguidance stub: guided decoding unavailable")


def grammar_from(*a, **k):
    raise RuntimeError("llguidance stub: guided decoding unavailable")
