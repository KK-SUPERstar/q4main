"""q4runtime - external runtime controller for the q4 vLLM service.

Deliberately outside vLLM source: the framework is not ours to reshape, and
every failure we have hit so far was in launch sequencing, process ownership
and evidence collection rather than in the model code.
"""
__version__ = "0.1.0"
