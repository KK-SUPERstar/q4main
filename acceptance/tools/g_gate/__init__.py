"""C05 G0-G9 one-shot admission gate + C07 performance collector.

This package reuses ``acceptance.g0g9`` stage implementations without
modifying them. New supplementary dimensions (concurrency sweep, stability
watch, MTP acceptance) live here as Stage-compatible adapters; they do not
touch the shared ``acceptance/g0g9/stages`` tree.
"""
