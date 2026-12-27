"""Public KV cache interface."""

from .kv_cache import CacheEvictedError, KVCache

__all__ = ["CacheEvictedError", "KVCache"]
