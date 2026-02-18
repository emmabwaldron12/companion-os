from companion_embed._native import (
    EmbeddingTable as _NativeEmbeddingTable,
    EmbeddingTableConfig as _NativeConfig,
    TableStats,
)
from companion_embed.table import EmbeddingTable
from companion_embed.config import EmbeddingTableConfig

__all__ = ["EmbeddingTable", "EmbeddingTableConfig", "TableStats"]
