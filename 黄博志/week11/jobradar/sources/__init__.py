"""采集源。当前自动源是 360 搜索发现层，站点规则在各自模块内。"""

from .so360 import DEFAULT_QUERIES, So360Source

__all__ = ["DEFAULT_QUERIES", "So360Source"]
