"""SQL row reader for tabular data graphs.

Source: common knowledge

Description:
  See the module summary above.
"""

from __future__ import annotations

from pathlib import Path

from teia.core.deps import require_dependency
from teia.base.schema import SchemaError
from teia.node.data.reader.rows import FrameRows


class SqlRows(FrameRows):
    """``FrameRows`` over a SQL query result, via ``sqlalchemy`` + ``pandas.read_sql``."""

    def _engine(self):
        require_dependency("sqlalchemy", "SqlRows")
        from sqlalchemy import create_engine

        uri = self.reader_opts.get("uri")
        if not uri:
            raise SchemaError("SqlRows requires `uri`.")
        return create_engine(str(uri))

    def _query_frame(self, query: str | None, split: str):
        import pandas as pd

        if not query:
            raise SchemaError(f"SqlRows has no query for split {split!r}.")
        return pd.read_sql(str(query), self._engine()).reset_index(drop=True)

    def _explicit_frame(self, split: str):
        query = (self.reader_opts.get("queries") or {}).get(split)
        return None if query is None else self._query_frame(query, split)

    def _whole_frame(self, split: str):
        return self._query_frame(self.reader_opts.get("query"), split)

    def read_source(self, path: Path):
        raise NotImplementedError("SqlRows reads from SQL queries, not file paths.")
