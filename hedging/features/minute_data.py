"""Read HD minute data by identity/date. This is an offline data-layer API."""

from pathlib import Path
from datetime import date
import json


class HDMinuteDataset:
    def __init__(self, dataset_root):
        self.root = Path(dataset_root)
        self.products = {
            r["product_id"]: r["underlying_id"]
            for r in json.loads((self.root / "metadata/product_map.json").read_text(encoding="utf-8"))
        }

    def _check(self, product_id, trade_date):
        if product_id not in self.products:
            raise ValueError("Unknown option product")
        day = date.fromisoformat(trade_date)
        if day > date(2026, 7, 21):
            raise ValueError("Date exceeds HD research cutoff")
        return day

    def load_day(self, product_id, trade_date):
        """Return observed minutes including diagnostic flags, never impute gaps."""
        import pyarrow.parquet as pq
        import pyarrow.compute as pc

        day = self._check(product_id, trade_date)
        path = (
            self.root
            / f"underlying_minute/product_id={product_id}/year={day.year:04d}/month={day.month:02d}/part.parquet"
        )
        if not path.exists():
            return None
        table = pq.ParquetFile(path).read()
        return table.filter(pc.equal(table["trade_date"], day))

    def load_conflicts(self, product_id, trade_date):
        import pyarrow.parquet as pq
        import pyarrow.compute as pc

        day = self._check(product_id, trade_date)
        table = pq.ParquetFile(self.root / f"conflicts/product_id={product_id}/part.parquet").read()
        if table.num_rows == 0:
            return table
        return table.filter(pc.equal(pc.cast(table["bar_end"], "date32"), day))

    def foundation_paths(self):
        return {
            r["dataset_id"]: r["path"]
            for r in json.loads(
                (self.root / "metadata/foundation_catalog.json").read_text(encoding="utf-8")
            )
        }
