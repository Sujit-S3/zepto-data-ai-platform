import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bs4 import BeautifulSoup

from data_pipeline import scrape_and_load as pipeline


class PipelineTests(unittest.TestCase):
    def test_malformed_rows_are_dropped_and_pagination_is_followed(self):
        first = BeautifulSoup("""
        <article class="product_pod"><h3><a title="Book A"></a></h3>
          <p class="price_color">£10.00</p><p class="star-rating Five"></p>
          <p class="availability instock">In stock</p></article>
        <article class="product_pod"><h3><a title="Incomplete"></a></h3></article>
        <li class="next"><a href="page-2.html">next</a></li>
        """, "html.parser")
        second = BeautifulSoup("""
        <article class="product_pod"><h3><a title="Book B"></a></h3>
          <p class="price_color">£20.00</p><p class="star-rating Three"></p>
          <p class="availability">Out of stock</p></article>
        """, "html.parser")
        with patch.object(pipeline, "fetch", side_effect=[first, second]) as fetch:
            raw = pipeline.scrape_category("Test", "https://example.invalid/index.html")
        self.assertEqual(fetch.call_args_list[1].args[0], "https://example.invalid/page-2.html")
        clean, dropped = pipeline.clean_books(raw)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(clean), 2)
        self.assertEqual(clean[0]["price_inr"], 1055.0)
        self.assertFalse(clean[1]["in_stock"])
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "test.db")
            pipeline.build_database(clean, db)
            with sqlite3.connect(db) as conn:
                self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone(), ("ok",))
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM books").fetchone(), (2,))
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM categories").fetchone(), (1,))
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main()
