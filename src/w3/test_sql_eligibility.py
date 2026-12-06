"""Exercise result admission through the same DuckDB parser as the live worker."""
import unittest

from sql_context import _classify, eligible


class EligibilityTests(unittest.TestCase):
    def test_cache_key_preserves_result_distinctions(self):
        tables = frozenset({"sales"})
        sql = "SELECT id AS result FROM sales WHERE price = 1 ORDER BY id"
        reason, key = _classify(sql, tables)
        self.assertIsNone(reason)
        self.assertEqual(_classify(sql.lower() + "; -- comment", tables)[1], key)
        for changed in (sql.replace("= 1", "= 2"), sql.replace("result", "total"),
                        sql + " DESC", sql.replace("id AS", "price AS")):
            self.assertNotEqual(_classify(changed, tables)[1], key)
        self.assertNotEqual(_classify("SELECT 'a  b'", tables)[1], _classify("SELECT 'a b'", tables)[1])

    def test_analytical_shapes(self):
        for sql in [
            "WITH supplier_revenue AS (SELECT id, SUM(price) AS r FROM main.sales GROUP BY id) "
            "SELECT * FROM supplier_revenue ORDER BY r DESC LIMIT 5",
            "SELECT id FROM sales UNION ALL SELECT id FROM sales EXCEPT SELECT 2",
            "SELECT id, DENSE_RANK() OVER (ORDER BY id) AS r FROM sales QUALIFY r < 5",
            "SELECT median(price) FILTER (WHERE price > 0), stddev_pop(price) FROM sales",
            "WITH RECURSIVE t(i) AS (VALUES (1) UNION ALL SELECT i+1 FROM t WHERE i<3) SELECT * FROM t",
            "SELECT n FROM range(5) AS t(n)",
            "SELECT NULLIF(price, 0), 'today' FROM sales",
        ]:
            with self.subTest(sql=sql):
                self.assertIsNone(eligible(sql, {"sales"}))

    def test_replay_exclusions_apply_inside_nested_queries(self):
        for sql in [
            "DELETE FROM sales", "SELECT 1; SELECT 2", "SELECT ?",
            "WITH t AS (SELECT random()) SELECT * FROM t",
            "WITH t AS (SELECT * FROM read_csv('x.csv')) SELECT * FROM t",
            "SELECT * FROM sales UNION ALL SELECT * FROM other.sales",
            "SELECT * FROM (SELECT * FROM sales LIMIT 1)",
            "SELECT * FROM sales USING SAMPLE 2 ROWS", "SELECT current_timestamp",
            "SELECT * FROM query('SELECT random()')", "SELECT getvariable('value')",
        ]:
            with self.subTest(sql=sql):
                self.assertIsNotNone(eligible(sql, {"sales"}))
