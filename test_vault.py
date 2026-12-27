import os
import unittest
from vault import Vault, VECTOR_SIZE


class EnrollmentTests(unittest.TestCase):
    def test_round_trip_and_integrity(self):
        v = Vault(os.urandom(32))
        sample = os.urandom(VECTOR_SIZE)
        record = v.seal("a", "طالب", sample)
        self.assertEqual(v.read("a", record), ("طالب", sample))
        self.assertNotEqual(record, v.seal("a", "طالب", sample))
        self.assertNotIn(sample, record)
        for sid, data in [("a", sample), ("a", record[:-1]), ("b", record)]:
            with self.assertRaises(ValueError):
                v.read(sid, data)
        with self.assertRaises(ValueError):
            Vault(os.urandom(32)).read("a", record)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            Vault(b"")
        with self.assertRaises(ValueError):
            Vault(os.urandom(32)).seal("a", "name", b"short")
