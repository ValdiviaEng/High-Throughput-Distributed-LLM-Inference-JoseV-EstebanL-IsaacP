import unittest

from llm_bench.replica_devices import allocated_devices


class ReplicaDeviceTests(unittest.TestCase):
    def test_numeric_allocation_is_mapped_without_using_other_devices(self):
        inventory = "0, GPU-zero\n1, GPU-one\n2, GPU-two\n3, GPU-three\n"
        self.assertEqual(allocated_devices("3,1", inventory), [("3", "GPU-three"), ("1", "GPU-one")])

    def test_invalid_or_unproven_allocation_is_rejected(self):
        inventory = "0, GPU-zero\n1, GPU-one\n"
        for visible in (None, "", "0", "0,0", "0,2", "GPU-zero,GPU-one", "0, 1", "0,1,2"):
            with self.subTest(visible=visible), self.assertRaises(ValueError):
                allocated_devices(visible, inventory)
        for bad in ("0, GPU-same\n1, GPU-same", "0, GPU-zero\n0, GPU-one",
                    "0, GPU-zero\ninvalid", "0, GPU-zero\n1, not-a-uuid"):
            with self.subTest(inventory=bad), self.assertRaises(ValueError):
                allocated_devices("0,1", bad)
