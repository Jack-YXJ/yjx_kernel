import unittest

from harness.contract import EvidenceError
from harness.sandbox import gpu_binding


class GPUIdentityTests(unittest.TestCase):
    def test_minor_is_taken_from_xml_not_guessed_from_index(self):
        snapshot = '2, GPU-fixture, A30, 24576 MiB, 14 MiB, 0 %, 580.105.08'
        identity = '<nvidia_smi_log><gpu><uuid>GPU-fixture</uuid><minor_number>5</minor_number></gpu></nvidia_smi_log>'
        result = gpu_binding(snapshot, 2, identity)
        self.assertEqual(result['device_node'], '/dev/nvidia5')
        self.assertEqual(result['index'], 2)

    def test_mismatched_identity_is_rejected(self):
        snapshot = '0, GPU-fixture, A30, 24576 MiB, 14 MiB, 0 %, 580.105.08'
        identity = '<nvidia_smi_log><gpu><uuid>GPU-other</uuid><minor_number>0</minor_number></gpu></nvidia_smi_log>'
        with self.assertRaises(EvidenceError):
            gpu_binding(snapshot, 0, identity)

    def test_missing_minor_is_not_replaced_by_zero(self):
        snapshot = '0, GPU-fixture, A30, 24576 MiB, 14 MiB, 0 %, 580.105.08'
        identity = '<nvidia_smi_log><gpu><uuid>GPU-fixture</uuid></gpu></nvidia_smi_log>'
        with self.assertRaises(EvidenceError):
            gpu_binding(snapshot, 0, identity)

    def test_ambiguous_devices_and_invalid_csv_are_rejected(self):
        snapshot = '0, GPU-fixture, A30, 24576 MiB, 14 MiB, 0 %, 580.105.08'
        identity = '<nvidia_smi_log><gpu/><gpu/></nvidia_smi_log>'
        with self.assertRaises(EvidenceError):
            gpu_binding(snapshot, 0, identity)
        with self.assertRaises(EvidenceError):
            gpu_binding('0, GPU-fixture', 0, '<nvidia_smi_log/>')


if __name__ == '__main__':
    unittest.main()
