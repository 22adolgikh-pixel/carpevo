"""Offline regression for the two memory gates on macOS."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cps import health


class MemoryGate(unittest.TestCase):
    def probe(self, available):
        return SimpleNamespace(virtual_memory=lambda: SimpleNamespace(
            total=8192 << 20, available=available << 20))

    @patch.object(health, 'GATE_MIN_AVAIL_MB', 3500)
    def test_mac(self):
        with patch.object(sys, 'platform', 'darwin'):
            for available in (0, 3000, 3500, 7000):
                with patch.dict(sys.modules, {'psutil': self.probe(available)}):
                    self.assertEqual(health.memory_low(), available < 3500)

    def test_no_psutil(self):
        with patch.object(sys, 'platform', 'darwin'), patch.dict(sys.modules, {'psutil': None}), \
                patch.object(health.time, 'sleep', side_effect=AssertionError("unexpected delay")):
            self.assertFalse(health.memory_low())
            self.assertEqual(health.gated(lambda: 7)(), 7)

    @patch.object(health, 'GATE_MIN_AVAIL_MB', 3500)
    def test_linux(self):
        with patch.object(sys, 'platform', 'linux'):
            for total, available in ((0, 0), (8192, 0), (8192, 3500)):
                with patch.object(health, '_sys_mb', return_value=(total, available)):
                    self.assertEqual(health.memory_low(), available < 3500)
