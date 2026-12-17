"""Delivery checks for the position-only LSTM health switch."""

from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import unittest

from records_stream import RecordsStream
from run import GnssHealthReporter, merge_rejected_events, position_abnormal


class DeliveryGnssHealthTest(unittest.TestCase):
    def test_position_boundary_invalid_and_recovery(self):
        self.assertFalse(position_abnormal(10.299, 10.0, True, 0.3, 1e-9))
        self.assertTrue(position_abnormal(10.3, 10.0, True, 0.3, 1e-9))
        self.assertTrue(position_abnormal(10.201, 10.2, False, 0.3, 1e-9))
        self.assertFalse(position_abnormal(10.401, 10.4, True, 0.3, 1e-9))

    def test_health_switches(self):
        self.assertFalse(position_abnormal(10.4, 10.0, True, 0.3, 1e-9,
                                           use_age=False))
        self.assertFalse(position_abnormal(10.2, 10.2, False, 0.3, 1e-9,
                                           use_status=False))
        self.assertTrue(position_abnormal(10.4, 10.0, False, 0.3, 1e-9,
                                          use_status=False, use_age=True))

    def test_rejected_channels_are_separate(self):
        stream = RecordsStream(Path("unused.json"))
        position = {"decoded": True, "device_timestamp_us": 1_000_000,
                    "status": 1, "latitude": 35.0, "longitude": 139.0,
                    "altitude": 0.0, "latitude_accuracy_m": 1.0,
                    "longitude_accuracy_m": 1.0, "altitude_accuracy_m": 2.0}
        heading = {"decoded": True, "device_timestamp_us": 1_000_000,
                   "status_code": 1, "baseline_valid": False,
                   "true_heading_deg": 45.0,
                   "true_heading_accuracy_deg": 1.0, "pitch_deg": 0.0}
        events = list(stream._group(1.0, [("gps_position", position),
                                          ("gps_heading", heading)]))
        self.assertEqual([line[0] for _, line in events], ["X", "Y"])

    def test_invalid_arrival_precedes_imu(self):
        accepted = iter([(1.0, "P,0,1.0\n"), (1.0, "R,0,1.0\n"),
                         (1.0, "I,0,1.0\n")])
        self.assertEqual([line[0] for _, line in merge_rejected_events(
            accepted, [(1.0, "Y,0,1.0\n")])], ["P", "Y", "R", "I"])

    def test_console_displays_output_status_and_lstm_source(self):
        reporter = GnssHealthReporter()
        output = StringIO()
        first = [""] * 24
        first[:8] = ["1.1", "0", "0", "0", "0", "0", "0", "90"]
        first[8], first[10], first[21] = "fresh", "0", "fresh"
        second = first.copy()
        second[:8] = ["1.61", "1", "2", "3", "4", "5", "6", "91"]
        second[8], second[10], second[21] = "invalid", "1", "missing"
        with redirect_stdout(output):
            reporter.accept_estimate("Loading imu propagation config from /workspace/config.yaml\n")
            reporter.accept_estimate(",".join(first) + "\n")
            reporter.accept_estimate(",".join(second) + "\n")
        display = output.getvalue()
        self.assertEqual(display.splitlines(), [
            "GPS1 POS=Yes  HDT=Yes  |  InEKF t=0.000s p=(0.00,0.00,0.00)m v=(0.00,0.00,0.00)m/s h=90.0deg",
            "GPS1 POS=No  HDT=No  |  LSTM t=0.510s p=(1.00,2.00,3.00)m v=(4.00,5.00,6.00)m/s h=91.0deg",
        ])


if __name__ == "__main__":
    unittest.main()
