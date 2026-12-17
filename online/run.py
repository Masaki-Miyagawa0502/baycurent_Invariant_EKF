#!/usr/bin/env python3
"""Replay a decoded SBG JSON file into the streaming InEKF executable."""
import argparse
from collections import deque
import csv
from datetime import datetime
import heapq
from itertools import chain
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "ekf_inekf_sbg_pipeline"
HEADERS = (
    ("P", "odom_queue_gps1_lever_arm_input.csv", 9),
    ("H", "true_heading_input.csv", 5),
    ("R", "common_ahrs_roll_pitch.csv", 6),
    ("I", "imu_queue_input.csv", 9),
)
DEFAULT_PARAMETERS = HERE.parent / "config" / "gnss_outage_parameters.json"
DEFAULT_LSTM_PARAMETERS = HERE.parent / "config" / "lstm_parameters.json"
BOOTSTRAP_EPS_S = 1e-9


def load_runtime_parameters(path):
    """Load the delivery profile without silently accepting misspelled keys."""
    values = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
    required = {"max_position_age_s", "max_hdt_age_s", "freshness_epsilon_s",
                "use_status_for_health", "use_age_for_health"}
    if not isinstance(values, dict) or set(values) != required:
        raise ValueError(f"Runtime parameters must contain exactly: {sorted(required)}")
    for name in ("use_status_for_health", "use_age_for_health"):
        if type(values[name]) is not bool:
            raise ValueError(f"{name} must be true or false")
    for name, value in values.items():
        if name.startswith("use_"):
            continue
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0 or (name != "freshness_epsilon_s" and value == 0)):
            raise ValueError(f"{name} must be finite and non-negative; ages must be positive")
    return values


def load_lstm_online_parameters(path):
    values = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=lambda pairs: {k: v for k, v in pairs if not k.startswith("_説明_")})
    if not isinstance(values, dict) or set(values) != {"model", "training", "online"}:
        raise ValueError("LSTM parameters require model, training and online sections")
    online = values["online"]
    if not isinstance(online, dict) or set(online) != {"lstm_correction_period_s"}:
        raise ValueError("Invalid LSTM online parameters")
    period = online["lstm_correction_period_s"]
    if (isinstance(period, bool) or not isinstance(period, (int, float))
            or not math.isfinite(period) or period <= 0):
        raise ValueError("lstm_correction_period_s must be positive and finite")
    return period


def estimator_json(source, temporary_directory):
    """Accept canonical HND records v2 and the existing frames replay format."""
    with source.open(encoding="utf-8") as stream:
        prefix = stream.read(8192)
    if re.search(r'"schema_version"\s*:\s*2\b', prefix) and '"records"' in prefix:
        sys.path.insert(0, str(HERE.parent))
        from delivery.hnd_records_to_frames import convert
        target = temporary_directory / "hnd_frames.json"
        counts = convert(source, target)
        print(f"HND records converted for InEKF: {counts}", flush=True)
        return target
    if '"frames"' in prefix:
        return source
    raise ValueError("Input must be HND SBG records v2 or SBG frames JSON")


def attach_position_accuracy(json_file, gated_dir):
    """Add GPS1_POS accuracy and retain rejected GNSS arrival times."""
    sys.path.insert(0, str(BASE / "pipeline"))
    from input_contract import Quality, classify_frame, iter_sbg_json_frames

    accuracy = {}
    rejected = []
    rejected_seq = {"X": 0, "Y": 0}
    for frame in iter_sbg_json_frames(json_file):
        item = classify_frame(frame)
        if item is None or item.channel not in ("gnss_position", "hdt"):
            continue
        if item.quality != Quality.VALID:
            if item.stamp_s is not None:
                kind = "X" if item.channel == "gnss_position" else "Y"
                rejected.append((item.stamp_s,
                                 f"{kind},{rejected_seq[kind]},{item.stamp_s:.9f}\n"))
                rejected_seq[kind] += 1
            continue
        if item.channel != "gnss_position":
            continue
        values = frame["decoded"]["accuracy_m"]
        # ENU CSV is east, north, up; GPS1_POS labels are longitude,
        # latitude, altitude respectively, each a per-record 1σ.
        accuracy[round(item.stamp_s * 1_000_000)] = (
            float(values["longitude"]), float(values["latitude"]),
            float(values["altitude"]))
    source = gated_dir / "odom_queue_gps1_lever_arm_input.csv"
    target = gated_dir / "position_with_accuracy.csv"
    with source.open(newline="", encoding="utf-8") as src, target.open(
            "w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        writer = csv.writer(dst)
        writer.writerow(["seq", "stamp", "x", "y", "z", "std_x", "std_y", "std_z"])
        for row in reader:
            key = round(float(row["stamp"]) * 1_000_000)
            if key not in accuracy:
                raise ValueError(f"Missing accepted GPS1_POS accuracy at {row['stamp']}")
            writer.writerow([row["seq"], row["stamp"], row["x"], row["y"], row["z"],
                             *accuracy[key]])
    source.unlink()
    target.rename(source)
    priority = {"X": 0, "Y": 1}
    return sorted(rejected, key=lambda event: (event[0], priority[event[1][0]]))


def merge_rejected_events(accepted, rejected):
    """Place rejected arrivals before IMU updates at the same sensor time."""
    priority = {"P": 0, "V": 0, "H": 1, "X": 2, "Y": 3, "R": 4, "I": 5}
    return heapq.merge(accepted, rejected,
                       key=lambda event: (event[0], priority[event[1][0]]))


def position_abnormal(stamp, last_arrival, last_valid, max_age_s, epsilon_s,
                      use_status=True, use_age=True):
    if last_arrival is None:
        return True
    return (use_status and not last_valid) or (use_age and stamp - last_arrival >= max_age_s - epsilon_s)


class GnssHealthReporter:
    """Print one state line using the C++ status for that output timestamp."""

    def __init__(self):
        self.estimate_origin = None
        self.lock = threading.Lock()

    def accept_estimate(self, line):
        if line.startswith("stamp,"):
            return
        fields = line.strip().split(",")
        if len(fields) != 24:
            return  # C++ setup messages also use stdout.
        try:
            values = [float(value) for value in fields[:8]]
        except ValueError:
            return
        with self.lock:
            if self.estimate_origin is None:
                self.estimate_origin = values[0]
            position = "Yes" if fields[8] == "fresh" else "No"
            hdt = "Yes" if fields[21] == "fresh" else "No"
            source = "LSTM" if fields[10] == "1" else "InEKF"
            print(f"GPS1 POS={position}  HDT={hdt}  |  "
                  f"{source} t={values[0]-self.estimate_origin:.3f}s "
                  f"p=({values[1]:.2f},{values[2]:.2f},{values[3]:.2f})m "
                  f"v=({values[4]:.2f},{values[5]:.2f},{values[6]:.2f})m/s "
                  f"h={values[7]:.1f}deg", flush=True)

def events(directory):
    """Merge converted input files without loading their rows into memory."""
    files = []
    queue = []
    try:
        for priority, (kind, name, width) in enumerate(HEADERS):
            handle = (directory / name).open(newline="", encoding="utf-8")
            files.append(handle)
            reader = csv.reader(handle)
            next(reader)
            row = next(reader, None)
            if row is not None:
                heapq.heappush(queue, (float(row[1]), priority, kind, width, row, reader))
        while queue:
            stamp, priority, kind, width, row, reader = heapq.heappop(queue)
            yield stamp, ",".join([kind, *row[: width - 1]]) + "\n"
            row = next(reader, None)
            if row is not None:
                heapq.heappush(queue, (float(row[1]), priority, kind, width, row, reader))
    finally:
        for handle in files:
            handle.close()


def input_format(path):
    """Identify the supported top-level SBG JSON envelope."""
    with path.open(encoding="utf-8") as stream:
        header = stream.read(16384)
    records = header.find('"records"')
    frames = header.find('"frames"')
    if records >= 0 and (frames < 0 or records < frames):
        return "records"
    if frames >= 0:
        return "frames"
    raise ValueError("Input JSON needs a top-level records or frames array")


def records_bootstrap(source, temp_dir):
    """Keep only the 1.25 s initialization window required by the C++ runner."""
    from records_stream import RecordsStream

    pipeline = RecordsStream(source)
    stream = pipeline.events()
    buffered = []
    first_imu = None
    for stamp, line in stream:
        buffered.append((stamp, line))
        if line.startswith("I,") and first_imu is None:
            first_imu = stamp
        if first_imu is not None and stamp >= first_imu + 1.25 - BOOTSTRAP_EPS_S:
            break
    if first_imu is None:
        raise ValueError("No valid IMU observation in records JSON")
    imu_path = temp_dir / "initial_imu.csv"
    hdt_path = temp_dir / "initial_hdt.csv"
    with imu_path.open("w", newline="", encoding="utf-8") as out:
        out.write("seq,stamp,wx,wy,wz,ax,ay,az\n")
        for _, line in buffered:
            if line.startswith("I,"):
                out.write(line[2:])
    with hdt_path.open("w", newline="", encoding="utf-8") as out:
        out.write("seq,stamp,true_heading_deg,heading_acc_deg\n")
        for _, line in buffered:
            if line.startswith("H,"):
                out.write(line[2:])
    return chain(buffered, stream), imu_path, hdt_path, pipeline


def load_lstm(model_dir):
    sys.path.insert(0, str(BASE / "pipeline"))
    import torch
    from l07_model import BODY_CORRECTION_FRAME, STATE_FRAME, load_bundle

    torch.set_num_threads(1)
    bundle = load_bundle(model_dir)
    config = bundle[0].config
    if config.sample_rate_hz != 100:
        raise ValueError("Online LSTM requires a 100 Hz model")
    if bundle[3]["output_frame"] not in (STATE_FRAME, BODY_CORRECTION_FRAME):
        raise ValueError("Online replay requires ENU or SBG_FRD corrections")
    return torch, bundle


def create_run_output(requested_path, flat=False):
    """Create a unique folder named for the replay start time in Japan."""
    if flat:
        requested_path.parent.mkdir(parents=True, exist_ok=True)
        if requested_path.exists():
            raise FileExistsError(f"Output already exists: {requested_path}")
        return requested_path
    started = datetime.now(ZoneInfo("Asia/Tokyo"))
    base = requested_path.parent / started.strftime("%Y-%m-%d_%H-%M-%S_online")
    folder = base
    suffix = 2
    while folder.exists():
        folder = requested_path.parent / f"{base.name}_{suffix:02d}"
        suffix += 1
    folder.mkdir(parents=True)
    return folder / requested_path.name


def main():
    parser = argparse.ArgumentParser(description="Replay SBG JSON into online InEKF")
    parser.add_argument("json_file", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "outputs" / "inekf.csv")
    parser.add_argument("--lstm-model", type=Path,
                        help="L07 model bundle; enables GNSS-outage LSTM correction")
    parser.add_argument("--no-realtime", action="store_true",
                        help="Replay sensor events without wall-clock waits for offline comparison")
    parser.add_argument("--flat-output", action="store_true",
                        help="Write directly to --output without creating a dated subfolder")
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS,
                        help="GNSS JSON parameter file")
    parser.add_argument("--lstm-parameters", type=Path, default=DEFAULT_LSTM_PARAMETERS,
                        help="LSTM JSON parameter file")
    parser.add_argument("--max-position-age-s", type=float,
                        help="Override position freshness limit in seconds")
    parser.add_argument("--max-hdt-age-s", type=float,
                        help="Override heading freshness limit in seconds")
    args = parser.parse_args()
    try:
        settings = load_runtime_parameters(args.parameters)
        lstm_correction_period_s = load_lstm_online_parameters(args.lstm_parameters)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Invalid parameter file {args.parameters}: {exc}")
    args.max_position_age_s = args.max_position_age_s if args.max_position_age_s is not None else settings["max_position_age_s"]
    args.max_hdt_age_s = args.max_hdt_age_s if args.max_hdt_age_s is not None else settings["max_hdt_age_s"]
    freshness_epsilon_s = settings["freshness_epsilon_s"]
    if not args.json_file.is_file():
        parser.error(f"JSON file not found: {args.json_file}")
    if (not math.isfinite(args.max_position_age_s) or args.max_position_age_s <= 0
            or not math.isfinite(args.max_hdt_age_s) or args.max_hdt_age_s <= 0):
        parser.error("GNSS freshness limits must be positive and finite")
    binary = Path(os.environ.get("ONLINE_INEKF_BIN", HERE / "build" / "online_inekf"))
    if not binary.is_file():
        parser.error("Build the C++ runner first with: bash online/build.sh")
    lstm = load_lstm(args.lstm_model) if args.lstm_model else None
    imu_history = deque(maxlen=lstm[1][0].config.window_samples if lstm else 1)
    last_gnss = None
    last_position_arrival = None
    last_position_valid = False
    last_lstm = None
    lstm_seq = 0
    timing_enabled = bool(os.environ.get("ONLINE_TIMING"))
    timing_samples = {"replay_send_lag_ms": [], "output_receive_lag_ms": [],
                      "lstm_window_ms": [], "lstm_inference_ms": []}
    timing_limit_s = float(os.environ.get("ONLINE_TIMING_LIMIT_S", "inf"))
    with tempfile.TemporaryDirectory(prefix="online_inekf_") as temp:
        temp_dir = Path(temp)
        fmt = input_format(args.json_file)
        if fmt == "records":
            event_source, imu_path, hdt_path, records_pipeline = records_bootstrap(
                args.json_file, temp_dir)
            print("Input: records JSON; streaming quality, AHRS and IMU LPF", flush=True)
        else:
            json_file = estimator_json(args.json_file.resolve(), temp_dir)
            input_dir = temp_dir / "converted"
            gated_dir = temp_dir / "i02_gated"
            subprocess.run(["bash", str(BASE / "scripts" / "prepare_sbg_input.sh"),
                            str(json_file), str(input_dir)], check=True)
            subprocess.run([sys.executable, str(BASE / "pipeline" / "gnss_gate.py"),
                            str(json_file), str(input_dir), str(gated_dir),
                            "--max-position-age-s", str(args.max_position_age_s),
                            "--max-hdt-age-s", str(args.max_hdt_age_s),
                             "--freshness-epsilon-s", str(freshness_epsilon_s),
                             "--use-status-for-health", str(int(settings["use_status_for_health"])),
                             "--use-age-for-health", str(int(settings["use_age_for_health"]))],
                           check=True, stdout=subprocess.DEVNULL)
            rejected_events = attach_position_accuracy(json_file, gated_dir)
            from prepare_current_inputs import calibrate_positions, filter_and_decimate_imu

            print(f"GPS1 calibration: {calibrate_positions(gated_dir)}", flush=True)
            print(f"IMU preprocessing: {filter_and_decimate_imu(gated_dir)}", flush=True)
            event_source = merge_rejected_events(events(gated_dir), rejected_events)
            imu_path = gated_dir / "imu_queue_input.csv"
            hdt_path = gated_dir / "true_heading_input.csv"
        output_path = create_run_output(args.output, args.flat_output)
        print(f"Results folder: {output_path.parent}", flush=True)
        health_reporter = GnssHealthReporter()
        command = [str(binary), str(BASE / "config/inekf/imu_propagation.yaml"),
                   str(BASE / "config/inekf/position_correction.yaml"),
                   str(HERE / "config/true_heading_correction_vehicle_calibrated.yaml"),
                   str(output_path.resolve()), str(imu_path),
                   str(hdt_path), str(args.max_position_age_s),
                     str(args.max_hdt_age_s), str(freshness_epsilon_s),
                     str(int(settings["use_status_for_health"])),
                     str(int(settings["use_age_for_health"]))]
        with subprocess.Popen(command, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, bufsize=1) as proc:
            start = time.monotonic()
            first_stamp = None
            def read_states():
                for state_line in proc.stdout:
                    if timing_enabled and not args.no_realtime and first_stamp is not None:
                        try:
                            output_stamp = float(state_line.split(",", 1)[0])
                        except ValueError:
                            pass
                        else:
                            timing_samples["output_receive_lag_ms"].append(
                                (time.monotonic() - start - (output_stamp - first_stamp)) * 1000)
                    health_reporter.accept_estimate(state_line)

            state_reader = threading.Thread(target=read_states, daemon=True)
            state_reader.start()
            diagnostic_lines = []
            diagnostic_reader = threading.Thread(
                target=lambda: diagnostic_lines.extend(proc.stderr), daemon=True)
            diagnostic_reader.start()
            try:
                for stamp, line in event_source:
                    if first_stamp is None:
                        first_stamp = stamp
                    if timing_enabled and stamp - first_stamp > timing_limit_s:
                        break
                    deadline = start + stamp - first_stamp
                    wait = deadline - time.monotonic()
                    if wait > 0 and not args.no_realtime:
                        time.sleep(wait)
                    if timing_enabled and not args.no_realtime:
                        timing_samples["replay_send_lag_ms"].append(
                            (time.monotonic() - deadline) * 1000)
                    proc.stdin.write(line)
                    proc.stdin.flush()
                    if not lstm:
                        continue
                    kind, *parts = line.rstrip("\n").split(",")
                    if kind in ("P", "V"):
                        last_gnss = stamp
                        last_position_arrival = stamp
                        last_position_valid = True
                        continue
                    if kind == "X":
                        last_position_arrival = stamp
                        last_position_valid = False
                        continue
                    if kind != "I":
                        continue
                    imu_history.append((stamp, tuple(float(x) for x in parts[2:8])))
                    if (last_gnss is None or not position_abnormal(
                            stamp, last_position_arrival, last_position_valid,
                             args.max_position_age_s, freshness_epsilon_s,
                             settings["use_status_for_health"], settings["use_age_for_health"])
                            or len(imu_history) < imu_history.maxlen
                            or (last_lstm is not None
                                and stamp - last_lstm < lstm_correction_period_s - 1e-9)):
                        continue
                    from l07_model import causal_window, predict

                    torch, bundle = lstm
                    stamps = [item[0] for item in imu_history]
                    values = torch.tensor([item[1] for item in imu_history], dtype=torch.float32)
                    try:
                        stage_start = time.perf_counter()
                        window = causal_window(stamps, values, stamp, bundle[0].config)
                    except ValueError:
                        continue
                    if timing_enabled:
                        timing_samples["lstm_window_ms"].append(
                            (time.perf_counter() - stage_start) * 1000)
                    stage_start = time.perf_counter()
                    correction = predict(window, bundle)
                    if timing_enabled:
                        timing_samples["lstm_inference_ms"].append(
                            (time.perf_counter() - stage_start) * 1000)
                    lstm_seq += 1
                    correction_kind = "B" if bundle[3]["output_frame"] == "SBG_FRD" else "L"
                    event = ",".join([correction_kind, str(lstm_seq), str(stamp),
                                      *(str(value) for value in correction)]) + "\n"
                    proc.stdin.write(event)
                    proc.stdin.flush()
                    last_lstm = stamp
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            result = proc.wait()
            state_reader.join()
            diagnostic_reader.join()
            if diagnostic_lines:
                sys.stderr.write("".join(diagnostic_lines))
                sys.stderr.flush()
            if fmt == "records":
                print(f"Streamed observations: {dict(records_pipeline.counts)}", flush=True)
            if timing_enabled:
                for name, values in timing_samples.items():
                    if not values:
                        continue
                    ordered = sorted(values)
                    print(f"Timing {name} count={len(values)} "
                          f"mean_ms={statistics.fmean(values):.6f} "
                          f"p95_ms={ordered[int(.95 * (len(values)-1))]:.6f} "
                          f"p99_ms={ordered[int(.99 * (len(values)-1))]:.6f} "
                          f"max_ms={ordered[-1]:.6f}", flush=True)
            return result


if __name__ == "__main__":
    sys.exit(main())
