"""离线标定包的独立文件格式、导入边界与几何契约。"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_calibration_package_imports_without_airdrop_from_other_cwd(tmp_path: Path) -> None:
    """子解释器阻断运行包导入，保证工具与默认 cwd 解耦。"""
    script = """
import importlib.abc
import sys

class BlockAirdrop(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'airdrop' or fullname.startswith('airdrop.'):
            raise AssertionError('标定工具不应导入 airdrop: ' + fullname)
        return None

sys.meta_path.insert(0, BlockAirdrop())
from airdrop_calibration import algorithms
import airdrop_calibration.algorithms
import airdrop_calibration.flight_log
import airdrop_calibration.report
assert algorithms.rotation_z(90).shape == (3, 3)
assert not any(name == 'airdrop' or name.startswith('airdrop.') for name in sys.modules)
assert 'cv2' not in sys.modules
"""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_calibration_python_sources_have_no_airdrop_imports() -> None:
    """静态检查惰性或条件分支里也没有运行包导入。"""
    import ast

    paths = [
        REPO_ROOT / "airdrop_calibration" / "calibrate.py",
        *sorted((REPO_ROOT / "airdrop_calibration").glob("*.py")),
    ]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = [
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        ]
        imports.extend(
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        )
        assert not any(name == "airdrop" or name.startswith("airdrop.") for name in imports), path


def test_frame_reader_rejects_paths_outside_flight_directory(tmp_path: Path) -> None:
    """帧索引中的路径不能借 ../ 访问飞行目录之外的文件。"""
    from airdrop_calibration.flight_log import iter_flight_frames_paired

    flight = tmp_path / "flight"
    flight.mkdir()
    (tmp_path / "outside.jpg").write_bytes(b"not used")
    record = {
        "filename": "../outside.jpg",
        "capture_timestamp": 1.0,
        "received_timestamp": 1.1,
    }
    (flight / "frames_index.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="越过 frames 目录"):
        list(iter_flight_frames_paired(flight))


@pytest.mark.parametrize("damage", ["packet", "frame"])
def test_ts_frame_reader_rejects_corrupt_packet_or_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    """标定拒绝解码器错误隐藏后仍产出的损坏 TS 图像。"""
    from fractions import Fraction

    from airdrop_calibration.flight_log import TsFrameReader

    class Frame:
        pts = 0
        time_base = Fraction(1, 30)
        is_corrupt = damage == "frame"

        def to_ndarray(self, *, format: str) -> np.ndarray:
            assert format == "bgr24"
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Packet:
        size = 1
        is_corrupt = damage == "packet"
        pts = 0

        def decode(self) -> list[Frame]:
            if damage == "packet":
                pytest.fail("损坏包不应继续解码")
            return [Frame()]

    class Stream:
        time_base = Fraction(1, 30)

    class Container:
        streams = type("Streams", (), {"video": [Stream()]})()

        def seek(self, *args, **kwargs) -> None:
            del args, kwargs

        def demux(self, stream):
            del stream
            yield Packet()

        def close(self) -> None:
            return

    video = tmp_path / "video"
    video.mkdir()
    (video / "segment-000001.ts").write_bytes(b"ts")
    (video / "segment-000001.rap.jsonl").write_text(
        '{"pts":0,"dts":0,"time_base_num":1,"time_base_den":30}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("av.open", lambda *args, **kwargs: Container())
    record = {
        "segment": 1,
        "media_pts": 0,
        "time_base_num": 1,
        "time_base_den": 30,
        "width": 2,
        "height": 2,
    }
    with TsFrameReader(video) as reader, pytest.raises(ValueError, match="标记为损坏"):
        reader.read(record)


def test_ts_frame_reader_decodes_delayed_frame_from_zero_length_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """零长度 flush 包仍须释放编码器延迟帧。"""
    from fractions import Fraction

    from airdrop_calibration.flight_log import TsFrameReader

    class Frame:
        time_base = Fraction(1, 30)
        is_corrupt = False

        def __init__(self, pts: int) -> None:
            self.pts = pts

        def to_ndarray(self, *, format: str) -> np.ndarray:
            assert format == "bgr24"
            return np.full((2, 2, 3), self.pts, dtype=np.uint8)

    class Packet:
        def __init__(self, size: int, frame: Frame) -> None:
            self.size = size
            self.frame = frame
            self.is_corrupt = size == 0
            self.pts = frame.pts

        def decode(self) -> list[Frame]:
            return [self.frame]

    class Stream:
        time_base = Fraction(1, 30)

    flush_packet = Packet(0, Frame(1))

    class Container:
        streams = type("Streams", (), {"video": [Stream()]})()

        def seek(self, *args, **kwargs) -> None:
            del args, kwargs

        def demux(self, stream):
            del stream
            yield Packet(1, Frame(0))
            yield flush_packet

        def close(self) -> None:
            return

    video = tmp_path / "video"
    video.mkdir()
    (video / "segment-000001.ts").write_bytes(b"ts")
    (video / "segment-000001.rap.jsonl").write_text(
        '{"pts":0,"dts":0,"time_base_num":1,"time_base_den":30}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("av.open", lambda *args, **kwargs: Container())
    base_record = {
        "segment": 1,
        "time_base_num": 1,
        "time_base_den": 30,
        "width": 2,
        "height": 2,
    }
    with TsFrameReader(video) as reader:
        first = reader.read({**base_record, "media_pts": 0})
        delayed = reader.read({**base_record, "media_pts": 1})
    assert np.all(first == 0)
    assert np.all(delayed == 1)
    assert flush_packet.size == 0 and flush_packet.is_corrupt


def _make_ts_flight(tmp_path: Path, *, corrupt_middle_pts: bool = False) -> Path:
    """写入可重复读取的真实 H.264 TS 与标定索引。"""
    av = pytest.importorskip("av")

    flight = tmp_path / "flight"
    video = flight / "video"
    video.mkdir(parents=True)
    video_path = video / "segment-000001.ts"
    output = av.open(str(video_path), mode="w", format="mpegts")
    stream = output.add_stream("libx264", rate=12)
    stream.width = 64
    stream.height = 48
    stream.pix_fmt = "yuv420p"
    stream.codec_context.gop_size = 12
    stream.codec_context.max_b_frames = 0
    for index in range(12):
        pixels = np.full((48, 64, 3), index * 15, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        frame.pts = index
        for packet in stream.encode(frame):
            output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
    output.close()

    rap_rows = []
    index_rows = []
    source = av.open(str(video_path), mode="r")
    source_stream = source.streams.video[0]
    for packet in source.demux(source_stream):
        if packet.size and packet.is_keyframe and packet.pts is not None and packet.dts is not None:
            packet_time_base = packet.time_base or source_stream.time_base
            rap_rows.append(
                {
                    "pts": packet.pts,
                    "dts": packet.dts,
                    "time_base_num": packet_time_base.numerator,
                    "time_base_den": packet_time_base.denominator,
                }
            )
    source.close()

    decoded = av.open(str(video_path), mode="r")
    decoded_stream = decoded.streams.video[0]
    for frame_index, frame in enumerate(decoded.decode(decoded_stream)):
        frame_time_base = frame.time_base or decoded_stream.time_base
        media_pts = int(frame.pts)
        if corrupt_middle_pts and frame_index == 2:
            media_pts += 1
        index_rows.append(
            {
                "filename": f"ts:{frame_index}",
                "capture_timestamp": frame_index / 12,
                "received_timestamp": frame_index / 12 + 0.1,
                "lag": 0.1,
                "bytes": 1,
                "storage": "ts",
                "segment": 1,
                "media_pts": media_pts,
                "time_base_num": frame_time_base.numerator,
                "time_base_den": frame_time_base.denominator,
                "width": frame.width,
                "height": frame.height,
            }
        )
    decoded.close()
    assert len(index_rows) == 12
    assert rap_rows
    (video_path.with_suffix(".rap.jsonl")).write_text(
        "".join(json.dumps(row) + "\n" for row in rap_rows), encoding="utf-8"
    )
    (flight / "frames_index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in index_rows), encoding="utf-8"
    )
    (flight / "config_snapshot.json").write_text(
        json.dumps({"record": {"telemetry_hz": 0}}), encoding="utf-8"
    )
    (flight / "telemetry.jsonl").write_text("", encoding="utf-8")
    return flight


def test_ts_frame_reader_reuses_one_decode_cursor_for_contiguous_gop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """连续读取同一 GOP 只打开和 seek 一次。"""
    av = pytest.importorskip("av")
    from airdrop_calibration.flight_log import iter_flight_frames_paired

    flight = _make_ts_flight(tmp_path)
    open_calls = 0
    real_open = av.open

    def count_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", count_open)
    frames = list(iter_flight_frames_paired(flight))
    assert len(frames) == 12
    assert open_calls == 1


@pytest.mark.parametrize("consumer", ["validator", "paired_iterator"])
def test_ts_missing_middle_frame_then_valid_frame_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumer: str
) -> None:
    """读取坏目标后重开解码器，后续好帧应揭示中间缺口。"""
    import av

    from airdrop_calibration import calibrate
    from airdrop_calibration.flight_log import iter_flight_frames_paired

    flight = _make_ts_flight(tmp_path, corrupt_middle_pts=True)
    open_calls = 0
    real_open = av.open

    def count_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(av, "open", count_open)

    def consume_frames() -> None:
        if consumer == "validator":
            calibrate._validate_full_update_capture(flight, [])
        else:
            list(iter_flight_frames_paired(flight))

    with pytest.raises(ValueError) as exc_info:
        consume_frames()
    expected_message = (
        "坏帧之后仍有可解码帧" if consumer == "validator" else "坏 TS 帧之后仍有可用帧"
    )
    assert expected_message in str(exc_info.value)
    assert open_calls == 2


def test_frame_reader_rejects_absolute_paths_even_inside_frames(tmp_path: Path) -> None:
    """相对路径契约在 Windows 盘符、UNC 与目录内绝对路径下都一致。"""
    from airdrop_calibration.flight_log import iter_flight_frames_paired

    flight = tmp_path / "flight"
    frames = flight / "frames"
    frames.mkdir(parents=True)
    for filename in (
        str((frames / "inside.jpg").resolve()),
        "C:\\archive\\image.jpg",
        "\\\\server\\share\\image.jpg",
    ):
        record = {
            "filename": filename,
            "capture_timestamp": 1.0,
            "received_timestamp": 1.1,
        }
        (flight / "frames_index.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="相对路径"):
            list(iter_flight_frames_paired(flight))


def test_frame_reader_rejects_nonfinite_timestamps(tmp_path: Path) -> None:
    """无效的帧时间戳不能进入标定时间轴。"""
    from airdrop_calibration.flight_log import load_flight_stamps

    flight = tmp_path / "flight"
    flight.mkdir()
    record = {
        "filename": "frame.jpg",
        "capture_timestamp": 1.0,
        "received_timestamp": float("nan"),
    }
    (flight / "frames_index.jsonl").write_text(
        json.dumps(record, allow_nan=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="received_timestamp.*有限数值"):
        load_flight_stamps(flight)


def test_main_uses_explicit_paths_from_an_unrelated_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """入口只按调用方给定路径工作，不从当前目录猜仓库根目录。"""
    from airdrop_calibration import calibrate

    flight = tmp_path / "input" / "flight"
    flight.mkdir(parents=True)
    outside = tmp_path / "unrelated"
    outside.mkdir()
    output = tmp_path / "result" / "camera_calib.json"
    calls: list[tuple[Path, str]] = []

    def fake_calibrate(flight_dir: Path, **kwargs: object) -> dict[str, object]:
        calls.append((flight_dir, str(kwargs["source"])))
        return {"camera_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}

    monkeypatch.setattr(calibrate, "calibrate", fake_calibrate)
    monkeypatch.chdir(outside)
    assert calibrate.main(flight_dir=flight, output_path=output) == 0
    assert calls == [(flight, "measured_calibration")]
    assert json.loads(output.read_text(encoding="utf-8"))["camera_matrix"][0][0] == 1.0


def test_known_handeye_and_received_lag_contract() -> None:
    """已知 SE(3) 手眼解与 received 时间轴延时保持原有数值约定。"""
    import cv2

    from airdrop_calibration.algorithms import (
        estimate_translation_hand_eye,
        measure_frame_telemetry_lag,
        rotation_x,
        rotation_y,
        rotation_z,
        run_extrinsics,
    )
    from airdrop_calibration.models import Telemetry

    true_x = np.eye(4)
    true_x[:3, :3] = rotation_z(37.0) @ rotation_y(-12.0) @ rotation_x(8.0)
    true_x[:3, 3] = (0.12, -0.04, 0.2)
    bodies = []
    for index in range(8):
        body = np.eye(4)
        body[:3, :3] = rotation_z(index * 11.0) @ rotation_x((index % 3) * 9.0)
        body[:3, 3] = (index * 0.03, (index % 3) * 0.02, -index * 0.01)
        bodies.append(body)
    cameras = [np.linalg.inv(true_x) @ np.linalg.inv(body) for body in bodies]
    board_poses = [
        (float(index), cv2.Rodrigues(camera[:3, :3])[0], camera[:3, 3])
        for index, camera in enumerate(cameras)
    ]
    extrinsics = run_extrinsics(
        board_poses=board_poses, body_poses=[body[:3, :3] for body in bodies]
    )
    translation, _, _ = estimate_translation_hand_eye(board_poses, bodies)
    assert extrinsics.method == "park"
    assert np.allclose(extrinsics.r_bc, true_x[:3, :3], atol=1e-6)
    assert np.allclose(translation, true_x[:3, 3], atol=1e-8)

    count = 90
    physical = [100.0 + index / 30.0 for index in range(count)]
    video_delay, telemetry_delay = 0.12, 0.04
    angles = [
        24.0 * math.sin(index * 0.13) + 8.0 * math.sin(index * 0.037) for index in range(count)
    ]
    frame_rotations = [rotation_z(angle) for angle in angles]
    snapshots = [
        Telemetry(
            timestamp=stamp + telemetry_delay,
            quaternion_w=math.cos(math.radians(angle) / 2.0),
            quaternion_x=0.0,
            quaternion_y=0.0,
            quaternion_z=math.sin(math.radians(angle) / 2.0),
        )
        for stamp, angle in zip(physical, angles, strict=True)
    ]
    received = [stamp + video_delay for stamp in physical]
    measurement = measure_frame_telemetry_lag(
        received,
        [stamp - 0.2 for stamp in received],
        frame_rotations,
        snapshots,
        baseline_s=0.2,
        search_s=0.25,
        step_s=1.0 / 30.0,
    )
    assert measurement.absolute.lag_s == pytest.approx(video_delay - telemetry_delay, abs=0.04)
    assert measurement.time_base == "received"
