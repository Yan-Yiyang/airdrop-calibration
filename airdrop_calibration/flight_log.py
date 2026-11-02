"""读取 FlightRecorder JSONL 与帧文件，不依赖运行时包。"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterator
from contextlib import suppress
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from typing import Any

import numpy as np

from .models import FrameStamp, Telemetry
from .settings import TIME_BASE_CAPTURE, TIME_BASE_RECEIVED

LOGGER = logging.getLogger("calibrate")


def _stamp_value(stamp: FrameStamp, time_base: str) -> float:
    """按时间轴取值；未知时间轴显式报错。"""
    if time_base == TIME_BASE_RECEIVED:
        return stamp.received_timestamp
    if time_base == TIME_BASE_CAPTURE:
        return stamp.capture_timestamp
    raise ValueError(
        f"未知的 time_base: {time_base!r}（可选 {TIME_BASE_RECEIVED!r} / {TIME_BASE_CAPTURE!r}）"
    )


def _read_flight_index(flight_dir: Path, limit: int | None):
    """逐行读取帧索引，避免同时复制完整 JSONL 文本与记录列表。"""
    index_path = flight_dir / "frames_index.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError(f"缺少帧索引: {index_path}")
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("limit 必须是正整数或 None")
    record_count = 0
    with index_path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if not raw_line.endswith((b"\n", b"\r")):
                    LOGGER.warning(
                        "frames_index.jsonl 末尾第 %d 行不完整，标定使用此前完整前缀",
                        line_number,
                    )
                    break
                raise ValueError(
                    f"帧索引不是合法 JSON（{index_path} 第 {line_number} 行）"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"帧索引记录必须是对象（{index_path} 第 {line_number} 行）")
            if "received_timestamp" not in record:
                raise ValueError(
                    f"帧索引缺少 received_timestamp（{index_path} 第 {line_number} 行）："
                    "标定第 2/3 步要用收到时刻这个原始量，不能拿 capture_timestamp 顶替。"
                    "旧素材可显式用 load_flight_index(..., time_base='capture') 诊断。"
                )
            stamp = FrameStamp(
                received_timestamp=_finite_number(
                    record["received_timestamp"], "received_timestamp"
                ),
                capture_timestamp=_finite_number(record["capture_timestamp"], "capture_timestamp"),
                lag_s=_finite_number(record.get("lag", 0.0), "lag"),
            )
            record_count += 1
            yield stamp, record
            if limit is not None and record_count >= limit:
                break


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数值")
    return number


def load_flight_stamps(flight_dir: Path, limit: int | None = None) -> list[FrameStamp]:
    """读取帧索引的 received/capture/lag 三项时间记录。"""
    return [stamp for stamp, _ in _read_flight_index(flight_dir, limit)]


def _frame_name(record: dict[str, Any]) -> str:
    """返回供报告引用的帧文件名或稳定 TS 帧定位符。"""
    if record.get("storage") != "ts":
        return str(record["filename"])
    return "ts:" + ":".join(
        str(record[key])
        for key in (
            "segment",
            "media_pts",
            "time_base_num",
            "time_base_den",
            "width",
            "height",
        )
    )


def parse_ts_frame_name(name: str) -> tuple[int, int, int, int, int, int]:
    """解析帧索引里的 TS 定位符，字段缺失时明确失败。"""
    parts = name.split(":")
    if len(parts) != 7 or parts[0] != "ts":
        raise ValueError(f"非法 TS 帧定位符: {name!r}")
    try:
        segment, pts, num, den, width, height = (int(value) for value in parts[1:])
    except ValueError as exc:
        raise ValueError(f"非法 TS 帧定位符: {name!r}") from exc
    if segment < 1 or den < 1 or width < 1 or height < 1:
        raise ValueError(f"TS 帧定位符数值无效: {name!r}")
    return segment, pts, num, den, width, height


class TsFrameReader:
    """按业务帧索引连续读取 TS，按 RAP sidecar 精确 seek。"""

    def __init__(self, video_dir: Path) -> None:
        self.video_dir = video_dir
        self._container = None
        self._segment: int | None = None
        self._last_time: Fraction | None = None
        self._frames = None

    def __enter__(self) -> "TsFrameReader":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        container = self._container
        self._container = None
        self._segment = None
        self._last_time = None
        self._frames = None
        if container is not None:
            container.close()

    def read(self, record: dict[str, Any]) -> np.ndarray:
        """返回索引指定的 BGR 帧；连续请求沿用同一解码游标。"""
        try:
            return self._read(record)
        except Exception:
            with suppress(Exception):
                self.close()
            raise

    def _read(self, record: dict[str, Any]) -> np.ndarray:
        import cv2

        try:
            segment = int(record["segment"])
            pts = int(record["media_pts"])
            num = int(record["time_base_num"])
            den = int(record["time_base_den"])
            width = int(record["width"])
            height = int(record["height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"TS 帧索引定位字段缺失或无效: {exc}") from exc
        if den <= 0 or width <= 0 or height <= 0:
            raise ValueError("TS 帧 time_base 或图像尺寸无效")
        target = Fraction(pts * num, den)
        if (
            self._container is None
            or self._segment != segment
            or (self._last_time is not None and target <= self._last_time)
        ):
            self._open_at(segment, target)
        assert self._frames is not None
        for frame in self._frames:
            if frame.pts is None or frame.time_base is None:
                continue
            frame_time = Fraction(frame.pts) * Fraction(
                frame.time_base.numerator, frame.time_base.denominator
            )
            if frame_time < target:
                continue
            if frame_time > target:
                raise ValueError(f"TS 中找不到精确帧 PTS: {target}")
            image = frame.to_ndarray(format="bgr24")
            if (image.shape[1], image.shape[0]) != (width, height):
                image = cv2.resize(image, (width, height))
            self._last_time = target
            return image
        raise ValueError(f"TS 段提前结束，缺少帧 PTS: {target}")

    def _open_at(self, segment: int, target: Fraction) -> None:
        import av

        self.close()
        video_path = self.video_dir / f"segment-{segment:06d}.ts"
        rap_path = self.video_dir / f"segment-{segment:06d}.rap.jsonl"
        if not video_path.is_file() or not rap_path.is_file():
            raise FileNotFoundError(f"TS 分段或 RAP 索引缺失: {video_path}")
        keyframes: list[tuple[Fraction, Fraction]] = []
        with rap_path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    tb = Fraction(int(item["time_base_num"]), int(item["time_base_den"]))
                    keyframes.append((int(item["pts"]) * tb, int(item["dts"]) * tb))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    if not line.endswith(("\n", "\r")) and isinstance(exc, json.JSONDecodeError):
                        LOGGER.warning("RAP 索引末行未完整写入，将基于此前随机访问点恢复")
                        break
                    raise ValueError(f"RAP 索引损坏: {rap_path}:{line_no}: {exc}") from exc
        matches = [item for item in keyframes if item[0] <= target]
        if not matches:
            raise ValueError(f"目标 PTS 前没有随机访问点: {target}")
        container = av.open(str(video_path), mode="r")
        try:
            stream = container.streams.video[0]
            _, dts_time = matches[-1]
            stream_time_base = Fraction(stream.time_base.numerator, stream.time_base.denominator)
            offset = int(dts_time / stream_time_base)
            container.seek(offset, stream=stream, backward=True, any_frame=False)
        except Exception:
            container.close()
            raise
        self._container = container
        self._segment = segment
        self._last_time = None
        self._frames = self._decode_frames(container, stream, video_path)

    @staticmethod
    def _decode_frames(container: Any, stream: Any, video_path: Path) -> Iterator[Any]:
        """拒绝解码器错误隐藏后仍输出的损坏帧。"""
        for packet in container.demux(stream):
            if packet.size > 0 and packet.is_corrupt:
                raise ValueError(f"TS 包标记为损坏: PTS={packet.pts}: {video_path}")
            # 零长度包用于冲刷解码器延迟帧，仍需调用 decode()。
            for frame in packet.decode():
                if frame.is_corrupt:
                    raise ValueError(f"TS 解码帧标记为损坏: PTS={frame.pts}: {video_path}")
                yield frame


def load_flight_index(
    flight_dir: Path,
    limit: int | None = None,
    *,
    time_base: str = TIME_BASE_RECEIVED,
) -> list[tuple[float, str]]:
    """读取 ``[(指定时间戳, 相对帧文件名), ...]``。"""
    return [
        (_stamp_value(stamp, time_base), _frame_name(record))
        for stamp, record in _read_flight_index(flight_dir, limit)
    ]


def _frame_path(frames_dir: Path, name: str) -> Path:
    """解析帧路径并拒绝绝对路径、目录穿越和越界符号链接。"""
    windows_name = PureWindowsPath(name)
    if Path(name).is_absolute() or windows_name.drive or windows_name.root:
        raise ValueError(f"帧文件名必须是 frames 内的相对路径: {name!r}")
    flight_root = frames_dir.parent.resolve()
    root = frames_dir.resolve()
    if not root.is_relative_to(flight_root):
        raise ValueError("frames 目录路径越过飞行目录")
    candidate = (frames_dir / name).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError(f"帧文件路径越过 frames 目录: {name!r}")
    return candidate


def _has_clean_ts_recording(flight_dir: Path, limit: int | None = None) -> bool:
    """判断停止事件计数为零且 TS 分段均正常关闭。"""
    events_path = flight_dir / "events.jsonl"
    if not events_path.is_file():
        LOGGER.warning("航次缺少收尾事件文件；标定将核验并使用可用数据前缀")
        return False
    try:
        events = [
            json.loads(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        LOGGER.warning("航次收尾事件缺失或无法读取；标定将核验并使用可用数据前缀")
        return False
    if not events or not isinstance(events[-1], dict):
        LOGGER.warning("航次缺少有效收尾事件；标定将核验并使用可用数据前缀")
        return False
    if events[-1].get("kind") != "recorder_stopped":
        LOGGER.warning("航次缺少 recorder_stopped；标定将核验并使用可用数据前缀")
        return False
    stopped = events[-1]
    zero_fields = (
        "frame_write_errors",
        "frame_encode_errors",
        "telemetry_write_errors",
        "finalize_errors",
        "frames_skipped",
        "telemetry_dropped",
        "telemetry_pending",
    )
    invalid = [
        name for name in zero_fields if type(stopped.get(name)) is not int or stopped[name] != 0
    ]
    if invalid:
        LOGGER.warning(
            "recorder_stopped 完整性计数异常 (%s)；标定将核验并使用可用数据前缀",
            ", ".join(invalid),
        )
        return False
    segments = {
        int(record["segment"])
        for _, record in _read_flight_index(flight_dir, limit)
        if record.get("storage") == "ts"
    }
    missing = [
        segment
        for segment in segments
        if not (flight_dir / "video" / f"segment-{segment:06d}.complete").is_file()
    ]
    if missing:
        LOGGER.warning(
            "TS 分段缺少正常收尾标记 %s；标定将核验并使用可用数据前缀",
            missing,
        )
        return False
    return True


def iter_flight_frames_paired(
    flight_dir: Path, limit: int | None = None
) -> Iterator[tuple[FrameStamp, str, np.ndarray]]:
    """逐帧读取图像并返回同一索引记录的时间戳、名称和图像。"""
    import cv2

    if limit is not None and limit < 1:
        raise ValueError("limit 必须是正整数或 None")
    frames_dir = flight_dir / "frames"
    skipped = decoded = 0
    complete = _has_clean_ts_recording(flight_dir, limit)
    tail_started = False
    damaged_tail = 0
    ts_reader = TsFrameReader(flight_dir / "video")
    try:
        for stamp, record in _read_flight_index(flight_dir, None):
            name = _frame_name(record)
            if record.get("storage") == "ts":
                if (
                    complete
                    and not (
                        flight_dir / "video" / f"segment-{int(record['segment']):06d}.complete"
                    ).is_file()
                ):
                    LOGGER.warning("TS 分段缺少正常收尾标记；标定将核验并使用可用数据前缀")
                    complete = False
                try:
                    image = ts_reader.read(record)
                except Exception as exc:
                    if complete:
                        raise
                    tail_started = True
                    damaged_tail += 1
                    if damaged_tail == 1:
                        LOGGER.warning("标定检测到损坏尾部，从此只跳过坏帧: %s: %s", name, exc)
                    continue
            else:
                path = _frame_path(frames_dir, name)
                if not path.is_file():
                    skipped += 1
                    continue
                image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    skipped += 1
                    continue
            if tail_started:
                raise ValueError("坏 TS 帧之后仍有可用帧，不能把中间缺口当作尾部损坏")
            decoded += 1
            yield stamp, name, image
            if limit is not None and decoded >= limit:
                break
    finally:
        ts_reader.close()
    if skipped:
        LOGGER.warning("帧索引里有 %d 帧缺失或解不出（已连同其时间记录一起跳过）", skipped)
    if damaged_tail:
        LOGGER.warning("标定只使用损坏 TS 尾部之前的 %d 帧前缀", decoded)


def load_flight_telemetry(flight_dir: Path) -> list[Telemetry]:
    """读遥测 JSONL；坏行跳过，缺失或非有限时间戳的行不进入时间轴。"""
    path = flight_dir / "telemetry.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"缺少遥测日志: {path}")
    expected = set(Telemetry.__dataclass_fields__)
    snapshots: list[Telemetry] = []
    with path.open("rb") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except UnicodeDecodeError, json.JSONDecodeError:
                LOGGER.warning("telemetry.jsonl 第 %d 行不是合法 JSON，跳过", line_no)
                continue
            if not isinstance(data, dict):
                LOGGER.warning("telemetry.jsonl 第 %d 行不是对象，跳过", line_no)
                continue
            if "timestamp" not in data:
                LOGGER.warning("telemetry.jsonl 第 %d 行缺少 timestamp，跳过", line_no)
                continue
            known = {key: value for key, value in data.items() if key in expected}
            try:
                snapshots.append(Telemetry(**known))
            except (TypeError, ValueError, OverflowError) as exc:
                LOGGER.warning("telemetry.jsonl 第 %d 行字段异常，跳过: %s", line_no, exc)
    return sorted(snapshots, key=lambda snapshot: snapshot.timestamp)


def load_flight_timestamps(
    flight_dir: Path,
    limit: int | None = None,
    *,
    time_base: str = TIME_BASE_RECEIVED,
) -> list[float]:
    """读取帧索引时间；标定默认使用收到时刻。"""
    return [stamp for stamp, _ in load_flight_index(flight_dir, limit, time_base=time_base)]
