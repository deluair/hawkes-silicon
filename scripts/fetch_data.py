#!/usr/bin/env python3
"""Fetch, verify, and pin real Binance Public Historical Trade Data (BTCUSDT & ETHUSDT).

Primary source:
  https://data.binance.vision/data/spot/daily/trades/BTCUSDT/
  https://data.binance.vision/data/spot/daily/trades/ETHUSDT/

Default mode is read-only `--verify`, which enforces exact file-set parity and SHA-256
integrity against `data/manifest.json` with zero network access. Use `--refresh`
(mutually exclusive with `--verify`) to re-download from Binance Vision, verify Binance's
official `.CHECKSUM` SHA-256, and rebuild all canonical streams and `data/manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import struct
import sys
import urllib.request
import zipfile
from datetime import UTC, datetime

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STREAMS_DIR = DATA_DIR / "streams"
CACHE_DIR = DATA_DIR / "raw_cache"
MANIFEST_PATH = DATA_DIR / "manifest.json"

TRADE_DATE = "2026-12-23"
SYMBOLS = ("BTCUSDT", "ETHUSDT")
BASE_URL = "https://data.binance.vision/data/spot/daily/trades"

# Canonical required stream files inside data/streams/ (fail-closed exact membership)
REQUIRED_STREAM_FILES = frozenset(
    {
        "btcusdt_24h_5min_slices.bin",
        "btcusdt_asia_agg.bin",
        "btcusdt_us_open_agg.bin",
        "btcusdt_us_open_jitter.bin",
        "btcusdt_us_open_raw.bin",
        "ethusdt_us_open_agg.bin",
        "ethusdt_us_open_raw.bin",
        "intraday_hourly_summary.json",
    }
)
ALLOWED_DATA_TOP_LEVEL = frozenset({"manifest.json", "benchmark_results.json", "streams", "raw_cache"})

# Stream file binary format:
#   Header (32B): magic "HWKSTRM1" (8B), n_events (u64), T_sec (f64), t0_epoch_us (u64)
#   Body: t_sec[n_events] (f64), marks[n_events] (f64: 0.0=aggressive buy, 1.0=aggressive sell)
STREAM_MAGIC = b"HWKSTRM1"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stream_bin(path: pathlib.Path, t_sec: np.ndarray, marks: np.ndarray, T_sec: float, t0_us: int) -> dict:
    t_arr = np.ascontiguousarray(t_sec, dtype="<f8")
    m_arr = np.ascontiguousarray(marks, dtype="<f8")
    assert len(t_arr) == len(m_arr)
    assert len(t_arr) >= 2
    assert np.all(np.isfinite(t_arr)) and np.all(np.isfinite(m_arr))
    assert np.all(np.diff(t_arr) >= 0.0), f"Non-monotonic timestamps in {path.name}"
    assert t_arr[0] >= 0.0 and t_arr[-1] <= T_sec
    hdr = struct.pack("<8sQdQ", STREAM_MAGIC, len(t_arr), float(T_sec), int(t0_us))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + t_arr.tobytes() + m_arr.tobytes())
    dt = np.diff(t_arr)
    n_ties = int(np.sum(dt == 0.0))
    return {
        "file": str(path.relative_to(ROOT)),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "n_events": int(len(t_arr)),
        "T_sec": float(T_sec),
        "t0_epoch_us": int(t0_us),
        "n_tied_intervals": n_ties,
        "tied_fraction": float(n_ties / len(dt)),
        "buy_initiated_fraction": float(np.mean(m_arr == 0.0)),
        "mean_interarrival_sec": float(np.mean(dt)),
        "median_interarrival_sec": float(np.median(dt)),
    }


def read_stream_bin(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, float, int]:
    raw = path.read_bytes()
    magic, n_ev, T_sec, t0_us = struct.unpack_from("<8sQdQ", raw, 0)
    if magic != STREAM_MAGIC:
        raise ValueError(f"Bad stream magic in {path}: {magic!r}")
    expected = 32 + 2 * n_ev * 8
    if len(raw) != expected:
        raise ValueError(f"Stream size mismatch in {path}: {len(raw)} != {expected}")
    t_sec = np.frombuffer(raw, dtype="<f8", offset=32, count=n_ev).copy()
    marks = np.frombuffer(raw, dtype="<f8", offset=32 + n_ev * 8, count=n_ev).copy()
    return t_sec, marks, float(T_sec), int(t0_us)


def _download(url: str, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "hawkes-silicon/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dst.write_bytes(data)


def _aggregate_ties(ts_us: np.ndarray, marks: np.ndarray, quote_qty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse simultaneous fills sharing an identical timestamp into one burst event.

    When an aggressive market order sweeps multiple resting limit orders at the exact same
    microsecond, raw trade feeds emit multiple rows with dt == 0. Burst aggregation groups
    identical timestamps and assigns the volume-dominant aggressor side (0=buy, 1=sell).
    """
    if len(ts_us) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    # Find run boundaries where timestamp changes
    change = np.empty(len(ts_us), dtype=bool)
    change[0] = True
    change[1:] = ts_us[1:] != ts_us[:-1]
    starts = np.flatnonzero(change)
    unique_ts = ts_us[starts]
    # Sum buy quote qty and sell quote qty per timestamp group
    is_sell = marks == 1.0
    sell_q = np.add.reduceat(np.where(is_sell, quote_qty, 0.0), starts)
    buy_q = np.add.reduceat(np.where(~is_sell, quote_qty, 0.0), starts)
    agg_marks = np.where(sell_q > buy_q, 1.0, 0.0).astype(np.float64)
    return unique_ts, agg_marks


def _jitter_ties(t_sec: np.ndarray) -> np.ndarray:
    """Deterministically spread tied timestamps strictly inside their 1-microsecond bin.

    For a tie run of length k at timestamp t, assigns t + j/(k+1) * 1e-6 s (j=0..k-1),
    preserving exact event order and staying strictly below the next microsecond tick.
    """
    out = t_sec.copy()
    n = len(out)
    i = 0
    while i < n:
        j = i + 1
        while j < n and out[j] == out[i]:
            j += 1
        k = j - i
        if k > 1:
            step = 1e-6 / float(k)
            for idx in range(1, k):
                out[i + idx] = out[i] + idx * step
        i = j
    return out


def _parse_binance_zip(zip_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Parse Binance daily spot trade zip -> (ts_us int64, marks float64, quote_qty float64, unit_label)."""
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected 1 CSV in {zip_path}, found {csv_names}")
        raw_bytes = zf.read(csv_names[0])

    ts_list: list[int] = []
    mark_list: list[float] = []
    qq_list: list[float] = []

    reader = csv.reader(io.StringIO(raw_bytes.decode("utf-8")))
    for row in reader:
        if not row or not row[0].isdigit():
            continue
        # trade_id, price, qty, quote_qty, time, is_buyer_maker, is_best_match
        ts_val = int(row[4])
        qq_val = float(row[3])
        # is_buyer_maker == True => seller was the market-order aggressor (mark=1.0)
        # is_buyer_maker == False => buyer was the market-order aggressor (mark=0.0)
        is_bm = row[5].strip().lower() == "true"
        ts_list.append(ts_val)
        mark_list.append(1.0 if is_bm else 0.0)
        qq_list.append(qq_val)

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    marks_arr = np.asarray(mark_list, dtype=np.float64)
    qq_arr = np.asarray(qq_list, dtype=np.float64)

    # Detect timestamp resolution (microseconds ~1.7e15 vs milliseconds ~1.7e12)
    med_ts = int(np.median(ts_arr))
    if med_ts > 10**14:
        unit = "microseconds"
        ts_us = ts_arr
    else:
        unit = "milliseconds"
        ts_us = ts_arr * 1000

    # Sort stably by timestamp (Binance trades are ordered by trade_id; ensure monotonic time)
    if not np.all(ts_us[1:] >= ts_us[:-1]):
        order = np.argsort(ts_us, kind="mergesort")
        ts_us = ts_us[order]
        marks_arr = marks_arr[order]
        qq_arr = qq_arr[order]

    return ts_us, marks_arr, qq_arr, unit


def refresh_data() -> None:
    STREAMS_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale stream files before regenerating so manifest matches exact directory set
    for old in STREAMS_DIR.iterdir():
        if old.is_file():
            old.unlink()

    day_start_dt = datetime.fromisoformat(f"{TRADE_DATE}T00:00:00+00:00")
    day_start_us = int(day_start_dt.timestamp() * 1_000_000)

    upstream_sources: dict[str, dict] = {}
    pinned_files: dict[str, dict] = {}
    hourly_summary: dict[str, list[dict]] = {}

    for sym in SYMBOLS:
        zip_name = f"{sym}-trades-{TRADE_DATE}.zip"
        chk_name = f"{zip_name}.CHECKSUM"
        zip_url = f"{BASE_URL}/{sym}/{zip_name}"
        chk_url = f"{BASE_URL}/{sym}/{chk_name}"

        zip_path = CACHE_DIR / zip_name
        chk_path = CACHE_DIR / chk_name
        if not zip_path.exists():
            print(f"[fetch] Downloading {zip_url} ...")
            _download(zip_url, zip_path)
        if not chk_path.exists():
            print(f"[fetch] Downloading {chk_url} ...")
            _download(chk_url, chk_path)

        expected_sha = chk_path.read_text().strip().split()[0].lower()
        actual_sha = sha256_file(zip_path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"Binance official CHECKSUM mismatch for {zip_name}: {actual_sha} != {expected_sha}"
            )
        print(f"[fetch] Verified {zip_name} SHA-256={actual_sha[:16]}... against official Binance .CHECKSUM")

        ts_us, marks, quote_qty, unit = _parse_binance_zip(zip_path)
        raw_dt = np.diff(ts_us)
        raw_ties = int(np.sum(raw_dt == 0))
        print(
            f"[fetch] {sym}: {len(ts_us):,} raw trades ({unit}), "
            f"tied intervals={raw_ties:,} ({100.0 * raw_ties / len(raw_dt):.2f}%)"
        )

        # Hourly diurnal statistics across all 24 UTC hours
        sym_hours: list[dict] = []
        for hr in range(24):
            h0 = day_start_us + hr * 3600 * 1_000_000
            h1 = h0 + 3600 * 1_000_000
            i0 = int(np.searchsorted(ts_us, h0, side="left"))
            i1 = int(np.searchsorted(ts_us, h1, side="left"))
            h_ts = ts_us[i0:i1]
            h_m = marks[i0:i1]
            h_q = quote_qty[i0:i1]
            u_ts, u_m = _aggregate_ties(h_ts, h_m, h_q)
            h_ties = int(np.sum(np.diff(h_ts) == 0)) if len(h_ts) > 1 else 0
            sym_hours.append(
                {
                    "hour_utc": hr,
                    "raw_trades": int(len(h_ts)),
                    "burst_agg_events": int(len(u_ts)),
                    "tied_fraction": float(h_ties / max(1, len(h_ts) - 1)),
                    "buy_agg_fraction": float(np.mean(u_m == 0.0)) if len(u_m) else 0.0,
                    "quote_volume_usdt": float(np.sum(h_q)),
                    "raw_rate_per_sec": float(len(h_ts) / 3600.0),
                    "agg_rate_per_sec": float(len(u_ts) / 3600.0),
                }
            )
        hourly_summary[sym] = sym_hours

        # Extract canonical benchmark & microstructure windows
        # US Market Open overlap: 14:30-15:00 UTC (30 minutes = 1,800 s — peak liquidity & NYSE open)
        us0 = day_start_us + (14 * 3600 + 1800) * 1_000_000
        us1 = us0 + 1800 * 1_000_000
        i0 = int(np.searchsorted(ts_us, us0, side="left"))
        i1 = int(np.searchsorted(ts_us, us1, side="left"))
        w_ts = ts_us[i0:i1]
        w_m = marks[i0:i1]
        w_q = quote_qty[i0:i1]

        t_raw = (w_ts - us0).astype(np.float64) * 1e-6
        u_ts, u_m = _aggregate_ties(w_ts, w_m, w_q)
        t_agg = (u_ts - us0).astype(np.float64) * 1e-6
        t_jit = _jitter_ties(t_raw)

        sym_l = sym.lower()
        p_raw = STREAMS_DIR / f"{sym_l}_us_open_raw.bin"
        p_agg = STREAMS_DIR / f"{sym_l}_us_open_agg.bin"
        pinned_files[p_raw.name] = write_stream_bin(p_raw, t_raw, w_m, 1800.0, us0)
        pinned_files[p_agg.name] = write_stream_bin(p_agg, t_agg, u_m, 1800.0, us0)

        if sym == "BTCUSDT":
            p_jit = STREAMS_DIR / f"{sym_l}_us_open_jitter.bin"
            pinned_files[p_jit.name] = write_stream_bin(p_jit, t_jit, w_m, 1800.0, us0)

            # Quiet Asian session: 02:30-03:00 UTC (30 minutes = 1,800 s)
            as0 = day_start_us + (2 * 3600 + 1800) * 1_000_000
            as1 = as0 + 1800 * 1_000_000
            a0 = int(np.searchsorted(ts_us, as0, side="left"))
            a1 = int(np.searchsorted(ts_us, as1, side="left"))
            au_ts, au_m = _aggregate_ties(ts_us[a0:a1], marks[a0:a1], quote_qty[a0:a1])
            p_asia = STREAMS_DIR / "btcusdt_asia_agg.bin"
            pinned_files[p_asia.name] = write_stream_bin(
                p_asia, (au_ts - as0).astype(np.float64) * 1e-6, au_m, 1800.0, as0
            )

            # 24 hourly 5-minute UTC slices (:00-:05 of each UTC hour, separated by 55-minute gaps;
            # 2 of 24 hours sampled) for intraday diurnal branching-ratio estimation
            # Packed into a single compact JSON-indexed binary pack
            slice_offsets = []
            all_t_slices = []
            all_m_slices = []
            cursor = 0
            for hr in range(24):
                s0 = day_start_us + hr * 3600 * 1_000_000
                s1 = s0 + 300 * 1_000_000  # 5 minutes = 300 s
                si0 = int(np.searchsorted(ts_us, s0, side="left"))
                si1 = int(np.searchsorted(ts_us, s1, side="left"))
                su_ts, su_m = _aggregate_ties(ts_us[si0:si1], marks[si0:si1], quote_qty[si0:si1])
                st = (su_ts - s0).astype(np.float64) * 1e-6
                slice_offsets.append({"hour_utc": hr, "offset": cursor, "count": int(len(st)), "T_sec": 300.0})
                all_t_slices.append(st)
                all_m_slices.append(su_m)
                cursor += len(st)

            cat_t = np.concatenate(all_t_slices)
            cat_m = np.concatenate(all_m_slices)
            p_slices = STREAMS_DIR / "btcusdt_24h_5min_slices.bin"
            p_slices.write_bytes(
                struct.pack("<8sQQ", b"HWK24HR1", len(cat_t), 24) + cat_t.astype("<f8").tobytes() + cat_m.astype("<f8").tobytes()
            )
            pinned_files[p_slices.name] = {
                "file": str(p_slices.relative_to(ROOT)),
                "bytes": p_slices.stat().st_size,
                "sha256": sha256_file(p_slices),
                "total_events": int(len(cat_t)),
                "slices": slice_offsets,
            }

        upstream_sources[sym] = {
            "symbol": sym,
            "date_utc": TRADE_DATE,
            "url": zip_url,
            "checksum_url": chk_url,
            "zip_sha256": actual_sha,
            "zip_bytes": zip_path.stat().st_size,
            "timestamp_unit": unit,
            "total_daily_raw_trades": int(len(ts_us)),
            "total_daily_tied_intervals": raw_ties,
            "daily_tied_fraction": float(raw_ties / max(1, len(raw_dt))),
            "total_daily_quote_volume_usdt": float(np.sum(quote_qty)),
        }

    # Save 24-hour diurnal summary JSON inside data/streams/
    summary_path = STREAMS_DIR / "intraday_hourly_summary.json"
    summary_path.write_text(json.dumps({"date_utc": TRADE_DATE, "symbols": hourly_summary}, indent=2) + "\n")
    pinned_files[summary_path.name] = {
        "file": str(summary_path.relative_to(ROOT)),
        "bytes": summary_path.stat().st_size,
        "sha256": sha256_file(summary_path),
    }

    manifest = {
        "schema_version": 1,
        "dataset_name": "Binance Public Spot Historical Trade Streams (BTCUSDT & ETHUSDT)",
        "trade_date_utc": TRADE_DATE,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "upstream_sources": upstream_sources,
        "pinned_files": pinned_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[fetch] Wrote {MANIFEST_PATH.relative_to(ROOT)} pinning {len(pinned_files)} files:")
    total_b = 0
    for _name, info in pinned_files.items():
        total_b += info["bytes"]
        print(f"  - {info['file']}: {info['bytes']:,} B  sha256={info['sha256'][:16]}...")
    print(f"[fetch] Total tracked stream footprint: {total_b / (1024 * 1024):.2f} MiB")


def verify_manifest(root: pathlib.Path | None = None) -> None:
    """Fail-closed read-only verification of data/manifest.json and the entire data/ tree.

    Enforces:
      1. Exact membership of REQUIRED_STREAM_FILES in manifest pinned_files.
      2. Exact binding of each entry's `file` path to `data/streams/<name>` (no redirection/symlinks).
      3. Zero extra, nested, or symlinked files/directories anywhere inside `data/streams/` or `data/`.
      4. Exact byte size and SHA-256 hash match for every pinned stream file.
      5. If `data/raw_cache/` exists locally, exact file set and SHA-256 match against `upstream_sources`.
    """
    base = root.resolve() if root is not None else ROOT.resolve()
    data_dir = base / "data"
    streams_dir = data_dir / "streams"
    cache_dir = data_dir / "raw_cache"
    manifest_path = data_dir / "manifest.json"

    if not manifest_path.exists() or manifest_path.is_symlink():
        raise SystemExit(f"FAIL: missing or symlinked manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    pinned = manifest.get("pinned_files", {})
    if not isinstance(pinned, dict) or not pinned:
        raise SystemExit("FAIL: manifest has no pinned_files")

    # 1. Exact required stream filename set in manifest
    manifest_names = set(pinned.keys())
    if manifest_names != REQUIRED_STREAM_FILES:
        missing = sorted(REQUIRED_STREAM_FILES - manifest_names)
        extra = sorted(manifest_names - REQUIRED_STREAM_FILES)
        raise SystemExit(f"FAIL: manifest pinned_files mismatch vs required set! missing={missing} extra={extra}")

    # 2. Enforce exact top-level contents of data/ (no stray files or unknown subdirectories)
    if not data_dir.exists() or not streams_dir.exists() or streams_dir.is_symlink():
        raise SystemExit(f"FAIL: missing or invalid directory {streams_dir}")
    for entry in sorted(data_dir.iterdir()):
        if entry.is_symlink():
            raise SystemExit(f"FAIL: symlink not allowed inside data/: {entry.name}")
        if entry.name not in ALLOWED_DATA_TOP_LEVEL:
            raise SystemExit(f"FAIL: untracked entry inside data/: {entry.name}")
        if entry.name in ("manifest.json", "benchmark_results.json") and not entry.is_file():
            raise SystemExit(f"FAIL: expected regular file data/{entry.name}")
        if entry.name in ("streams", "raw_cache") and not entry.is_dir():
            raise SystemExit(f"FAIL: expected directory data/{entry.name}")

    # 3. Walk data/streams/ recursively: reject ANY subdirectory, symlink, or extra file!
    actual_stream_rel: list[str] = []
    for entry in sorted(streams_dir.rglob("*")):
        rel = entry.relative_to(streams_dir)
        if entry.is_symlink():
            raise SystemExit(f"FAIL: symlink not allowed inside data/streams/: {rel}")
        if entry.is_dir():
            raise SystemExit(f"FAIL: nested directory not allowed inside data/streams/: {rel}")
        if len(rel.parts) != 1:
            raise SystemExit(f"FAIL: nested file not allowed inside data/streams/: {rel}")
        actual_stream_rel.append(entry.name)

    expected_names = sorted(REQUIRED_STREAM_FILES)
    if sorted(actual_stream_rel) != expected_names:
        extra = sorted(set(actual_stream_rel) - REQUIRED_STREAM_FILES)
        missing = sorted(REQUIRED_STREAM_FILES - set(actual_stream_rel))
        raise SystemExit(f"FAIL: data/streams file set mismatch! missing={missing} extra={extra}")

    # 4. Bind every required filename directly to data/streams/<name> and check size + SHA-256
    for name in expected_names:
        info = pinned[name]
        expected_rel = f"data/streams/{name}"
        if info.get("file") != expected_rel:
            raise SystemExit(
                f"FAIL: manifest path redirection detected for {name}: "
                f"got {info.get('file')!r}, expected {expected_rel!r}"
            )
        p = streams_dir / name
        if not p.is_file() or p.is_symlink() or p.resolve().parent != streams_dir.resolve():
            raise SystemExit(f"FAIL: invalid pinned file path {expected_rel}")
        actual_size = p.stat().st_size
        if actual_size != info.get("bytes"):
            raise SystemExit(f"FAIL: size mismatch for {expected_rel}: {actual_size} != {info.get('bytes')}")
        actual_sha = sha256_file(p)
        if actual_sha != info.get("sha256"):
            raise SystemExit(f"FAIL: SHA-256 mismatch for {expected_rel}: {actual_sha} != {info.get('sha256')}")

    # 5. If local raw_cache exists, enforce exact expected Binance files + official SHA-256s
    if cache_dir.exists():
        upstream = manifest.get("upstream_sources", {})
        expected_cache: set[str] = set()
        for sym in SYMBOLS:
            zip_name = f"{sym}-trades-{manifest['trade_date_utc']}.zip"
            expected_cache.add(zip_name)
            expected_cache.add(f"{zip_name}.CHECKSUM")
        actual_cache: set[str] = set()
        for entry in sorted(cache_dir.rglob("*")):
            rel = entry.relative_to(cache_dir)
            if entry.is_symlink() or entry.is_dir() or len(rel.parts) != 1:
                raise SystemExit(f"FAIL: disallowed entry inside data/raw_cache/: {rel}")
            actual_cache.add(entry.name)
        if actual_cache and actual_cache != expected_cache:
            raise SystemExit(f"FAIL: data/raw_cache/ file set mismatch: {sorted(actual_cache)} != {sorted(expected_cache)}")
        for sym in SYMBOLS:
            zip_name = f"{sym}-trades-{manifest['trade_date_utc']}.zip"
            zp = cache_dir / zip_name
            if zp.exists():
                exp_sha = upstream[sym]["zip_sha256"]
                act_sha = sha256_file(zp)
                if act_sha != exp_sha:
                    raise SystemExit(f"FAIL: raw_cache SHA-256 mismatch for {zip_name}: {act_sha} != {exp_sha}")

    print(
        f"PASS: verified {len(expected_names)} pinned files in data/streams/ "
        f"(trade_date={manifest['trade_date_utc']}, exact fail-closed file set + SHA-256 intact)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--verify", action="store_true", help="Read-only verification of data/manifest.json (default)")
    grp.add_argument("--refresh", action="store_true", help="Re-download real Binance trade zips and rebuild manifest")
    args = ap.parse_args()

    if args.refresh:
        refresh_data()
        verify_manifest()
    else:
        verify_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
