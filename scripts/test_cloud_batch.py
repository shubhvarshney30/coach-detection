#!/usr/bin/env python3
"""Batch-test cloud ATCR API against all raw videos."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

API_URL = "https://ca-atcr-api.livelyplant-1c6cbfd7.eastus.azurecontainerapps.io"
VIDEO_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_videos"
GT_PATH = Path(__file__).resolve().parent.parent / "data" / "ground_truth.json"
POLL_SEC = 3
TIMEOUT_SEC = 3600


def load_gt() -> dict[str, int | None]:
    if not GT_PATH.exists():
        return {}
    data = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out: dict[str, int | None] = {}
    for v in data.get("videos", []):
        name = Path(v["path"]).name
        if "train_count" in v:
            out[name] = sum(
                int(t.get("coach_count") or 0) for t in v.get("trains", [])
            ) or None
        else:
            out[name] = v.get("coach_count")
    return out


def wait_health(client: httpx.Client) -> None:
    for attempt in range(60):
        try:
            r = client.get(f"{API_URL}/health", timeout=30)
            if r.status_code == 200:
                print("API healthy:", r.json().get("gpu", {}))
                return
        except httpx.HTTPError as e:
            print(f"  health attempt {attempt + 1}: {e}")
        time.sleep(10)
    raise SystemExit("API not healthy after warm-up")


def upload_and_poll(client: httpx.Client, video: Path) -> dict:
    print(f"\n--- {video.name} ({video.stat().st_size / 1e6:.1f} MB) ---")
    with video.open("rb") as f:
        r = client.post(
            f"{API_URL}/jobs/upload",
            files={"file": (video.name, f, "video/mp4")},
            timeout=TIMEOUT_SEC,
        )
    r.raise_for_status()
    job_id = r.json()["job_id"]
    print(f"  job_id: {job_id}")

    deadline = time.time() + TIMEOUT_SEC
    while time.time() < deadline:
        s = client.get(f"{API_URL}/jobs/{job_id}", timeout=60)
        s.raise_for_status()
        status = s.json()
        st = status.get("status")
        if st == "COMPLETED":
            break
        if st == "FAILED":
            raise RuntimeError(status.get("error_message") or "FAILED")
        print(f"  status: {st} ...")
        time.sleep(POLL_SEC)
    else:
        raise TimeoutError(f"Timed out waiting for {video.name}")

    # Prefer multi_train when available
    mt = client.get(f"{API_URL}/jobs/{job_id}/multi_train", timeout=60)
    if mt.status_code == 200:
        data = mt.json()
        if data.get("train_count") is not None:
            return {"endpoint": "multi_train", **data}

    ct = client.get(f"{API_URL}/jobs/{job_id}/count", timeout=60)
    ct.raise_for_status()
    return {"endpoint": "count", **ct.json()}


def main() -> int:
    videos = sorted(VIDEO_DIR.glob("*.mp4"), key=lambda p: p.stat().st_size)
    if not videos:
        print("No videos in", VIDEO_DIR)
        return 1

    gt = load_gt()
    rows: list[dict] = []

    with httpx.Client() as client:
        wait_health(client)
        for video in videos:
            try:
                result = upload_and_poll(client, video)
                detected = result.get("total_coaches_all_trains") or result.get("total_coaches")
                expected = gt.get(video.name)
                row = {
                    "video": video.name,
                    "detected": detected,
                    "expected_gt": expected,
                    "delta": (detected - expected) if expected is not None and detected is not None else None,
                    "train_count": result.get("train_count"),
                    "endpoint": result.get("endpoint"),
                    "status": "ok",
                }
                if result.get("endpoint") == "multi_train" and result.get("trains"):
                    row["trains"] = [
                        {"id": t["train_id"], "coaches": t["total_coaches"], "lane": t.get("lane")}
                        for t in result["trains"]
                    ]
            except Exception as e:
                row = {"video": video.name, "status": "error", "error": str(e)}
            rows.append(row)
            print(f"  => {row}")

    out_path = Path(__file__).resolve().parent.parent / "outputs" / "cloud_batch_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"{'Video':<28} {'Detected':>8} {'GT':>6} {'Delta':>6}  Trains")
    print("-" * 72)
    for r in rows:
        if r.get("status") == "error":
            print(f"{r['video']:<28} ERROR: {r.get('error', '')[:40]}")
            continue
        det = r.get("detected", "?")
        exp = r.get("expected_gt", "?")
        delta = r.get("delta", "")
        delta_s = f"{delta:+d}" if isinstance(delta, int) else str(delta)
        trains = r.get("train_count", "-")
        print(f"{r['video']:<28} {str(det):>8} {str(exp):>6} {delta_s:>6}  {trains}")

    print("-" * 72)
    print(f"Full JSON: {out_path}")
    return 0 if all(r.get("status") == "ok" for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
