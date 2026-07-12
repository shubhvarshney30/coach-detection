"""Collect cloud batch results from Blob job artifacts."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from azure.storage.blob import BlobServiceClient

REPO = Path(__file__).resolve().parent.parent
GT_PATH = REPO / "data" / "ground_truth.json"
OUT_PATH = REPO / "outputs" / "cloud_batch_results.json"


def load_gt() -> dict[str, int | None]:
    data = json.loads(GT_PATH.read_text(encoding="utf-8"))
    out: dict[str, int | None] = {}
    for v in data.get("videos", []):
        name = Path(v["path"]).name
        if "train_count" in v:
            out[name] = sum(int(t.get("coach_count") or 0) for t in v.get("trains", [])) or None
        else:
            out[name] = v.get("coach_count")
    return out


def main() -> int:
    conn = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if not conn:
        import subprocess

        conn = subprocess.check_output(
            [
                "az",
                "storage",
                "account",
                "show-connection-string",
                "-g",
                "rg-atcr",
                "-n",
                "atcr62e441",
                "--query",
                "connectionString",
                "-o",
                "tsv",
            ],
            text=True,
        ).strip()

    client = BlobServiceClient.from_connection_string(conn)
    container = client.get_container_client("atcr")
    gt = load_gt()

    by_video: dict[str, dict] = {}
    for blob in container.list_blobs(name_starts_with="jobs/"):
        if not blob.name.endswith("/result.json"):
            continue
        data = json.loads(container.download_blob(blob.name).readall())
        if data.get("status") != "COMPLETED":
            continue
        vpath = data.get("video_path") or data.get("filename") or ""
        # uploads/Indian_Railways_3_30aaa7.mp4 -> Indian_Railways_3.mp4
        base = Path(vpath).name
        m = re.match(r"^(.+?)_[a-f0-9]{6}(\.[^.]+)$", base)
        video = f"{m.group(1)}{m.group(2)}" if m else base
        detected = data.get("total_coaches_all_trains") or data.get("total_coaches")
        prev = by_video.get(video)
        if prev and (prev.get("detected") or 0) >= (detected or 0):
            continue
        expected = gt.get(video)
        by_video[video] = {
            "video": video,
            "detected": detected,
            "expected_gt": expected,
            "delta": (detected - expected) if expected is not None and detected is not None else None,
            "train_count": data.get("train_count"),
            "status": "ok",
            "job_id": data.get("job_id"),
            "source": "blob",
        }
        if data.get("trains"):
            by_video[video]["trains"] = [
                {"id": t["train_id"], "coaches": t["total_coaches"], "lane": t.get("lane")}
                for t in data["trains"]
            ]

    rows = sorted(by_video.values(), key=lambda r: r["video"].lower())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"{'Video':<28} {'Detected':>8} {'GT':>6} {'Delta':>6}  Trains")
    print("-" * 72)
    for r in rows:
        det = r.get("detected", "?")
        exp = r.get("expected_gt", "?")
        delta = r.get("delta", "")
        delta_s = f"{delta:+d}" if isinstance(delta, int) else str(delta)
        print(f"{r['video']:<28} {str(det):>8} {str(exp):>6} {delta_s:>6}  {r.get('train_count', '-')}")
    print("-" * 72)
    print(f"Saved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
