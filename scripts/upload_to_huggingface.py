#!/usr/bin/env python3
"""ProvalueCDEP - package the scraped CDEP dataset and upload it to the Hugging Face Hub.

This script does NOT scrape anything. It only repackages the files produced by the
scraping pipeline (24 kHz WAV audio, Romanian TXT transcripts, MP4 video sequences
and JPEG face thumbnails) into a Hub-friendly layout:

- WebDataset TAR shards for the speech and visual modalities. The source folder holds
  roughly four files per clip (about 60,000 files in total), which cannot be hosted
  as raw files on the Hub (recommended fewer than 100k files per repository, at most
  10,000 files per folder, 50-100 files per commit). Sharding reduces the repository
  to a few hundred TAR files.
- A consolidated metadata Parquet file plus a statistics JSON for indexing and
  dataset exploration without downloading any media.
- A generated dataset card (README.md) with the final statistics.

The upload uses huggingface_hub's resumable ``upload_large_folder`` and the whole
run is safe to re-run: existing shards are reused and already uploaded files are
skipped.

Usage (run on the server that hosts the dataset):

    pip install -r requirements-server.txt
    export HF_TOKEN="hf_..."        # token with write access; never hardcode it
    python upload_to_huggingface.py \
        --dataset-dir /home/cristic/fine_tuned_deepfake_detector/Emilia_Dataset_15k_24kHz \
        --repo-id Bgeorge/ProvalueCdep \
        --dry-run                   # first pass: validation report only
    python upload_to_huggingface.py \
        --dataset-dir /home/cristic/fine_tuned_deepfake_detector/Emilia_Dataset_15k_24kHz \
        --repo-id Bgeorge/ProvalueCdep                 # pack and upload (resumable)

If the parallel upload is rate-limited by the Hub (HTTP 429), switch to the gentle
sequential mode; both modes are resumable and skip already-uploaded files:

    python upload_to_huggingface.py \
        --dataset-dir /home/cristic/fine_tuned_deepfake_detector/Emilia_Dataset_15k_24kHz \
        --repo-id Bgeorge/ProvalueCdep \
        --upload-only --upload-mode sequential
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tarfile
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    sys.exit("pandas is required. Run: pip install -r requirements-server.txt")

REPO_ID_DEFAULT = "Bgeorge/ProvalueCdep"
SOURCE_NAME = "Camera Deputaților (cdep.ro)"
LICENSE_ID = "cc-by-nc-4.0"
SHARD_NAME_WIDTH = 5

# ---------------------------------------------------------------------------
# Dataset card template. Tokens written as {{name}} are replaced at run time.
# ---------------------------------------------------------------------------

CARD_TEMPLATE = """---
license: cc-by-nc-4.0
language:
- ro
pretty_name: ProvalueCDEP - Romanian Parliamentary Speech and Video Corpus
task_categories:
- automatic-speech-recognition
tags:
- romanian
- speech
- audio
- video
- parliament
- deepfake-detection
- webdataset
size_categories:
- 10K<n<100K
---

# ProvalueCDEP: Romanian Parliamentary Speech and Video Corpus

ProvalueCDEP is a multimodal corpus of Romanian parliamentary speech derived from the
public video archive of the Chamber of Deputies of Romania
([cdep.ro](https://www.cdep.ro)). Each sample is a 30-second segment from a plenary or
committee session recording, paired with a Romanian transcript, the matching video clip
and a face thumbnail.

## Dataset description

| Modality | Format | Details |
|----------|--------|---------|
| Audio | WAV | {{audio_description}}, 30-second clips |
| Transcript | TXT | Romanian, generated with faster-whisper (medium model) |
| Video | MP4 | 30-second clip matching the audio segment |
| Face thumbnail | JPEG | Crop of the first detected face in the segment |
| Metadata | Parquet + JSON | Clip index, durations, transcripts, shard assignment |

Segments were extracted under the condition that at least one face was detected in the
segment. The material is authentic footage and is intended to serve as the genuine
("real") class for deepfake detection research, as well as speech-to-text training
data for Romanian.

## Statistics (generated automatically at upload time)

- Clips: {{num_clips}}
- Total audio duration: {{total_hours}} hours
- Samples per shard: {{samples_per_shard}}
- Speech shards: {{speech_summary}}
- Visual shards: {{visual_summary}}
- Generated: {{generated_at}}

## Source and attribution

The source recordings are the property of the Chamber of Deputies of Romania, which
permits reproduction for non-commercial purposes, with the integrity of the reproduced
elements preserved and the source mentioned. When using this dataset, credit:
**Source: Camera Deputaților (cdep.ro)**.

## Repository structure

```
Bgeorge/ProvalueCdep
├── README.md                              # this dataset card
├── metadata/
│   ├── provalue_cdep_metadata.parquet     # consolidated index of all clips
│   └── dataset_statistics.json            # counts, sizes and shard map
├── speech/                                # WebDataset shards: WAV + TXT + JSON
│   ├── provalue_cdep_speech-00000.tar
│   └── ...
└── visual/                                # WebDataset shards: MP4 + JPEG + JSON
    ├── provalue_cdep_visual-00000.tar
    └── ...
```

Inside a shard, every clip is stored under its clip id with one file per modality,
for example `cdep_15_s0300.wav`, `cdep_15_s0300.txt` and `cdep_15_s0300.json`. The
JSON sidecar carries the clip id, duration, transcript, language and attribution
metadata.

## Loading the dataset

### Metadata only (no media download)

```python
import json
import pandas as pd
from huggingface_hub import hf_hub_download

repo_id = "Bgeorge/ProvalueCdep"
stats = json.load(open(hf_hub_download(repo_id, "metadata/dataset_statistics.json", repo_type="dataset")))
df = pd.read_parquet(hf_hub_download(repo_id, "metadata/provalue_cdep_metadata.parquet", repo_type="dataset"))
```

### Streaming (recommended for large-scale use)

```python
from datasets import load_dataset

def shard_urls(split):
    info = stats["splits"][split]
    base = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{info['directory']}"
    return [f"{base}/{info['shard_prefix']}{i:0{info['shard_name_width']}d}.tar"
            for i in range(info["num_shards"])]

speech = load_dataset("webdataset", data_files={"train": shard_urls("speech")},
                      split="train", streaming=True)
```

See the project repository for a complete usage notebook covering metadata
exploration, streaming both splits, local shard extraction and training recipes.

## Intended use and limitations

- Romanian speech-to-text fine-tuning (24 kHz stereo audio paired with transcripts; mix down to mono for mono-only models).
- Deepfake detection: authentic ("real") footage of public speakers. Any synthetic
  samples used alongside must be clearly labelled as artificially generated.
- Non-commercial use only; the transcripts are automatic and may contain errors.
- The recordings feature public figures in public sessions; avoid individual
  profiling and respect GDPR data-minimisation principles in downstream projects.

## Citation

```bibtex
@dataset{provaluecdep2026,
  author  = {Chirita, Cristian},
  title   = {ProvalueCDEP: A Romanian Parliamentary Speech and Video Corpus},
  year    = {2026},
  url     = {https://huggingface.co/datasets/Bgeorge/ProvalueCdep},
  note    = {Audio, transcripts, video and face thumbnails derived from the public
             archive of the Chamber of Deputies of Romania (cdep.ro)}
}
```
"""

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class SampleRecord:
    clip_id: str
    wav: Path
    txt: Path | None
    mp4: Path | None
    jpg: Path | None
    text: str
    duration: float


@dataclass
class ValidationReport:
    total_rows: int
    kept: int
    missing_wav: list[str]
    missing_txt: int
    missing_mp4: int
    missing_jpg: int
    orphan_counts: dict[str, int]
    size_bytes: dict[str, int]
    audio_params: dict | None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def human(nbytes: float) -> str:
    value = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{value:,.1f} TB"


def read_audio_params(wav_path: Path) -> dict:
    with wave.open(str(wav_path), "rb") as reader:
        return {
            "sampling_rate_hz": reader.getframerate(),
            "channels": reader.getnchannels(),
            "bits_per_sample": reader.getsampwidth() * 8,
            "format": "wav",
        }


def load_manifest(dataset_dir: Path) -> pd.DataFrame:
    """Load the clip manifest produced by the scraping pipeline."""
    csv_path = dataset_dir / "audio_text_map.csv"
    jsonl_path = dataset_dir / "emilia_metadata.jsonl"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "wav" not in df.columns or "text" not in df.columns:
            raise SystemExit(f"Manifest {csv_path} is missing required columns (wav, text).")
        if "id" not in df.columns:
            df["id"] = df["wav"].astype(str).apply(lambda p: Path(p).stem)
        if "duration" not in df.columns:
            df["duration"] = 30.0
        if "video" not in df.columns:
            df["video"] = None
        return df

    if jsonl_path.exists():
        rows = []
        with open(jsonl_path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                wav = entry.get("wav", "")
                rows.append(
                    {
                        "id": Path(wav).stem,
                        "wav": wav,
                        "text": entry.get("text", ""),
                        "duration": float(entry.get("duration", 30.0)),
                        "video": None,
                    }
                )
        return pd.DataFrame(rows)

    raise SystemExit(
        "No manifest found. Expected audio_text_map.csv or emilia_metadata.jsonl "
        f"inside {dataset_dir}."
    )


def resolve_records(df: pd.DataFrame, dataset_dir: Path, strict: bool) -> tuple[list[SampleRecord], ValidationReport]:
    records: list[SampleRecord] = []
    missing_wav: list[str] = []
    seen: set[str] = set()
    duplicates = 0
    missing_txt = missing_mp4 = missing_jpg = 0
    size_bytes = {"wav": 0, "txt": 0, "mp4": 0, "jpg": 0}
    audio_params: dict | None = None

    for _, row in df.iterrows():
        clip_id = str(row["id"]).strip()
        if not clip_id or clip_id in seen:
            duplicates += 1
            continue
        seen.add(clip_id)

        wav_rel = str(row["wav"]).strip()
        wav = dataset_dir / wav_rel
        if not wav.exists():
            missing_wav.append(clip_id)
            continue

        txt = dataset_dir / "CDEP_2026" / "TXT" / f"{clip_id}.txt"
        if not txt.exists():
            missing_txt += 1
            txt = None

        video_rel = row.get("video")
        if isinstance(video_rel, str) and video_rel.strip():
            mp4 = dataset_dir / video_rel.strip()
        else:
            mp4 = dataset_dir / "video_sequences" / f"{clip_id}.mp4"
        if not mp4.exists():
            missing_mp4 += 1
            mp4 = None

        jpg = dataset_dir / "face_thumbnails" / f"{clip_id}.jpg"
        if not jpg.exists():
            missing_jpg += 1
            jpg = None

        text = "" if pd.isna(row["text"]) else str(row["text"])
        duration = 30.0 if pd.isna(row.get("duration")) else float(row["duration"])

        size_bytes["wav"] += wav.stat().st_size
        if txt:
            size_bytes["txt"] += txt.stat().st_size
        if mp4:
            size_bytes["mp4"] += mp4.stat().st_size
        if jpg:
            size_bytes["jpg"] += jpg.stat().st_size

        if audio_params is None:
            try:
                audio_params = read_audio_params(wav)
            except Exception:
                audio_params = None

        records.append(
            SampleRecord(
                clip_id=clip_id,
                wav=wav,
                txt=txt,
                mp4=mp4,
                jpg=jpg,
                text=text,
                duration=duration,
            )
        )

    if strict and missing_wav:
        raise SystemExit(
            f"Strict mode: {len(missing_wav)} clips have a missing WAV file. "
            "Fix the manifest or rerun without --strict."
        )

    orphans = find_orphans(dataset_dir, seen)
    report = ValidationReport(
        total_rows=len(df),
        kept=len(records),
        missing_wav=missing_wav,
        missing_txt=missing_txt,
        missing_mp4=missing_mp4,
        missing_jpg=missing_jpg,
        orphan_counts=orphans,
        size_bytes=size_bytes,
        audio_params=audio_params,
    )
    if duplicates:
        print(f"[warn] {duplicates} duplicate clip ids were skipped in the manifest.")
    return records, report


def find_orphans(dataset_dir: Path, known_ids: set[str]) -> dict[str, int]:
    """Count files on disk that are not referenced by the manifest."""
    candidates = {
        "CDEP_2026/WAV": ".wav",
        "CDEP_2026/TXT": ".txt",
        "video_sequences": ".mp4",
        "face_thumbnails": ".jpg",
    }
    orphans: dict[str, int] = {}
    for folder, ext in candidates.items():
        directory = dataset_dir / folder
        if not directory.is_dir():
            continue
        count = 0
        for path in directory.iterdir():
            if path.suffix.lower() == ext and path.stem not in known_ids:
                count += 1
        orphans[folder] = count
    return orphans


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def sample_metadata(rec: SampleRecord, split: str) -> dict:
    return {
        "id": rec.clip_id,
        "duration": rec.duration,
        "language": "ro",
        "text": rec.text,
        "split": split,
        "label": "real",
        "source": SOURCE_NAME,
        "license": LICENSE_ID,
    }


def add_member(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
    tar.add(str(path), arcname=arcname)


def add_json_member(tar: tarfile.TarFile, arcname: str, payload: dict) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def chunked(items: list, size: int) -> Iterable[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_shards(
    records: list[SampleRecord],
    split: str,
    staging_root: Path,
    samples_per_shard: int,
) -> dict:
    """Pack one modality split into WebDataset TAR shards. Returns split statistics."""
    split_dir = staging_root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"provalue_cdep_{split}-"
    size_bytes = 0
    num_shards = 0
    shard_of: dict[str, str] = {}

    for shard_idx, chunk in enumerate(chunked(sorted(records, key=lambda r: r.clip_id), samples_per_shard)):
        shard_name = f"{prefix}{shard_idx:0{SHARD_NAME_WIDTH}d}.tar"
        shard_path = split_dir / shard_name
        if shard_path.exists():
            print(f"[skip] {shard_name} already exists (resume).")
            size_bytes += shard_path.stat().st_size
            num_shards += 1
            for rec in chunk:
                shard_of[rec.clip_id] = f"{split}/{shard_name}"
            continue

        with tarfile.open(shard_path, "w") as tar:
            for rec in chunk:
                if split == "speech":
                    add_member(tar, rec.wav, f"{rec.clip_id}.wav")
                    if rec.txt is not None:
                        add_member(tar, rec.txt, f"{rec.clip_id}.txt")
                else:  # visual
                    if rec.mp4 is None:
                        continue
                    add_member(tar, rec.mp4, f"{rec.clip_id}.mp4")
                    if rec.jpg is not None:
                        add_member(tar, rec.jpg, f"{rec.clip_id}.jpg")
                add_json_member(tar, f"{rec.clip_id}.json", sample_metadata(rec, split))
                shard_of[rec.clip_id] = f"{split}/{shard_name}"

        size_bytes += shard_path.stat().st_size
        num_shards += 1
        print(f"[done] {shard_name}: {len(chunk)} samples, {human(shard_path.stat().st_size)}")

    return {
        "directory": split,
        "shard_prefix": prefix,
        "shard_name_width": SHARD_NAME_WIDTH,
        "num_shards": num_shards,
        "num_samples": len(records),
        "samples_per_shard": samples_per_shard,
        "size_bytes": size_bytes,
    }


def build_metadata(
    records: list[SampleRecord],
    split_stats: dict[str, dict],
    staging_root: Path,
    samples_per_shard: int,
) -> pd.DataFrame:
    """Write the consolidated Parquet index and return the frame."""
    shard_of: dict[str, dict[str, str]] = {}
    for split, info in split_stats.items():
        # Only assign shards of a split to records that were actually packed into it.
        eligible = [r for r in records if (r.mp4 is not None if split == "visual" else r.wav is not None)]
        records_sorted = sorted(eligible, key=lambda r: r.clip_id)
        for shard_idx, chunk in enumerate(chunked(records_sorted, samples_per_shard)):
            name = f"{info['shard_prefix']}{shard_idx:0{info['shard_name_width']}d}.tar"
            for rec in chunk:
                shard_of.setdefault(rec.clip_id, {})[split] = f"{info['directory']}/{name}"

    rows = []
    for rec in records:
        shards = shard_of.get(rec.clip_id, {})
        rows.append(
            {
                "id": rec.clip_id,
                "duration": rec.duration,
                "text": rec.text,
                "language": "ro",
                "label": "real",
                "wav": f"{rec.clip_id}.wav",
                "txt": f"{rec.clip_id}.txt" if rec.txt else None,
                "mp4": f"{rec.clip_id}.mp4" if rec.mp4 else None,
                "jpg": f"{rec.clip_id}.jpg" if rec.jpg else None,
                "speech_shard": shards.get("speech"),
                "visual_shard": shards.get("visual"),
                "source": SOURCE_NAME,
                "license": LICENSE_ID,
            }
        )
    df = pd.DataFrame(rows)

    metadata_dir = staging_root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = metadata_dir / "provalue_cdep_metadata.parquet"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(metadata_dir / "provalue_cdep_metadata.csv.gz", index=False, compression="gzip")
    print(f"[done] metadata index: {len(df):,} rows -> {parquet_path.name} (+ csv.gz copy)")
    return df


def build_statistics(
    records: list[SampleRecord],
    split_stats: dict,
    audio_params: dict | None,
    repo_id: str,
    staging_root: Path,
) -> dict:
    total_seconds = sum(rec.duration for rec in records)
    stats = {
        "dataset": "ProvalueCDEP",
        "hf_repo_id": repo_id,
        "source": SOURCE_NAME,
        "license": LICENSE_ID,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "num_clips": len(records),
        "total_audio_hours": round(total_seconds / 3600.0, 2),
        "segment_seconds": sorted({rec.duration for rec in records})[:1] or [30.0],
        "audio": audio_params
        or {"sampling_rate_hz": 24000, "channels": 1, "bits_per_sample": 16, "format": "wav"},
        "splits": split_stats,
    }
    if stats["segment_seconds"]:
        stats["segment_seconds"] = float(stats["segment_seconds"][0])

    path = staging_root / "metadata" / "dataset_statistics.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)
    print(f"[done] statistics written -> {path.relative_to(staging_root)}")
    return stats


def build_dataset_card(stats: dict, staging_root: Path, card_template: str) -> Path:
    speech = stats["splits"].get("speech", {})
    visual = stats["splits"].get("visual", {})
    speech_summary = (
        f"{speech['num_shards']} shards, {human(speech['size_bytes'])}"
        if speech
        else "not included in this upload"
    )
    visual_summary = (
        f"{visual['num_shards']} shards, {human(visual['size_bytes'])}"
        if visual
        else "not included in this upload"
    )
    audio = stats["audio"]
    audio_description = (
        f"{audio['sampling_rate_hz'] / 1000:.0f} kHz, {audio['bits_per_sample']}-bit PCM, "
        f"{'mono' if audio['channels'] == 1 else f'{audio['channels']} channels'}"
    )
    card = (
        card_template.replace("{{num_clips}}", f"{stats['num_clips']:,}")
        .replace("{{total_hours}}", f"{stats['total_audio_hours']:,.1f}")
        .replace("{{samples_per_shard}}", str(speech.get("samples_per_shard", 0)))
        .replace("{{speech_summary}}", speech_summary)
        .replace("{{visual_summary}}", visual_summary)
        .replace("{{audio_description}}", audio_description)
        .replace("{{generated_at}}", stats["generated_at"])
    )
    path = staging_root / "README.md"
    path.write_text(card, encoding="utf-8")
    print(f"[done] dataset card written -> {path.relative_to(staging_root)}")
    return path


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------


def print_report(report: ValidationReport, args: argparse.Namespace) -> None:
    print("=" * 72)
    print("VALIDATION REPORT")
    print("=" * 72)
    print(f"Manifest rows:           {report.total_rows:,}")
    print(f"Usable clips:            {report.kept:,}")
    print(f"Missing WAV (skipped):   {len(report.missing_wav):,}")
    if report.missing_wav:
        preview = ", ".join(report.missing_wav[:5])
        print(f"  first missing ids:    {preview}{' ...' if len(report.missing_wav) > 5 else ''}")
    print(f"Missing TXT (optional):  {report.missing_txt:,}")
    print(f"Missing MP4 (optional):  {report.missing_mp4:,}")
    print(f"Missing JPG (optional):  {report.missing_jpg:,}")
    print("-" * 72)
    for key, value in report.size_bytes.items():
        print(f"{key.upper():10} total on disk: {human(value)}")
    print(f"TOTAL:     {human(sum(report.size_bytes.values()))}")
    print("-" * 72)
    if report.orphan_counts:
        for folder, count in report.orphan_counts.items():
            print(f"Orphan files in {folder}: {count:,}")
    if report.audio_params:
        print(f"Audio parameters:        {report.audio_params}")
    print("=" * 72)

    total = report.kept
    sps = args.samples_per_shard
    num_shards = max(1, -(-total // sps)) if total else 0
    print("PACKING PLAN")
    print(f"Splits:                  {args.splits}")
    print(f"Samples per shard:       {sps}")
    print(f"Shards per split:        {num_shards:,}")
    print(f"Total files on the Hub:  ~{num_shards * len(args.splits) + 3:,} (well below the 100k limit)")
    print(f"Files per folder:        ~{num_shards:,} (below the 10,000 limit)" if num_shards < 10000 else "WARNING: folder would exceed 10,000 files")
    print("=" * 72)


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def upload_sequential(
    api,
    staging_root: Path,
    repo_id: str,
    max_attempts: int = 5,
    pause_between_files: float = 2.0,
) -> None:
    """Upload staged files one at a time, minimising request pressure on the Hub.

    This is the recommended fallback when the parallel mode (upload_large_folder)
    hits HTTP 429 rate limits on the preupload endpoint: a single request is in
    flight at any moment, with generous backoff on failure. Files already on the
    Hub are skipped, so the run can be interrupted and resumed at any time.
    """
    staged = sorted(p for p in staging_root.rglob("*") if p.is_file() and ".cache" not in p.parts)
    total_bytes = sum(p.stat().st_size for p in staged)
    print(f"[sequential] {len(staged)} staged files, {human(total_bytes)} in total.")

    remote_files: set[str] = set()
    for attempt in range(1, max_attempts + 1):
        try:
            remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
            break
        except Exception as exc:
            wait = 60 * attempt
            print(f"[sequential] listing repository failed ({exc}); retry {attempt}/{max_attempts} in {wait}s.")
            time.sleep(wait)
    else:
        raise SystemExit("Could not list repository files after several retries. Check the token and network.")

    uploaded = 0
    failed = 0
    for index, path in enumerate(staged, start=1):
        rel = path.relative_to(staging_root).as_posix()
        if rel in remote_files:
            print(f"[{index}/{len(staged)}] {rel}: already on the Hub, skipping.")
            continue
        for attempt in range(1, max_attempts + 1):
            try:
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=rel,
                    repo_id=repo_id,
                    repo_type="dataset",
                )
                uploaded += 1
                print(f"[{index}/{len(staged)}] {rel}: uploaded.")
                break
            except Exception as exc:
                print(f"[{index}/{len(staged)}] {rel}: attempt {attempt}/{max_attempts} failed ({exc}).")
                if attempt == max_attempts:
                    failed += 1
                    print(f"[warn] {rel}: giving up for now; re-run this script to resume from here.")
                else:
                    wait = 60 * attempt
                    print(f"[sequential] retrying in {wait}s.")
                    time.sleep(wait)
        time.sleep(pause_between_files)

    print(f"[sequential] finished: {uploaded} uploaded, {failed} failed this run "
          f"({len(staged) - uploaded - failed} skipped as already present).")


def upload(staging_root: Path, repo_id: str, token: str | None, mode: str = "batch") -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required. Run: pip install -r requirements-server.txt") from exc

    api = HfApi(token=token)
    try:
        who = api.whoami()
        if isinstance(who, dict):
            name = who.get("name") or who.get("fullname") or "unknown"
        else:
            name = getattr(who, "name", None) or getattr(who, "fullname", None) or "unknown"
        print(f"[auth] authenticated as: {name}")
    except Exception as exc:
        raise SystemExit(
            "Authentication failed. Set a write token first, e.g. "
            "export HF_TOKEN=hf_... (do not hardcode tokens in scripts)."
        ) from exc

    print(f"[hub] ensuring repository {repo_id} exists (dataset).")
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    if mode == "sequential":
        print(f"[hub] sequential upload of {staging_root} (one file at a time).")
        upload_sequential(api, staging_root, repo_id)
    else:
        print(f"[hub] uploading {staging_root} with resumable upload_large_folder.")
        print("[hub] already-uploaded files are skipped automatically; re-run on failure.")
        api.upload_large_folder(repo_id=repo_id, folder_path=str(staging_root), repo_type="dataset")

    print("[hub] verifying repository contents.")
    remote_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    # Ignore the client's internal state folder (created by upload_large_folder).
    local_files = {
        str(p.relative_to(staging_root))
        for p in staging_root.rglob("*")
        if p.is_file() and ".cache" not in p.parts
    }
    missing = sorted(local_files - remote_files)
    if missing:
        print(f"[warn] {len(missing)} staged file(s) missing on the Hub; re-run this script to resume.")
        for name in missing[:10]:
            print(f"  - {name}")
    else:
        print(f"[ok] all {len(local_files)} staged file(s) present on the Hub.")
        print(f"[done] dataset published: https://huggingface.co/datasets/{repo_id}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package the scraped ProvalueCDEP dataset and upload it to the Hugging Face Hub. No scraping is performed."
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
        help="Path to the scraped dataset folder, e.g. /home/cristic/fine_tuned_deepfake_detector/Emilia_Dataset_15k_24kHz",
    )
    parser.add_argument("--repo-id", default=REPO_ID_DEFAULT, help="Target dataset repository id.")
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("provalue_cdep_hf_staging"),
        help="Directory where shards and metadata are staged (default: ./provalue_cdep_hf_staging).",
    )
    parser.add_argument(
        "--samples-per-shard", type=int, default=200, help="Number of clips packed per TAR shard (default: 200)."
    )
    parser.add_argument(
        "--splits",
        default="speech,visual",
        help="Comma-separated splits to package: speech, visual (default: speech,visual).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the validation report and packing plan, then exit.")
    parser.add_argument("--build-only", action="store_true", help="Stage shards and metadata without uploading.")
    parser.add_argument("--upload-only", action="store_true", help="Upload an existing staging directory without rebuilding.")
    parser.add_argument(
        "--upload-mode",
        choices=("batch", "sequential"),
        default="batch",
        help="batch: resumable parallel upload_large_folder (default). sequential: one file at a "
             "time, the fallback when the Hub rate-limits the parallel mode with HTTP 429.",
    )
    parser.add_argument("--strict", action="store_true", help="Abort if any WAV referenced by the manifest is missing.")
    parser.add_argument(
        "--token-env",
        default="HF_TOKEN",
        help="Environment variable holding the Hugging Face write token (default: HF_TOKEN).",
    )
    parser.add_argument(
        "--card-template",
        type=Path,
        default=None,
        help="Optional path to a dataset card template with {{tokens}} (default: the embedded template).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = [s for s in args.splits if s not in {"speech", "visual"}]
    if unknown:
        raise SystemExit(f"Unknown splits: {unknown}. Valid splits: speech, visual.")

    dataset_dir: Path = args.dataset_dir
    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {dataset_dir}")

    staging_root: Path = args.staging_dir / "repo_root"
    card_template = CARD_TEMPLATE
    if args.card_template and args.card_template.exists():
        card_template = args.card_template.read_text(encoding="utf-8")

    if not args.upload_only:
        print(f"Loading manifest from {dataset_dir} ...")
        manifest = load_manifest(dataset_dir)
        records, report = resolve_records(manifest, dataset_dir, strict=args.strict)
        print_report(report, args)
        if args.dry_run or not records:
            print("Dry run complete." if args.dry_run else "No usable records found.")
            return

        speech_records = [
            r for r in records if r.wav is not None
        ]
        visual_records = [r for r in records if r.mp4 is not None]

        split_stats: dict[str, dict] = {}
        if "speech" in args.splits and speech_records:
            split_stats["speech"] = build_shards(speech_records, "speech", staging_root, args.samples_per_shard)
        if "visual" in args.splits and visual_records:
            split_stats["visual"] = build_shards(visual_records, "visual", staging_root, args.samples_per_shard)

        if not split_stats:
            raise SystemExit("Nothing to package: no records matched the selected splits.")

        build_metadata(records, split_stats, staging_root, args.samples_per_shard)
        stats = build_statistics(records, split_stats, report.audio_params, args.repo_id, staging_root)
        build_dataset_card(stats, staging_root, card_template)

    if args.build_only or args.dry_run:
        print("Staging complete. Re-run without --build-only to upload.")
        return

    token = os.environ.get(args.token_env)
    if not token:
        print(f"[note] environment variable {args.token_env} is not set; huggingface_hub will "
              "fall back to a previously stored login (huggingface-cli login).")
    upload(staging_root, args.repo_id, token, mode=args.upload_mode)


if __name__ == "__main__":
    main()
