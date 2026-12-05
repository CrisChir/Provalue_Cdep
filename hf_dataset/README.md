<!--
Static reference copy of the Hugging Face dataset card.
The live card at https://huggingface.co/datasets/Bgeorge/ProvalueCdep is generated
by scripts/upload_to_huggingface.py at upload time, with the statistics of the
actual upload (clip counts, hours, shard counts and sizes) filled in.
-->

---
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

ProvalueCDEP is a multimodal corpus of Romanian parliamentary speech derived from the public video archive of the Chamber of Deputies of Romania ([cdep.ro](https://www.cdep.ro)). Each sample is a 30-second segment from a plenary or committee session recording, paired with a Romanian transcript, the matching video clip and a face thumbnail.

## Dataset description

| Modality | Format | Details |
|----------|--------|---------|
| Audio | WAV | 24 kHz, 16-bit PCM, stereo (2 channels), 30-second clips |
| Transcript | TXT | Romanian, generated with faster-whisper (medium model) |
| Video | MP4 | 30-second clip matching the audio segment |
| Face thumbnail | JPEG | Crop of the first detected face in the segment |
| Metadata | Parquet + JSON | Clip index, durations, transcripts, shard assignment |

Segments were extracted under the condition that at least one face was detected in the segment. The material is authentic footage and is intended to serve as the genuine ("real") class for deepfake detection research, as well as speech-to-text training data for Romanian.

## Statistics

The final statistics (clip count, total hours, shard counts and sizes) are generated automatically at upload time by `scripts/upload_to_huggingface.py` and recorded in `metadata/dataset_statistics.json`.

## Source and attribution

The source recordings are the property of the Chamber of Deputies of Romania, which permits reproduction for non-commercial purposes, with the integrity of the reproduced elements preserved and the source mentioned. When using this dataset, credit: **Source: Camera Deputaților (cdep.ro)**.

## Repository structure

```text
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

Inside a shard, every clip is stored under its clip id with one file per modality, for example `cdep_15_s0300.wav`, `cdep_15_s0300.txt` and `cdep_15_s0300.json`. The JSON sidecar carries the clip id, duration, transcript, language and attribution metadata.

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

The project repository contains a complete usage notebook covering metadata exploration, streaming both splits, local shard extraction and training recipes: [CrisChir/Provalue_Cdep on GitHub](https://github.com/CrisChir/Provalue_Cdep).

## Intended use and limitations

- Romanian speech-to-text fine-tuning (24 kHz stereo audio paired with transcripts; mix down to mono for mono-only models).
- Deepfake detection: authentic ("real") footage of public speakers. Any synthetic samples used alongside must be clearly labelled as artificially generated.
- Non-commercial use only; the transcripts are automatic and may contain errors.
- The recordings feature public figures in public sessions; avoid individual profiling and respect GDPR data-minimisation principles in downstream projects.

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
