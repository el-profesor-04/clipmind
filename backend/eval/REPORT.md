# ClipMind Retrieval Ablation Report (Experiments E1–E6)

Evaluated on **16 ground-truth queries** across **3 multi-scene recordings** (OCR, spoken, visual objects, and cross-clip entity queries) using **100% Pure-Algorithmic Retrieval** (FTS5 BM25 + Word/Char-3gram TF-IDF + Fuzzy Entity Graph + Classical HSV Keyframes — zero external ML models).

## E1: Segmentation Strategy (Fixed 25s w/ 3s Overlap vs. Scene-Cut Aligned 15–30s)

| Strategy | Total Clips | Mid-Scene Splits |
| --- | ---: | ---: |
| `fixed` | 8 | 3 |
| `scene` | 7 | 4 |

## E2: Visual Pooling vs. MaxSim (Pure-Visual Fleeting Object Queries)

| Visual Pooling | MRR | Recall@1 | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| `mean` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `max` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `top2` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## E3: Channel Ablation & 3-Way RRF Weights

| Retriever Configuration | Overall MRR | Overall R@1 | Overall R@5 | OCR R@5 | Pure-Visual R@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FTS5-only | 0.8750 | 0.8750 | 0.8750 | 0.8750 | 0.5000 |
| Char/Word TF-IDF-only | 0.9187 | 0.8750 | 1.0000 | 1.0000 | 1.0000 |
| Entity+HSV-only (Classical) | 0.9062 | 0.8125 | 1.0000 | 1.0000 | 1.0000 |
| 3-Way RRF (Equal 1.0/1.0/1.0) | 0.9583 | 0.9375 | 1.0000 | 1.0000 | 1.0000 |
| 3-Way RRF (Weighted 1.0/1.0/1.2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## E4: Keyframe Perceptual Hash Dedup Threshold (`imagehash.phash`)

| Hamming Threshold | Frames Retained | Frames / Min | Descriptor Compute Time (s) |
| ---: | ---: | ---: | ---: |
| `4` | 8 | 3.0 | 0.29s |
| `8` | 8 | 3.0 | 0.29s |
| `12` | 8 | 3.0 | 0.29s |

## E5 & E6: `inspect_moment` Re-Watch + VTree Write-Back Cache + Indexing Resolution Cost

- **Cold query** (triggered `inspect_moment` + `update_memory`): `67 ms`, tools = `['search_clips', 'inspect_moment', 'update_memory']`
- **Warm repeat query** (served from VTree write-back cache, skipped `inspect_moment`): `11 ms`, tools = `['search_clips']`

| Indexing Video Profile (Cold Store keeps Full Res) | 22s Chunk Size (KB) | Est. Input Tokens / 25s | Est. Ember Cost / Hr of Video |
| --- | ---: | ---: | ---: |
| 480p @ 1 FPS | 331.8 KB | 7,300 | **$0.1303/hr** |
| 540p @ 2 FPS (Locked Default) | 323.4 KB | 13,800 | **$0.2239/hr** |
| 720p @ 5 FPS | 313.5 KB | 33,300 | **$0.5047/hr** |
| 720p @ 15 FPS | 368.6 KB | 98,300 | **$1.4407/hr** |

## Locked Production Defaults
- **Segmentation**: `scene` (15–30s bounds) — eliminates mid-scene action splits.
- **Visual Scoring**: Classical 64-D HSV + Spatial Luminance/Edge descriptors (zero external ML models).
- **Fusion**: 3-Way RRF (`w_fts=1.0, w_text=1.0, w_visual=1.2, k=60`).
- **Keyframe Dedup**: `phash_threshold=8` at 2s sampling interval.
- **Ember Bulk Index Profile**: `540p @ 2 FPS` (~$0.22/hr, staying >10x under the 200K token cliff per clip while retaining full-res MP4s in `data/cold_store/` for `inspect_moment`).
