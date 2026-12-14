# leaper-go

A small, standard-library-only Go implementation of the core loop behind Leaper:
a learned prefetcher that predicts which key ranges will still be hot after an
LSM-tree compaction, so cache warmup can be targeted instead of blind.

Reference: Lei Yang, Hong Wu, Tieying Zhang, Xuntao Cheng, Feifei Li, Lei Zou,
Yujie Wang, Rongyao Chen, Jianying Wang, Gui Huang. "Leaper: A Learned
Prefetcher for Cache Invalidation in LSM-tree based Storage Engines." PVLDB
13(11): 1976–1989, 2020.

## The problem

Compaction rewrites blocks, so the entries cached under the old block ids are
gone. A read-heavy workload then takes a burst of cold misses just after every
compaction, and plain LRU has no way to know which of the new blocks will be
needed first.

Leaper answers that with a classifier over coarse key ranges. Ranges are cheap
to reason about, they survive compaction (keys do not move), and only two things
are needed: a sampled access history and a prefetch that runs on both sides of
the rewrite.

## Flow

```
access stream
     |
     v
sampled collector (p = 0.01) --> range granularity selector
     |
     v
per-range history --> features (read rate, write rate)
     |
     v
GBDT classifier --> predicted hot ranges
     |
     v
compaction ---------------------------------------------------+
     |                                                        |
     v                                                        v
phase 1: filter hot ranges the rewrite will invalidate    phase 2: prefetch
     |                                                    the survivors
     +-----------------------> LRU block cache <------------------+
```

## Pieces

- **LSM** (`pkg/lsm`) is a base level of sorted 64-key blocks with an L1 write
  buffer and a fixed-capacity LRU block cache. Compaction merges the buffer into
  the base level, mints fresh block ids for the rewritten blocks, and drops
  their cached copies — the invalidation this whole exercise is about.

- **Collector** (`pkg/collector`) samples one access in a hundred and scales it
  back up with the unbiased estimator `N̂ = (S - 1)/P + 1`. Because sampling is
  uniform, the estimate is unbiased even though most accesses are never seen.
  The granularity selector takes the finest candidate range size whose mean
  sampled count per range reaches `MinSamples`; finer ranges give better
  locality but starve the estimator.

- **Model** (`pkg/model`) turns the sampled window counts into two features:
  read rate and write rate in the latest window. A gradient-boosted ensemble of
  regression stumps is fit on logistic loss, each stump on the negative gradient
  of the current prediction with Newton-step leaves, and predicts whether a
  range will be hot in the next window.

- **Prefetcher** (`pkg/prefetch`) runs two phases. Before compaction it filters
  predicted-hot ranges that overlap the rewrite plan, since prefetching a block
  that is about to be invalidated is pure waste, and fetches the rest. After
  compaction it fetches the predicted hot ranges back by their new block ids.
  Overlap is checked with binary search over the sorted block ranges.

## Layout

| Path | Role |
|---|---|
| `pkg/lsm/lsm.go` | base level, L1 write buffer, LRU cache, compaction |
| `pkg/collector/collector.go` | sampled access counts and granularity selection |
| `pkg/model/gbdt.go` | arrival-rate features and boosted-stump classifier |
| `pkg/prefetch/prefetcher.go` | overlap check and two-phase prefetch |
| `cmd/leaper/main.go` | shared workload and strategy comparison table |

## Run

```
go run ./cmd/leaper -keys 65536 -ops 200000 -cycles 8 -cache 512 -seed 7
```

| Flag | Default | Meaning |
|---|---:|---|
| `-keys` | 65536 | key space size |
| `-ops` | 200000 | operations per strategy |
| `-cycles` | 8 | compaction epochs |
| `-cache` | 512 | block cache capacity |
| `-seed` | 7 | workload seed |

The workload is one shared trace with a Zipf-like hot band, replayed against a
fresh LSM and cache for each strategy, so all three see identical accesses.
Read latency is modeled at 1 µs on a cache hit and 120 µs on a miss; the hit
ratio itself is measured, not modeled.

## Measured output

Run on this machine with the default flags:

```
strategy            hit ratio  avg latency  prefetched  wasted
lru only            0.798      25.024µs     0           0
incremental warmup  0.804      24.279µs     6455        4421
leaper              0.831      21.144µs     11360       945

leaper lifts the hit ratio by 3.3 points over lru only and wastes 945 of 11360
prefetched blocks, against 4421 of 6455 for incremental warmup.
```

Leaper recovers 3.3 points of hit ratio over plain LRU and cuts average read
latency by about 15%. Incremental warmup barely moves because it refills the
rewritten blocks in id order, which has no relation to what will be read next;
68% of what it prefetches is invalidated before being read. Leaper wastes only
8.3% of its prefetches, because phase 1 drops the ranges it knows compaction is
about to invalidate.
