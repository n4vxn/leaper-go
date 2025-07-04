// Command leaper replays one synthetic LSM workload under three cache
// strategies and prints hit ratio, average read latency, and prefetch cost
// side by side.
package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"text/tabwriter"
	"time"

	"github.com/n4vxn/leaper-go/pkg/collector"
	"github.com/n4vxn/leaper-go/pkg/lsm"
	"github.com/n4vxn/leaper-go/pkg/model"
	"github.com/n4vxn/leaper-go/pkg/prefetch"
)

const (
	sampleP   = 0.01 // collector sampling probability
	readRatio = 0.85 // share of reads in the trace
	hotQuant  = 0.8  // top quintile of a window counts as hot
	hotThresh = 0.55 // model probability needed to prefetch
	compactAt = 8    // L1 blocks that trigger a compaction
	hitCost   = time.Microsecond
	missCost  = 120 * time.Microsecond
)

type op struct {
	key   uint64
	write bool
}

type strategy int

const (
	lru strategy = iota
	warmup
	leaper
)

type result struct {
	name       string
	hit        float64
	avg        time.Duration
	prefetched int
	wasted     int
}

func main() {
	keys := flag.Uint64("keys", lsm.KeySpace, "key space size")
	ops := flag.Int("ops", 200000, "operations per strategy")
	cycles := flag.Int("cycles", 8, "compaction epochs")
	seed := flag.Int64("seed", 7, "workload seed")
	cache := flag.Int("cache", 512, "block cache capacity")
	flag.Parse()
	trace := buildTrace(*keys, *ops, *seed)
	results := []result{
		run("lru only", trace, *keys, *cache, *cycles, lru),
		run("incremental warmup", trace, *keys, *cache, *cycles, warmup),
		run("leaper", trace, *keys, *cache, *cycles, leaper),
	}
	w := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, "strategy\thit ratio\tavg latency\tprefetched\twasted")
	for _, r := range results {
		fmt.Fprintf(w, "%s\t%.3f\t%s\t%d\t%d\n", r.name, r.hit, r.avg, r.prefetched, r.wasted)
	}
	w.Flush()
	base, leap := results[0], results[2]
	fmt.Printf("\nleaper lifts the hit ratio by %.1f points over lru only and wastes %d of %d "+
		"prefetched blocks, against %d of %d for incremental warmup.\n",
		(leap.hit-base.hit)*100, leap.wasted, leap.prefetched, results[1].wasted, results[1].prefetched)
}

// buildTrace draws one read/write trace shared by every strategy. Keys are
// Zipf-like: most accesses land in a hot band, the rest is uniform noise.
func buildTrace(keys uint64, ops int, seed int64) []op {
	rng := rand.New(rand.NewSource(seed))
	trace := make([]op, ops)
	span := keys * 3 / 8
	for i := range trace {
		u := rng.Float64()
		key := uint64(rng.Intn(int(keys)))
		if rng.Float64() < 0.9 { // 90% of ops target the hot band
			key = keys/3 + span - uint64(u*u*u*float64(span))
		}
		trace[i] = op{key: key, write: rng.Float64() >= readRatio}
	}
	return trace
}

func run(name string, trace []op, keys uint64, capacity, cycles int, s strategy) result {
	tree, cache := lsm.New(keys), lsm.NewCache(capacity)
	tree.Cache = cache
	// Pick a range granularity from the first epoch, as the collector would
	// once a window of traffic has arrived.
	probe, prng := collector.New(sampleP), rand.New(rand.NewSource(11))
	for i := 0; i < len(trace)/cycles; i++ {
		probe.Observe(trace[i].key/collector.BaseGranularity, prng)
	}
	g := collector.SelectGranularity(probe.CountsAt(collector.BaseGranularity))
	ranges := int((keys + uint64(g) - 1) / uint64(g))
	pref := prefetch.New(cache, tree, &model.Model{})
	hist, coll, srng := model.NewHistory(ranges, cycles), collector.New(sampleP), rand.New(rand.NewSource(99))
	var hot []prefetch.Range
	perCycle := len(trace) / cycles
	for c := 0; c < cycles; c++ {
		for i := c * perCycle; i < min((c+1)*perCycle, len(trace)); i++ {
			o := trace[i]
			if o.write {
				pref.Write(o.key)
			} else {
				pref.Read(o.key)
			}
			if s == leaper && coll.Observe(o.key/collector.BaseGranularity, srng) {
				hist.Observe(o.key/uint64(g), c, o.write)
			}
			if tree.Pending() >= compactAt {
				compact(tree, pref, s, hot)
			}
		}
		if s == leaper && c >= 1 {
			pref.Fit(hist.Samples(c, hotQuant))
			feats := make([]model.Features, ranges)
			for r := range feats {
				feats[r] = hist.FeaturesAt(uint64(r), c+1)
			}
			hot = pref.Predict(feats, g, hotThresh)
		}
	}
	reads := cache.Hits + cache.Misses
	avg := time.Duration(float64(cache.Hits)*float64(hitCost)+
		float64(cache.Misses)*float64(missCost)) / time.Duration(reads)
	return result{name, float64(cache.Hits) / float64(reads), avg, pref.Prefetched, pref.Wasted}
}

// compact runs one compaction under the given strategy. Leaper filters before
// the rewrite and refills after it; warmup refills a tenth of the rewritten
// blocks in ascending id order.
func compact(tree *lsm.LSM, pref *prefetch.Prefetcher, s strategy, hot []prefetch.Range) {
	plan := tree.Plan()
	if s == leaper {
		pref.PreCompact(hot, []prefetch.Range{plan})
	}
	pref.Settle(tree.Compact())
	if s == warmup {
		ids := tree.BlockRanges(plan.Lo, plan.Hi)
		pref.PrefetchIDs(ids[:len(ids)/10])
	} else if s == leaper {
		pref.PostCompact(hot)
	}
}
