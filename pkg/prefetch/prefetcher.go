// Package prefetch implements Leaper's two-phase prefetch around compaction:
// predicted-hot ranges are filtered against the rewrite plan before compaction
// and fetched back into the cache afterwards.
package prefetch

import (
	"sort"

	"github.com/n4vxn/leaper-go/pkg/lsm"
	"github.com/n4vxn/leaper-go/pkg/model"
)

// Range is an inclusive span of keys, shared with the LSM package.
type Range = lsm.Range

// Overlaps returns the intersections of two sorted, disjoint range slices.
func Overlaps(a, b []Range) []Range {
	var out []Range
	for _, r := range a {
		for i := sort.Search(len(b), func(i int) bool { return b[i].Hi >= r.Lo }); i < len(b) && b[i].Lo <= r.Hi; i++ {
			out = append(out, Range{Lo: max(r.Lo, b[i].Lo), Hi: min(r.Hi, b[i].Hi)})
		}
	}
	return out
}

// Prefetcher runs both prefetch phases and tracks what they cost.
type Prefetcher struct {
	cache      *lsm.Cache
	tree       *lsm.LSM
	model      *model.Model
	Prefetched int // blocks placed in the cache
	Wasted     int // prefetched blocks invalidated before being read
	pending    map[uint64]struct{}
	used       map[uint64]struct{}
}

// New returns a prefetcher bound to a cache, a tree, and a hot-range model.
func New(cache *lsm.Cache, tree *lsm.LSM, m *model.Model) *Prefetcher {
	return &Prefetcher{cache: cache, tree: tree, model: m,
		pending: map[uint64]struct{}{}, used: map[uint64]struct{}{}}
}

// Fit trains the hot-range model on labelled samples.
func (p *Prefetcher) Fit(samples []model.Sample) { p.model.Fit(samples) }

// Predict scores every range and returns the predicted hot key spans.
func (p *Prefetcher) Predict(feats []model.Features, g int, threshold float64) []Range {
	ids := p.model.HotRanges(feats, threshold)
	out := make([]Range, len(ids))
	for i, id := range ids {
		lo := id * uint64(g)
		out[i] = Range{Lo: lo, Hi: lo + uint64(g) - 1}
	}
	return out
}

// Read serves key and notes when a prefetched block is actually used.
func (p *Prefetcher) Read(key uint64) bool {
	hit, id := p.tree.Read(key)
	if _, ok := p.pending[id]; ok {
		p.used[id] = struct{}{}
	}
	return hit
}

// Write records a key in the write buffer.
func (p *Prefetcher) Write(key uint64) { p.tree.Write(key) }

// PreCompact filters predicted-hot ranges whose midpoint the rewrite will
// invalidate anyway and fetches the rest while compaction runs. It returns the
// number of ranges filtered.
func (p *Prefetcher) PreCompact(hot, plan []Range) int {
	blocked := Overlaps(hot, plan)
	filtered := 0
	for _, r := range hot {
		mid := (r.Lo + r.Hi) / 2
		i := sort.Search(len(blocked), func(i int) bool { return blocked[i].Hi >= mid })
		if i < len(blocked) && blocked[i].Lo <= mid {
			filtered++
			continue
		}
		p.fetch(r)
	}
	return filtered
}

// PostCompact fetches predicted-hot ranges back into the cache.
func (p *Prefetcher) PostCompact(hot []Range) {
	for _, r := range hot {
		p.fetch(r)
	}
}

// PrefetchIDs warms the listed blocks in the cache.
func (p *Prefetcher) PrefetchIDs(ids []uint64) {
	for _, id := range ids {
		p.cache.Put(id)
		p.pending[id] = struct{}{}
	}
	p.Prefetched += len(ids)
}

func (p *Prefetcher) fetch(r Range) { p.PrefetchIDs(p.tree.BlockRanges(r.Lo, r.Hi)) }

// Settle charges prefetched blocks that a compaction invalidated before they
// were read to Wasted, then starts a new accounting epoch.
func (p *Prefetcher) Settle(invalidated []uint64) {
	for _, id := range invalidated {
		_, kept := p.pending[id]
		_, used := p.used[id]
		if kept && !used {
			p.Wasted++
		}
	}
	p.pending, p.used = map[uint64]struct{}{}, map[uint64]struct{}{}
}
