// Package collector samples key accesses and picks the range granularity the
// prefetch model can estimate reliably.
package collector

import "math/rand"

const (
	BaseGranularity = 8  // finest range size, in keys
	MinSamples      = 10 // mean sampled count per range needed
)

// Granularities lists the candidate range sizes in keys, finest first.
var Granularities = []int{8, 16, 32, 64, 128, 256, 512}

// Collector keeps probabilistically sampled access counts per base range.
type Collector struct {
	P      float64
	counts map[uint64]uint64
}

// New returns a collector that keeps roughly one access in 1/p.
func New(p float64) *Collector { return &Collector{P: p, counts: map[uint64]uint64{}} }

// Observe samples one access to rangeID and reports whether it was kept.
func (c *Collector) Observe(rangeID uint64, rng *rand.Rand) bool {
	if rng.Float64() >= c.P {
		return false
	}
	c.counts[rangeID]++
	return true
}

// Estimate returns the unbiased estimate (S-1)/P+1 of the access count.
func (c *Collector) Estimate(rangeID uint64) float64 {
	s := c.counts[rangeID]
	if s == 0 {
		return 0
	}
	return (float64(s)-1)/c.P + 1
}

// CountsAt folds base-granularity samples into ranges of g keys.
func (c *Collector) CountsAt(g int) map[uint64]uint64 {
	out := make(map[uint64]uint64, len(c.counts))
	for id, n := range c.counts {
		out[uint64(int(id)*BaseGranularity/g)] += n
	}
	return out
}

// SelectGranularity returns the finest candidate whose mean sampled count per
// range reaches MinSamples, or the coarsest candidate if none does.
func SelectGranularity(counts map[uint64]uint64) int {
	var sampled, maxID uint64
	for id, n := range counts {
		sampled, maxID = sampled+n, max(maxID, id)
	}
	keys := int(maxID+1) * BaseGranularity
	for _, g := range Granularities {
		if float64(sampled)/float64((keys+g-1)/g) >= MinSamples {
			return g
		}
	}
	return Granularities[len(Granularities)-1]
}
