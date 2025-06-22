// Package model turns sampled per-range access history into read and write
// arrival rates and a small gradient-boosted tree classifier for hot ranges.
package model

import (
	"math"
	"slices"
	"sort"
)

// Features is a range's feature vector: reads and writes in the latest window.
type Features [2]float64

// Sample is one labelled feature vector for training.
type Sample struct {
	F     Features
	Label float64
}

// Tree is a regression stump; a nil Left marks a leaf.
type Tree struct {
	Feature   int
	Threshold float64
	Left      *Tree
	Right     *Tree
	Leaf      float64
}

func (t *Tree) predict(x Features) float64 {
	for t.Left != nil {
		if x[t.Feature] < t.Threshold {
			t = t.Left
		} else {
			t = t.Right
		}
	}
	return t.Leaf
}

// Model is a gradient-boosted logistic classifier over range features.
type Model struct {
	Trees []Tree
	LR    float64
	Base  float64
}

// Fit trains stumps on logistic loss: each stump fits the negative gradient of
// the current prediction and its leaves take Newton steps.
func (m *Model) Fit(samples []Sample) {
	if len(samples) == 0 {
		return
	}
	pos := 0.0
	for _, s := range samples {
		pos += s.Label
	}
	mean := (pos + 0.5) / (float64(len(samples)) + 1)
	m.Base, m.LR, m.Trees = math.Log(mean/(1-mean)), 0.3, nil
	n := len(samples)
	x := make([]Features, n)
	pred, grad, hess := make([]float64, n), make([]float64, n), make([]float64, n)
	for i, s := range samples {
		x[i], pred[i] = s.F, m.Base
	}
	for t := 0; t < 16; t++ {
		for i, s := range samples {
			p := sigmoid(pred[i])
			grad[i], hess[i] = s.Label-p, math.Max(p*(1-p), 1e-6)
		}
		stump := fitStump(x, grad, hess)
		for i := range pred {
			pred[i] += m.LR * stump.predict(x[i])
		}
		m.Trees = append(m.Trees, *stump)
	}
}

// fitStump finds the single split with the best squared-error gain.
func fitStump(x []Features, grad, hess []float64) *Tree {
	var g, h float64
	for i := range x {
		g, h = g+grad[i], h+hess[i]
	}
	best, feat, thr, bl, br := 0.0, -1, 0.0, 0.0, 0.0
	for f := range x[0] {
		lo, hi := x[0][f], x[0][f]
		for i := range x {
			lo, hi = math.Min(lo, x[i][f]), math.Max(hi, x[i][f])
		}
		for k := 1; lo < hi && k <= 8; k++ {
			c := lo + (hi-lo)*float64(k)/9
			var gl, hl, gr, hr float64
			for i := range x {
				if x[i][f] < c {
					gl, hl = gl+grad[i], hl+hess[i]
				} else {
					gr, hr = gr+grad[i], hr+hess[i]
				}
			}
			if gain := gl*gl/(hl+1) + gr*gr/(hr+1) - g*g/(h+1); hl > 0 && hr > 0 && gain > best {
				best, feat, thr, bl, br = gain, f, c, gl/(hl+1), gr/(hr+1)
			}
		}
	}
	if feat < 0 {
		return &Tree{Leaf: g / (h + 1)}
	}
	return &Tree{Feature: feat, Threshold: thr, Left: &Tree{Leaf: bl}, Right: &Tree{Leaf: br}}
}

// Predict returns the probability that a range stays hot next window.
func (m *Model) Predict(f Features) float64 {
	p := m.Base
	for i := range m.Trees {
		p += m.LR * m.Trees[i].predict(f)
	}
	return sigmoid(p)
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// History holds sampled per-range read and write counts over time windows.
type History struct {
	Ranges, Windows int
	counts          []float64 // (range*Windows + window)*2 + {0:read, 1:write}
}

// NewHistory allocates a history for ranges ranges over windows windows.
func NewHistory(ranges, windows int) *History {
	return &History{Ranges: ranges, Windows: windows, counts: make([]float64, ranges*windows*2)}
}

// Observe records one sampled access to range r in window w.
func (h *History) Observe(r uint64, w int, write bool) {
	if int(r) >= h.Ranges || w < 0 || w >= h.Windows {
		return
	}
	bit := 0
	if write {
		bit = 1
	}
	h.counts[(int(r)*h.Windows+w)*2+bit]++
}

// FeaturesAt returns the read and write rate of range r in window w-1.
func (h *History) FeaturesAt(r uint64, w int) Features {
	w = min(max(w, 1), h.Windows)
	i := (int(r)*h.Windows + w - 1) * 2
	return Features{h.counts[i], h.counts[i+1]}
}

func (h *History) total(r, w int) float64 {
	i := (r*h.Windows + w) * 2
	return h.counts[i] + h.counts[i+1]
}

// Samples labels each range hot when its count in window w reaches the cut.
func (h *History) Samples(w int, quantile float64) []Sample {
	vals := make([]float64, h.Ranges)
	for r := range vals {
		vals[r] = h.total(r, w)
	}
	sorted := slices.Clone(vals)
	slices.Sort(sorted)
	cut := sorted[int(float64(len(sorted))*quantile)]
	out := make([]Sample, h.Ranges)
	for r, v := range vals {
		label := 0.0
		if v >= cut && v > 0 {
			label = 1
		}
		out[r] = Sample{F: h.FeaturesAt(uint64(r), w+1), Label: label}
	}
	return out
}

// HotRanges returns the range ids scored at or above threshold, hottest first.
func (m *Model) HotRanges(feats []Features, threshold float64) []uint64 {
	scores := make([]float64, len(feats))
	var out []uint64
	for r, f := range feats {
		if scores[r] = m.Predict(f); scores[r] >= threshold {
			out = append(out, uint64(r))
		}
	}
	sort.Slice(out, func(i, j int) bool { return scores[out[i]] > scores[out[j]] })
	return out
}
