// Package lsm models an LSM-tree with an LRU block cache: a base level of
// sorted blocks plus an L1 write buffer. Compaction mints fresh block ids, so
// cached copies of rewritten blocks must be invalidated.
package lsm

import (
	"slices"
	"sort"
)

const (
	BlockSize = 64      // keys per block
	KeySpace  = 1 << 16 // default key count
)

// Block is a run of keys with a stable identity; a rewrite mints a new ID.
type Block struct {
	ID   uint64
	Keys []uint64
}

// Range is an inclusive span of keys.
type Range struct{ Lo, Hi uint64 }

// Cache is a fixed-capacity LRU cache of block ids keyed by last-use tick.
type Cache struct {
	cap          int
	tick         uint64
	last         map[uint64]uint64
	Hits, Misses int
}

// NewCache returns a cache holding at most capacity blocks.
func NewCache(capacity int) *Cache { return &Cache{cap: capacity, last: map[uint64]uint64{}} }

// Get reports whether id is cached, refreshing its recency.
func (c *Cache) Get(id uint64) bool {
	if _, ok := c.last[id]; !ok {
		c.Misses++
		return false
	}
	c.tick++
	c.last[id] = c.tick
	c.Hits++
	return true
}

// Put caches id as most recently used, evicting the oldest block if full.
func (c *Cache) Put(id uint64) {
	if _, ok := c.last[id]; !ok && len(c.last) >= c.cap {
		old, oldest := uint64(0), ^uint64(0)
		for k, t := range c.last {
			if t < oldest {
				old, oldest = k, t
			}
		}
		delete(c.last, old)
	}
	c.tick++
	c.last[id] = c.tick
}

// EvictRange drops cached blocks with ids in [lo, hi] and returns the count.
func (c *Cache) EvictRange(lo, hi uint64) int {
	n := 0
	for id := range c.last {
		if lo <= id && id <= hi {
			delete(c.last, id)
			n++
		}
	}
	return n
}

// LSM is a base level of sorted blocks with an L1 write buffer in front of it.
type LSM struct {
	Base       []Block
	Cache      *Cache
	nextID     uint64
	l1         []Block
	l1Index    map[uint64]uint64 // key -> L1 block id
	l1Lo, l1Hi uint64
}

// New builds a tree over keys keys; the write buffer starts empty.
func New(keys uint64) *LSM {
	keys = min(max(keys, 1), KeySpace)
	all := make([]uint64, keys)
	for k := range all {
		all[k] = uint64(k)
	}
	l := &LSM{l1Index: map[uint64]uint64{}, l1Lo: ^uint64(0)}
	l.Base = l.chunk(all)
	return l
}

func (l *LSM) chunk(keys []uint64) []Block {
	var out []Block
	for i := 0; i < len(keys); i += BlockSize {
		out = append(out, Block{ID: l.nextID, Keys: keys[i:min(i+BlockSize, len(keys))]})
		l.nextID++
	}
	return out
}

// Read serves key from the cache or the base level, reporting hit and block.
func (l *LSM) Read(key uint64) (bool, uint64) {
	id, ok := l.lookup(key)
	if !ok {
		return false, 0
	}
	if l.Cache.Get(id) {
		return true, id
	}
	l.Cache.Put(id)
	return false, id
}

// Write appends key to the L1 buffer, starting a new block when it fills.
func (l *LSM) Write(key uint64) {
	n := len(l.l1)
	if n == 0 || len(l.l1[n-1].Keys) >= BlockSize {
		l.l1 = append(l.l1, Block{ID: l.nextID})
		l.nextID++
	}
	b := &l.l1[len(l.l1)-1]
	b.Keys = append(b.Keys, key)
	l.l1Index[key] = b.ID
	l.l1Lo, l.l1Hi = min(l.l1Lo, key), max(l.l1Hi, key)
}

// Pending returns the number of buffered L1 blocks awaiting compaction.
func (l *LSM) Pending() int { return len(l.l1) }

func (l *LSM) lookup(key uint64) (uint64, bool) {
	if id, ok := l.l1Index[key]; ok {
		return id, true
	}
	bs := l.Base
	i := sort.Search(len(bs), func(i int) bool { return bs[i].Keys[0] > key }) - 1
	if i < 0 {
		return 0, false
	}
	j := sort.Search(len(bs[i].Keys), func(j int) bool { return bs[i].Keys[j] >= key })
	if j < len(bs[i].Keys) && bs[i].Keys[j] == key {
		return bs[i].ID, true
	}
	return 0, false
}

// affected returns the base block index range overlapping [lo, hi].
func (l *LSM) affected(lo, hi uint64) (int, int) {
	bs := l.Base
	i := sort.Search(len(bs), func(i int) bool { return bs[i].Keys[len(bs[i].Keys)-1] >= lo })
	j := sort.Search(len(bs), func(i int) bool { return bs[i].Keys[0] > hi })
	if i >= j {
		return 0, -1
	}
	return i, j - 1
}

// Plan returns the key span the next compaction will rewrite.
func (l *LSM) Plan() Range {
	if len(l.l1) == 0 {
		return Range{}
	}
	return Range{Lo: l.l1Lo, Hi: l.l1Hi}
}

// Compact merges the L1 buffer into the base level, mints fresh ids for
// rewritten blocks, drops their cached copies, and returns the invalidated ids.
func (l *LSM) Compact() []uint64 {
	if len(l.l1) == 0 {
		return nil
	}
	var invalid, merged []uint64
	drop := func(b Block) {
		invalid = append(invalid, b.ID)
		l.Cache.EvictRange(b.ID, b.ID)
	}
	for _, b := range l.l1 {
		drop(b)
	}
	i, j := l.affected(l.l1Lo, l.l1Hi)
	if i <= j {
		for _, b := range l.Base[i : j+1] {
			drop(b)
			merged = append(merged, b.Keys...)
		}
		for _, b := range l.l1 {
			merged = append(merged, b.Keys...)
		}
		slices.Sort(merged)
		fresh := l.chunk(slices.Compact(merged))
		l.Base = append(l.Base[:i], append(fresh, l.Base[j+1:]...)...)
	}
	l.l1, l.l1Index, l.l1Lo, l.l1Hi = nil, map[uint64]uint64{}, ^uint64(0), 0
	return invalid
}

// BlockRanges lists the ids of the base blocks covering [lo, hi].
func (l *LSM) BlockRanges(lo, hi uint64) []uint64 {
	var ids []uint64
	for i, j := l.affected(lo, hi); i <= j; i++ {
		ids = append(ids, l.Base[i].ID)
	}
	return ids
}
