//go:build amd64 && !purego && !race

package engine

// Start fetching the whole four-way cluster while the caller still has child
// setup to do. This is only a hardware hint: it never reads or changes records.
func (c *Cache) prefetch(hash uint64) {
	prefetchTTRecord(&c.items[c.index(hash)])
}

//go:noescape
func prefetchTTRecord(record *ttRecord)
