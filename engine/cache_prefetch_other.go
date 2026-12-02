//go:build !amd64 || purego || race

package engine

func (c *Cache) prefetch(hash uint64) {}
