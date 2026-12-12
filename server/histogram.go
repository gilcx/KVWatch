package main

import (
	"math"
	"sort"
	"strconv"
	"strings"
)

type bucket struct{ upper, count float64 }

// Interpolate a quantile from cumulative Prometheus bucket deltas.
// A quantile in the unbounded last bucket uses the last finite upper bound.
func quantile(now, prev Values, name string, q float64) (float64, bool) {
	total, ok := delta(now, prev, name+"_count")
	if !ok || total == 0 {
		return 0, false
	}
	var buckets []bucket
	prefix := name + "_bucket_"
	for k := range now {
		label, ok := strings.CutPrefix(k, prefix)
		if !ok {
			continue
		}
		upper, err := strconv.ParseFloat(label, 64)
		count, valid := delta(now, prev, k)
		if err != nil || !valid {
			return 0, false
		}
		if !math.IsInf(upper, 1) {
			buckets = append(buckets, bucket{upper, count})
		}
	}
	sort.Slice(buckets, func(i, j int) bool { return buckets[i].upper < buckets[j].upper })
	var last bucket
	for _, b := range buckets {
		if b.count < last.count {
			return 0, false
		}
		if b.count >= total*q && b.count > last.count {
			return last.upper + (b.upper-last.upper)*(total*q-last.count)/(b.count-last.count), true
		}
		last = b
	}
	return last.upper, len(buckets) > 0
}
