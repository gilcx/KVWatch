package main

import (
	"strings"
	"testing"
)

func TestMissingOrResetCounters(t *testing.T) {
	v := derive(Values{"generation_tokens_total": 1}, Values{"generation_tokens_total": 8}, 2)
	if len(v) != 0 {
		t.Fatal(v)
	}
	v = derive(Values{"generation_tokens_total": 8}, Values{"generation_tokens_total": 2}, 2)
	if v["decode"] != 3 {
		t.Fatal(v)
	}
}
func TestComputedPrefillRate(t *testing.T) {
	v := derive(Values{"prompt_tokens_computed_total": 10, "prompt_tokens_total": 100},
		Values{"prompt_tokens_computed_total": 4, "prompt_tokens_total": 40}, 2)
	if v["prefill_computed"] != 3 || v["prefill"] != 30 {
		t.Fatal(v)
	}
	// The engine-side cumulative counter takes precedence when present.
	v = derive(Values{"computed_total": 30, "prompt_tokens_computed_total": 10},
		Values{"computed_total": 24}, 2)
	if v["prefill_computed"] != 3 {
		t.Fatal(v)
	}
}
func TestCumulativeRatiosWithoutIntervalEvents(t *testing.T) {
	v := derive(Values{
		"prefix_cache_queries_total":            200,
		"prefix_cache_hits_total":               50,
		"spec_decode_num_draft_tokens_total":    10,
		"spec_decode_num_accepted_tokens_total": 4,
	}, Values{}, 2)
	if _, ok := v["prefix_hit"]; ok {
		t.Fatal(v)
	}
	if v["prefix_hit_cum"] != 25 || v["acceptance_cum"] != 40 {
		t.Fatal(v)
	}
}
func TestReplicaIsolation(t *testing.T) {
	e, err := parseMetrics(strings.NewReader("# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running{engine=\"0\",model_name=\"m\"} 2\nvllm:num_requests_running{engine=\"1\",model_name=\"m\"} 3\n"))
	if err != nil || len(e) != 2 || e["1"].Values["num_requests_running"] != 3 {
		t.Fatal(e, err)
	}
}

func TestPercentileUsesBucketDeltas(t *testing.T) {
	prev := Values{"lat_count": 10, "lat_bucket_1": 10, "lat_bucket_2": 10}
	now := Values{"lat_count": 20, "lat_bucket_1": 10, "lat_bucket_2": 20}
	value, ok := quantile(now, prev, "lat", 0.95)
	if !ok || value != 1.95 {
		t.Fatal(value, ok)
	}
}

func TestHistoryBreaksOnFailedScrape(t *testing.T) {
	store := Store{history: map[string][]Point{}}
	state := func(at int64, count float64) Status {
		s := Status{Time: at, Engines: map[string]*Replica{}}
		if count >= 0 {
			s.Engines["0"] = &Replica{Engine: &Engine{Values: Values{"generation_tokens_total": count}}}
		}
		return s
	}
	store.publish(state(1000, 20))
	store.publish(state(3000, -1))
	store.publish(state(5000, 50))
	if len(store.history["0"]) != 3 || len(store.history["0"][1].Values) != 0 || len(store.status.Engines["0"].Rates) != 0 {
		t.Fatal(store.history)
	}
	store.publish(state(7000, 54))
	if store.status.Engines["0"].Rates["decode"] != 2 {
		t.Fatal(store.status)
	}
}
