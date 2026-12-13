package main

import (
	"encoding/json"
	"io"
	"sort"
	"strings"
	"sync"
	"time"
)

type Point struct {
	Time   int64  `json:"time"`
	Values Values `json:"values"`
}
type Replica struct {
	*Engine
	Snapshot *Snapshot `json:"snapshot"`
	Detail   string    `json:"detail_status"`
	Rates    Values    `json:"rates"`
}
type Status struct {
	Time    int64               `json:"time"`
	Version string              `json:"version"`
	Engines map[string]*Replica `json:"engines"`
	GPUs    []GPU               `json:"gpus"`
	Errors  map[string]string   `json:"errors"`
}
type Store struct {
	sync.RWMutex
	status  Status
	history map[string][]Point
}

func (s *Store) collect(metricsURL, schedulerURL string) {
	now := time.Now()
	next := Status{Time: now.UnixMilli(), Engines: map[string]*Replica{}, Errors: map[string]string{}}
	var engines map[string]*Engine
	err := fetch(metricsURL, func(r io.Reader) error {
		parsed, err := parseMetrics(r)
		engines = parsed
		return err
	})
	if err != nil {
		next.Errors["metrics"] = err.Error()
	}
	var ver struct{ Version string }
	if err := fetch(env("VLLM_VERSION_URL", "http://127.0.0.1:8000/version"), func(r io.Reader) error { return json.NewDecoder(r).Decode(&ver) }); err == nil {
		next.Version = ver.Version
	}
	next.GPUs, err = gpus()
	if err != nil {
		next.Errors["gpu"] = err.Error()
	}
	for rank, engine := range engines {
		replica := &Replica{Engine: engine, Detail: "live", Rates: Values{}}
		snap, err := snapshot(schedulerURL, rank)
		if err != nil {
			replica.Detail = "unavailable"
			next.Errors["scheduler "+rank] = err.Error()
		} else {
			replica.Snapshot = snap
			running, rOK := engine.Values["num_requests_running"]
			waiting, wOK := engine.Values["num_requests_waiting"]
			if now.UnixMilli()-int64(snap.Time*1000) > 6000 {
				snap.Requests = []Request{}
				replica.Detail = "stale"
				if rOK && wOK && running+waiting == 0 {
					replica.Detail = "idle"
				}
			}
		}
		next.Engines[rank] = replica
	}
	s.publish(next)
}

// Each sample represents the entire interval ending at its timestamp.
func measuredPrefill(now, prev *Snapshot, seconds float64) (float64, bool) {
	if now == nil || prev == nil || now.PrefillTokens == nil || prev.PrefillTokens == nil ||
		now.StartedNS != prev.StartedNS || seconds <= 0 {
		return 0, false
	}
	tokens := *now.PrefillTokens - *prev.PrefillTokens
	return float64(tokens) / seconds, tokens >= 0
}

func (s *Store) publish(next Status) {
	s.Lock()
	defer s.Unlock()
	for rank, e := range next.Engines {
		if prev := s.status.Engines[rank]; prev != nil {
			seconds := float64(next.Time-s.status.Time) / 1000
			e.Rates = derive(e.Values, prev.Values, seconds)
			if rate, ok := measuredPrefill(e.Snapshot, prev.Snapshot, seconds); ok {
				e.Rates["prefill_measured"] = rate
			}
		}
		values := Values{}
		for k, v := range e.Rates {
			values[k] = v
		}
		for _, k := range []string{"kv_cache_usage_perc", "num_requests_running", "num_requests_waiting"} {
			if v, ok := e.Values[k]; ok {
				values[k] = v
			}
		}
		for key, count := range e.Values {
			if key == "spec_decode_num_drafts_total" || strings.HasPrefix(key, "accepted_position_") {
			    values[key] = count
			}
		}
		s.history[rank] = append(s.history[rank], Point{next.Time, values})
	}
	for rank, points := range s.history {
		// Preserve the discontinuity if an engine disappears between scrapes.
		if _, previouslySeen := s.status.Engines[rank]; previouslySeen && next.Engines[rank] == nil {
			points = append(points, Point{next.Time, Values{}})
		}
		start := sort.Search(len(points), func(i int) bool { return points[i].Time >= next.Time-3600000 })
		if start == len(points) {
			delete(s.history, rank)
		} else {
			s.history[rank] = points[start:]
		}
	}
	s.status = next
}
