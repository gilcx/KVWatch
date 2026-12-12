package main

import (
	"errors"
	"io"
	"math"
	"strconv"
	"strings"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
)

type Values map[string]float64
type Engine struct {
	Model  string            `json:"model"`
	Config map[string]string `json:"config"`
	Values Values            `json:"values"`
}

func labels(m *dto.Metric) map[string]string {
	result := map[string]string{}
	for _, p := range m.Label {
		result[p.GetName()] = p.GetValue()
	}
	return result
}

func parseMetrics(r io.Reader) (map[string]*Engine, error) {
	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(r)
	if err != nil {
		return nil, err
	}
	engines := map[string]*Engine{}
	for full, f := range families {
		name, ok := strings.CutPrefix(full, "vllm:")
		if !ok || strings.HasSuffix(name, "_created") {
			continue
		}
		for _, m := range f.Metric {
			tags := labels(m)
			rank := tags["engine"]
			if rank == "" {
				continue
			}
			e := engines[rank]
			if e == nil {
				e = &Engine{Values: Values{}}
				engines[rank] = e
			}
			if tags["model_name"] != "" {
				e.Model = tags["model_name"]
			}
			switch name {
			case "cache_config_info":
				e.Config = tags
			case "time_to_first_token_seconds", "inter_token_latency_seconds", "e2e_request_latency_seconds", "request_queue_time_seconds":
				h := m.GetHistogram()
				e.Values[name+"_count"] += float64(h.GetSampleCount())
				e.Values[name+"_sum"] += h.GetSampleSum()
				for _, bucket := range h.Bucket {
					bound := strconv.FormatFloat(bucket.GetUpperBound(), 'g', -1, 64)
					e.Values[name+"_bucket_"+bound] += float64(bucket.GetCumulativeCount())
				}
			case "request_success_total", "generation_tokens_total", "prompt_tokens_total", "num_preemptions_total", "prefix_cache_queries_total", "prefix_cache_hits_total", "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total", "spec_decode_num_drafts_total":
				e.Values[name] += m.GetCounter().GetValue()
			case "spec_decode_num_accepted_tokens_per_pos_total":
				e.Values["accepted_position_"+tags["position"]] = m.GetCounter().GetValue()
			case "prompt_tokens_by_source_total":
				if tags["source"] == "local_compute" {
					e.Values["prompt_tokens_computed_total"] += m.GetCounter().GetValue()
				}
			case "kv_cache_usage_perc", "num_requests_running", "num_requests_waiting":
				e.Values[name] = m.GetGauge().GetValue()
			}
		}
	}
	if len(engines) == 0 {
		return nil, errors.New("no vLLM engine metrics found")
	}
	return engines, nil
}

func delta(now, prev Values, key string) (float64, bool) {
	n, ok := now[key]
	p, seen := prev[key]
	return n - p, ok && seen && n >= p
}

func derive(now, prev Values, seconds float64) Values {
	out := Values{}
	if seconds <= 0 {
		return out
	}
	for name, metric := range map[string]string{"decode": "generation_tokens_total", "prefill": "prompt_tokens_total", "requests_per_second": "request_success_total"} {
		if d, ok := delta(now, prev, metric); ok {
			out[name] = d / seconds
		}
	}
	// Prefer the engine-side cumulative counter (updates during prefill);
	// fall back to the Prometheus by-source counter, which only flushes
	// when output starts.
	if d, ok := delta(now, prev, "computed_total"); ok {
		out["prefill_computed"] = d / seconds
	} else if d, ok := delta(now, prev, "prompt_tokens_computed_total"); ok {
		out["prefill_computed"] = d / seconds
	}
	ratio := func(key, num, den string, scale float64) {
		n, ok := delta(now, prev, num)
		d, valid := delta(now, prev, den)
		if ok && valid && d > 0 && !math.IsNaN(n) {
			out[key] = scale * n / d
		}
	}
	ratio("acceptance", "spec_decode_num_accepted_tokens_total", "spec_decode_num_draft_tokens_total", 100)
	ratio("prefix_hit", "prefix_cache_hits_total", "prefix_cache_queries_total", 100)
	// Cumulative ratios from the latest counters, shown when the interval has no new events.
	if q, ok := now["prefix_cache_queries_total"]; ok && q > 0 {
		if h, seen := now["prefix_cache_hits_total"]; seen {
			out["prefix_hit_cum"] = 100 * h / q
		}
	}
	if d, ok := now["spec_decode_num_draft_tokens_total"]; ok && d > 0 {
		if a, seen := now["spec_decode_num_accepted_tokens_total"]; seen {
			out["acceptance_cum"] = 100 * a / d
		}
	}
	for key := range now {
		if pos, ok := strings.CutPrefix(key, "accepted_position_"); ok {
			if _, err := strconv.Atoi(pos); err == nil {
				ratio("acceptance_position_"+pos, key, "spec_decode_num_drafts_total", 100)
			}
		}
	}
	for short, name := range map[string]string{"ttft": "time_to_first_token_seconds", "itl": "inter_token_latency_seconds", "e2e": "e2e_request_latency_seconds", "queue": "request_queue_time_seconds"} {
		ratio(short+"_ms", name+"_sum", name+"_count", 1000)
		if p95, ok := quantile(now, prev, name, 0.95); ok {
			out[short+"_p95_ms"] = 1000 * p95
		}
	}
	return out
}
