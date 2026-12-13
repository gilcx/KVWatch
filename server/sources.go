package main

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

var client = &http.Client{Timeout: 1800 * time.Millisecond}

func env(name, fallback string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return fallback
}
func fetch(address string, read func(io.Reader) error) error {
	response, err := client.Get(address)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != 200 {
		return fmt.Errorf("HTTP %d", response.StatusCode)
	}
	return read(io.LimitReader(response.Body, 16<<20))
}

type Request struct {
	ID          string  `json:"id"`
	State       string  `json:"state"`
	Arrival     float64 `json:"arrival"`
	Prompt      int     `json:"prompt"`
	Output      int     `json:"output"`
	Context     int     `json:"context"`
	Computed    int     `json:"computed"`
	Preemptions *int    `json:"preemptions"`
	Limit       *int    `json:"limit"`
	Unique      *int    `json:"unique_blocks"`
	Shared      *int    `json:"shared_blocks"`
	Groups      []int   `json:"group_references"`
}
type CompletedRequest struct {
	ID           string    `json:"id"`
	Finished     float64   `json:"finished"`
	Seconds      float64   `json:"seconds"`
	Reason       string    `json:"reason"`
	Prompt       int       `json:"prompt"`
	Output       int       `json:"output"`
	PeakBytes    *int64    `json:"peak_bytes"`
	PeakPercent  *float64  `json:"peak_percent"`
	Ttft         *float64  `json:"ttft"`
	OutputRate   *float64  `json:"output_rate"`
	Computed     *int64    `json:"computed"`
	ComputedRate *float64  `json:"computed_rate"`
}

type Snapshot struct {
	StartedNS     int64              `json:"started_ns"`
	PrefillTokens *int64             `json:"prefill_tokens"`
	Completed     []CompletedRequest `json:"completed"`
	Schema        int                `json:"schema"`
	Time          float64            `json:"time"`
	Rank          int                `json:"rank"`
	TP            int                `json:"tp"`
	PP            int                `json:"pp"`
	DP            int                `json:"dp"`
	Layout        json.RawMessage    `json:"layout"`
	Requests      []Request          `json:"requests"`
}

func snapshot(base, rank string) (*Snapshot, error) {
	u, err := url.Parse(base)
	if err != nil {
		return nil, err
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		return nil, err
	}
	index, err := strconv.Atoi(rank)
	if err != nil {
		return nil, err
	}
	u.Host = net.JoinHostPort(u.Hostname(), strconv.Itoa(port+index))
	var s Snapshot
	err = fetch(u.String(), func(r io.Reader) error { return json.NewDecoder(r).Decode(&s) })
	if err == nil && (s.Schema != 2 || s.Rank != index) {
		err = fmt.Errorf("unexpected scheduler schema or rank")
	}
	if err != nil {
		return nil, err
	}
	return &s, nil
}

func optionalReading(field string) *float64 {
	value, err := strconv.ParseFloat(strings.TrimSpace(field), 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) {
		return nil
	}
	return &value
}

type GPU struct {
	Temperature *float64 `json:"temperature_c"`
	Power       *float64 `json:"power_w"`
	Clock       *float64 `json:"sm_clock_mhz"`
	UUID        string   `json:"uuid"`
	Index       int      `json:"index"`
	Name        string   `json:"name"`
	Used        int      `json:"used_mib"`
	Total       int      `json:"total_mib"`
	Util        int      `json:"util"`
}

func gpus() ([]GPU, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
	defer cancel()
	data, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,uuid,temperature.gpu,power.draw,clocks.current.sm", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil, err
	}
	rows, err := csv.NewReader(strings.NewReader(string(data))).ReadAll()
	if err != nil {
		return nil, err
	}
	var result []GPU
	for _, row := range rows {
		if len(row) != 9 {
			return nil, fmt.Errorf("unexpected GPU columns")
		}
		nums := map[int]int{}
		for _, i := range []int{0, 2, 3, 4} {
			n, err := strconv.Atoi(strings.TrimSpace(row[i]))
			if err != nil {
				return nil, err
			}
			nums[i] = n
		}
		result = append(result, GPU{UUID: strings.TrimSpace(row[5]), Index: nums[0], Name: strings.TrimSpace(row[1]), Used: nums[2], Total: nums[3], Util: nums[4],
			Temperature: optionalReading(row[6]), Power: optionalReading(row[7]), Clock: optionalReading(row[8])})
	}
	return result, nil
}
