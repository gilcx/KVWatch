package main

import (
	"encoding/json"
	"log"
	"net/http"
	"time"
)

func main() {
	s := Store{history: map[string][]Point{}}
	go func() {
		ticker := time.NewTicker(2 * time.Second)
		defer ticker.Stop()
		for {
			s.collect(env("VLLM_METRICS_URL", "http://127.0.0.1:8000/metrics"), env("KVWATCH_URL", "http://127.0.0.1:6768/kv-cache"))
			<-ticker.C
		}
	}()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/status", func(w http.ResponseWriter, r *http.Request) {
		s.RLock()
		v := s.status
		s.RUnlock()
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		json.NewEncoder(w).Encode(v)
	})
	mux.HandleFunc("GET /api/history", func(w http.ResponseWriter, r *http.Request) {
		s.RLock()
		points := append([]Point{}, s.history[r.URL.Query().Get("engine")]...)
		s.RUnlock()
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Cache-Control", "no-store")
		json.NewEncoder(w).Encode(points)
	})
	mux.Handle("/", http.FileServer(http.Dir(env("WEB_ROOT", "/app/web"))))
	server := http.Server{Addr: env("DASHBOARD_ADDR", ":6769"), Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	log.Fatal(server.ListenAndServe())
}
