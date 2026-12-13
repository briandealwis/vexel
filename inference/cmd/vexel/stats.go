package main

import (
	"fmt"
	"time"

	"vexel/inference/scheduler"
)

func durationMS(d time.Duration) float64 {
	return float64(d.Microseconds()) / 1000.0
}

// resolveTTFT returns the most authoritative non-zero TTFT measurement:
// preferring the scheduler's per-sequence TTFT (consistent across streaming,
// non-streaming, and immediate-EOS completions), then consumer-observed TTFT,
// then the scheduler's latest recorded TTFT metric.
func resolveTTFT(seqTTFT, observedTTFT, metricsTTFT time.Duration) time.Duration {
	if seqTTFT > 0 {
		return seqTTFT
	}
	if observedTTFT > 0 {
		return observedTTFT
	}
	if metricsTTFT > 0 {
		return metricsTTFT
	}
	return 0
}

// formatStatsLine formats the primary --stats performance summary line.
func formatStatsLine(loadDuration, ttft, totalDuration time.Duration, m scheduler.SchedulerMetrics) string {
	return fmt.Sprintf("[stats] load: %.1f ms | prefill: %d tok (%.1f ms, %.1f tok/s) | ttft: %.1f ms | decode: %d tok (%.1f ms, %.1f tok/s) | total: %.1f ms",
		durationMS(loadDuration),
		m.PrefillTokens, durationMS(m.PrefillTime), m.PrefillTokensPerSecond(),
		durationMS(ttft),
		m.DecodeTokens, durationMS(m.DecodeTime), m.TokensPerSecond(),
		durationMS(totalDuration))
}

// formatSpecStatsLine formats the speculative decoding --stats summary line.
func formatSpecStatsLine(sm scheduler.SpeculativeMetrics) string {
	return fmt.Sprintf("[stats] speculative: acceptance=%.1f%% speedup=%.2fx steps=%d drafted=%d accepted=%d (draft=%.1fms verify=%.1fms)",
		sm.AcceptanceRate()*100, sm.Speedup(), sm.VerificationSteps, sm.DraftTokensGenerated, sm.DraftTokensAccepted,
		durationMS(sm.DraftTime), durationMS(sm.VerifyTime))
}
