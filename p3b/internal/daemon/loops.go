package daemon

import (
	"context"
	"log/slog"
	"time"

	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/monitor"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/placement"
	"psrl.dev/sandboxd/internal/transport"
)

func republishLoop(
	ctx context.Context, agent *nodeagent.Node, fleet *monitor.Monitor, every time.Duration,
	reconcile func(placement.NodeView),
) {
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			view := agent.View()
			fleet.Report(view)
			if reconcile != nil {
				reconcile(view)
			}
		}
	}
}

func pollFleetLoop(
	ctx context.Context, fleetClient *transport.FleetNodeClient, fleet *monitor.Monitor,
	every time.Duration, reconcile func(placement.NodeView),
) {
	if every <= 0 {
		every = 5 * time.Second
	}
	fleetClient.PollFleet(ctx, fleet, reconcile)
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			fleetClient.PollFleet(ctx, fleet, reconcile)
		}
	}
}

func sweepReservationsLoop(ctx context.Context, place *placement.Service, every time.Duration) {
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			place.Sweep()
		}
	}
}

func repriceGrantsLoop(ctx context.Context, ctrl *control.Control, interval time.Duration) {
	if ctrl == nil {
		return
	}
	if interval <= 0 {
		interval = 30 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			ctrl.RepriceGrants()
		}
	}
}

func elasticLoop(ctx context.Context, agent *nodeagent.Node, interval time.Duration, log *slog.Logger) {
	if interval <= 0 {
		interval = 5 * time.Second
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	var unaccounted bool
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			granted, envelope, accounted := agent.LedgerAudit()
			if accounted && unaccounted {
				unaccounted = false
				log.Warn("node ledger back within envelope", "granted_memory_mb", granted.MemoryMB)
			} else if !accounted && !unaccounted {
				unaccounted = true
				log.Error("node ledger exceeds envelope",
					"granted_memory_mb", granted.MemoryMB, "envelope_memory_mb", envelope.MemoryMB,
					"granted_cpu_millis", granted.CPUMillis, "envelope_cpu_millis", envelope.CPUMillis)
			}
			report := agent.ElasticTick(ctx)
			if len(report.Throttled)+len(report.Released) == 0 && report.OOMKills == 0 {
				continue
			}
			log.Warn("elastic admission adjusted sandbox limits",
				"observed_mib", report.ObservedMB, "budget_mib", report.BudgetMB,
				"reserved_mib", report.ReservedMB, "throttled", len(report.Throttled),
				"released", len(report.Released), "oom_kills", report.OOMKills)
		}
	}
}

func limitLoop(ctx context.Context, agent *nodeagent.Node, interval time.Duration, log *slog.Logger) {
	if interval <= 0 {
		interval = nodeagent.DefaultLimitSampleInterval()
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			report := agent.ElasticLimitsTick(ctx)
			if len(report.Grown)+len(report.Shrunk)+len(report.Preempted)+len(report.OOMed)+len(report.Ended) == 0 {
				continue
			}
			log.Warn("elastic bounds tick",
				"grown", len(report.Grown), "shrunk", len(report.Shrunk),
				"preempted", len(report.Preempted), "oomed", len(report.OOMed),
				"ended", len(report.Ended), "bounds_mib", report.LimitSumMB, "spare_mib", report.SpareMB)
		}
	}
}
