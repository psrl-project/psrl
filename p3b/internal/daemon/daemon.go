// Package daemon wires configuration, backends, admission, control/node planes,
// and gRPC transport lifecycles for sandboxd.
package daemon

import (
	"context"
	"fmt"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/backend/dockerbackend"
	"psrl.dev/sandboxd/internal/cgroup"
	"psrl.dev/sandboxd/internal/config"
	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/monitor"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/placement"
	"psrl.dev/sandboxd/internal/pressure"
	"psrl.dev/sandboxd/internal/quota"
	"psrl.dev/sandboxd/internal/timing"
	"psrl.dev/sandboxd/internal/transport"
)

const shutdownGrace = 5 * time.Second

// Preflight validates configuration, timing, quota, backends, and cgroup domain
// without starting listeners or mutating cgroups.
func Preflight(configPath string, log *slog.Logger) error {
	cfg, err := config.Load(configPath)
	if err != nil {
		return err
	}
	spans, err := timing.New(config.Seconds(cfg.Timing.NodeTTLS), config.Seconds(cfg.Timing.RPCTimeoutS))
	if err != nil {
		return err
	}
	log.Info("timing contract resolved", "spans", spans.Spans())

	backends, err := buildBackends(cfg, log, cfg.Role != "control")
	if err != nil {
		return err
	}
	if _, err := backend.NewRegistry(backends, cfg.DefaultBackend); err != nil {
		return err
	}
	if _, err := quota.New(quota.Config{
		Total: quota.Amount{
			MemoryMB: cfg.Fleet.MemoryMB, CPUMillis: cfg.Fleet.CPUMillis, DiskMB: cfg.Fleet.DiskMB,
			Sandboxes: 1 << 20,
		},
		Classes:  cfg.QuotaClasses(),
		LeaseTTL: timing.OwnerLease,
	}); err != nil {
		return err
	}
	if cfg.Role == "control" {
		if cfg.Listen == "" {
			return fmt.Errorf("role \"control\" requires listen to be set")
		}
		if len(cfg.FleetNodes) == 0 {
			return fmt.Errorf("role \"control\" requires fleet_nodes to be set")
		}
		for _, fn := range cfg.FleetNodes {
			if fn.NodeID == "" || fn.Address == "" {
				return fmt.Errorf("each fleet_nodes entry requires node_id and address")
			}
		}
		log.Info("control plane is servable", "listen", cfg.Listen, "fleet_nodes", len(cfg.FleetNodes))
		return nil
	}
	local := localBackends(backends)
	if len(local) == 0 {
		log.Info("no local runtime declared; control-only mode")
		return nil
	}
	parent := cfg.Node.CgroupParent
	if parent == "" {
		parent = cgroup.SandboxParent
	}
	domain, err := cgroup.Resolve()
	if err != nil {
		return fmt.Errorf("sandbox domain: %w", err)
	}
	budget, err := domain.SetupReadOnly(parent, cgroup.Request{
		MemoryMB:   cfg.Node.MemoryMB,
		Overcommit: cfg.Node.Overcommit,
		CPUMillis:  cfg.Node.CPUMillis,
		Safety:     cfg.Node.SandboxMemorySafety,
	})
	if err != nil {
		return fmt.Errorf("sandbox domain: %w", err)
	}
	gate, err := node.NewAdmission(node.Config{
		Envelope:          nodeEnvelope(cfg, budget),
		Classes:           cfg.NodeClasses(),
		GPUIndices:        cfg.Node.GPUIndices,
		LocalCPUCeiling:   cfg.Node.LocalCPUCeiling,
		LocalMemCeiling:   cfg.Node.LocalMemCeiling,
		Overcommit:        cfg.Node.Overcommit,
		UtilizationTarget: cfg.Node.UtilizationTarget,
		AdmissionReserve:  cfg.Node.AdmissionReserve,
		LeaseTTL:          timing.OwnerLease,
	})
	if err != nil {
		return err
	}
	if _, err := node.NewLifecycle(cfg.NodeID, gate, timing.SweepInterval); err != nil {
		return err
	}
	log.Info("deployment is servable", "node", cfg.NodeID, "local_backends", backendNames(local))
	return nil
}

// Run loads configPath and serves the configured role until ctx is cancelled.
func Run(ctx context.Context, configPath string, log *slog.Logger) error {
	cfg, err := config.Load(configPath)
	if err != nil {
		return err
	}
	spans, err := timing.New(config.Seconds(cfg.Timing.NodeTTLS), config.Seconds(cfg.Timing.RPCTimeoutS))
	if err != nil {
		return err
	}
	log.Info("sandboxd timing resolved", "spans", spans.Spans())

	switch cfg.Role {
	case "node":
		return runNode(ctx, cfg, log)
	case "control":
		return runControl(ctx, cfg, spans, log)
	default:
		return runCombined(ctx, cfg, spans, log)
	}
}

func runNode(ctx context.Context, cfg config.Config, log *slog.Logger) error {
	if cfg.NodeListen == "" {
		return fmt.Errorf("role \"node\" requires node_listen to be set")
	}
	backends, err := buildBackends(cfg, log, true)
	if err != nil {
		return err
	}
	local := localBackends(backends)
	if len(local) == 0 {
		return fmt.Errorf("role \"node\" requires at least one direct backend")
	}
	agent, life, gate, err := startLocalNode(ctx, cfg, local, log)
	if err != nil {
		return err
	}
	defer life.Stop()
	defer stopBackends(local)
	startBackends(ctx, local, gate, log)
	go elasticLoop(ctx, agent, config.Seconds(cfg.Node.Elastic.SampleIntervalS), log)
	go limitLoop(ctx, agent, config.Seconds(cfg.Node.Elastic.LimitSampleIntervalS), log)

	lis, err := listenPrepared(cfg.NodeListen)
	if err != nil {
		return err
	}
	srv, hs := transport.NewGRPCServer()
	v1.RegisterSandboxNodeServer(srv, transport.NewNodeGRPCServer(agent))
	log.Info("sandboxd node plane gRPC listening", "address", cfg.NodeListen, "node", cfg.NodeID, "backends", backendNames(local))
	return transport.ServeWithShutdown(ctx, srv, hs, lis, shutdownGrace)
}

func runControl(ctx context.Context, cfg config.Config, spans timing.Contract, log *slog.Logger) error {
	if len(cfg.FleetNodes) == 0 {
		return fmt.Errorf("role \"control\" requires fleet_nodes to be set")
	}
	backends, err := buildBackends(cfg, log, false)
	if err != nil && len(cfg.Backends) > 0 {
		return err
	}
	if backends == nil {
		backends = []backend.Backend{}
	}
	registry, err := backend.NewRegistry(backends, cfg.DefaultBackend)
	if err != nil {
		return err
	}

	addresses := make(map[string]string, len(cfg.FleetNodes))
	for _, fn := range cfg.FleetNodes {
		if fn.NodeID == "" || fn.Address == "" {
			return fmt.Errorf("each fleet_nodes entry requires node_id and address")
		}
		addresses[fn.NodeID] = fn.Address
		log.Info("fleet node registered", "node", fn.NodeID, "address", fn.Address)
	}
	fleetClient, err := transport.NewFleetNodeClient(addresses, spans.RPCTimeout, dockerbackend.DefaultPullTimeout)
	if err != nil {
		return err
	}
	defer func() { _ = fleetClient.Close() }()

	fleet := monitor.New(spans.NodeTTL)
	ctrl, place, err := buildControl(cfg, spans, registry, fleet, fleetClient, log)
	if err != nil {
		return err
	}

	go sweepReservationsLoop(ctx, place, timing.SweepInterval)
	go pollFleetLoop(ctx, fleetClient, fleet, spans.LoadReportInterval(), ctrl.ReconcileGrants)
	go repriceGrantsLoop(ctx, ctrl, spans.LoadReportInterval())

	lis, err := listenPrepared(cfg.Listen)
	if err != nil {
		return err
	}
	srv, hs := transport.NewGRPCServer()
	v1.RegisterSandboxControlServer(srv, transport.NewControlGRPCServer(ctrl, nil).WithDataPlane(fleetClient.Address))
	log.Info("sandboxd control plane gRPC listening", "address", cfg.Listen, "fleet_nodes", len(cfg.FleetNodes))
	return transport.ServeWithShutdown(ctx, srv, hs, lis, shutdownGrace)
}

func runCombined(ctx context.Context, cfg config.Config, spans timing.Contract, log *slog.Logger) error {
	backends, err := buildBackends(cfg, log, true)
	if err != nil {
		return err
	}
	registry, err := backend.NewRegistry(backends, cfg.DefaultBackend)
	if err != nil {
		return err
	}
	local := localBackends(backends)
	fleet := monitor.New(spans.NodeTTL)

	var (
		agent *nodeagent.Node
		life  *node.Lifecycle
		gate  *node.Admission
		nodes control.NodeClient
	)
	if len(local) > 0 {
		agent, life, gate, err = startLocalNode(ctx, cfg, local, log)
		if err != nil {
			return err
		}
		defer life.Stop()
		defer stopBackends(local)
		fleet.Report(agent.View())
		nodes = transport.NewLocalNodeClient(agent)
	}

	ctrl, place, err := buildControl(cfg, spans, registry, fleet, nodes, log)
	if err != nil {
		return err
	}

	if agent != nil {
		startBackends(ctx, local, gate, log)
		go elasticLoop(ctx, agent, config.Seconds(cfg.Node.Elastic.SampleIntervalS), log)
		go limitLoop(ctx, agent, config.Seconds(cfg.Node.Elastic.LimitSampleIntervalS), log)
		go republishLoop(ctx, agent, fleet, spans.LoadReportInterval(), ctrl.ReconcileGrants)

		var extraServers sync.WaitGroup
		defer extraServers.Wait()
		if cfg.NodeListen != "" {
			nl, err := listenPrepared(cfg.NodeListen)
			if err != nil {
				return err
			}
			nodeSrv, nodeHS := transport.NewGRPCServer()
			v1.RegisterSandboxNodeServer(nodeSrv, transport.NewNodeGRPCServer(agent))
			log.Info("sandboxd node plane gRPC listening", "address", cfg.NodeListen)
			extraServers.Add(1)
			go func() {
				defer extraServers.Done()
				_ = transport.ServeWithShutdown(ctx, nodeSrv, nodeHS, nl, shutdownGrace)
			}()
		}
	}
	go sweepReservationsLoop(ctx, place, timing.SweepInterval)
	go repriceGrantsLoop(ctx, ctrl, spans.LoadReportInterval())

	lis, err := listenPrepared(cfg.Listen)
	if err != nil {
		return err
	}
	srv, hs := transport.NewGRPCServer()
	v1.RegisterSandboxControlServer(srv, transport.NewControlGRPCServer(ctrl, agent))
	if agent != nil {
		v1.RegisterSandboxNodeServer(srv, transport.NewNodeGRPCServer(agent))
	}
	log.Info("sandboxd gRPC listening", "address", cfg.Listen, "node", cfg.NodeID, "backends", backendNames(backends))
	return transport.ServeWithShutdown(ctx, srv, hs, lis, shutdownGrace)
}

func startLocalNode(
	ctx context.Context, cfg config.Config, local []backend.Backend, log *slog.Logger,
) (*nodeagent.Node, *node.Lifecycle, *node.Admission, error) {
	prepared, err := nodeDomain(ctx, cfg, log)
	if err != nil {
		return nil, nil, nil, err
	}
	gate, err := node.NewAdmission(node.Config{
		Envelope:          nodeEnvelope(cfg, prepared.budget),
		Classes:           cfg.NodeClasses(),
		GPUIndices:        cfg.Node.GPUIndices,
		LocalCPUCeiling:   cfg.Node.LocalCPUCeiling,
		LocalMemCeiling:   cfg.Node.LocalMemCeiling,
		Overcommit:        cfg.Node.Overcommit,
		UtilizationTarget: cfg.Node.UtilizationTarget,
		AdmissionReserve:  cfg.Node.AdmissionReserve,
		LeaseTTL:          timing.OwnerSilenceTTL,
	})
	if err != nil {
		return nil, nil, nil, err
	}
	gate.SetPressure(prepared.pressure())
	life, err := node.NewLifecycle(cfg.NodeID, gate, timing.SweepInterval)
	if err != nil {
		return nil, nil, nil, err
	}
	life.SetOwnerLiveness(gate.OwnerAlive)
	agent, err := nodeagent.NewNode(nodeagent.NodeConfig{
		NodeID:          cfg.NodeID,
		Admission:       gate,
		Lifecycle:       life,
		Backends:        local,
		Pressure:        prepared.pressure,
		Elastic:         cfg.ElasticConfig(),
		Domain:          prepared.domain,
		SandboxParent:   prepared.parent,
		SandboxBudgetMB: prepared.budget.SubtreeLimitBytes / (1024 * 1024),
	})
	if err != nil {
		return nil, nil, nil, err
	}
	reconciled, err := life.Reconcile(ctx, local)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("node %q runtime reconcile: %w", cfg.NodeID, err)
	}
	log.Info("node reconciled runtime at startup",
		"node", cfg.NodeID, "adopted", reconciled.Adopted,
		"reclaimed", reconciled.Reclaimed, "failures", reconciled.Failures)
	life.Start(ctx)
	return agent, life, gate, nil
}

func buildControl(
	cfg config.Config, spans timing.Contract, registry *backend.Registry,
	fleet *monitor.Monitor, nodes control.NodeClient, log *slog.Logger,
) (*control.Control, *placement.Service, error) {
	ledger, err := quota.New(quota.Config{
		Total: quota.Amount{
			MemoryMB: cfg.Fleet.MemoryMB, CPUMillis: cfg.Fleet.CPUMillis, DiskMB: cfg.Fleet.DiskMB,
			Sandboxes: 1 << 20,
		},
		Classes:  cfg.QuotaClasses(),
		LeaseTTL: timing.OwnerLease,
	})
	if err != nil {
		return nil, nil, err
	}
	place, err := placement.New(placement.Config{
		NodeTTL:        spans.NodeTTL,
		ReservationTTL: timing.ReservationTTL,
		SweepInterval:  timing.SweepInterval,
	}, fleet)
	if err != nil {
		return nil, nil, err
	}
	ctrl, err := control.NewControl(control.ControlConfig{
		Registry:  registry,
		Ledger:    ledger,
		Placement: place,
		Monitor:   fleet,
		Nodes:     nodes,
		Logger:    log,
	})
	if err != nil {
		return nil, nil, err
	}
	return ctrl, place, nil
}

type sandboxDomain struct {
	domain   cgroup.Domain
	parent   string
	budget   cgroup.Budget
	pressure func() node.Pressure
}

func nodeDomain(ctx context.Context, cfg config.Config, log *slog.Logger) (sandboxDomain, error) {
	parent := cfg.Node.CgroupParent
	if parent == "" {
		parent = cgroup.SandboxParent
	}
	req := cgroup.Request{
		MemoryMB:   cfg.Node.MemoryMB,
		Overcommit: cfg.Node.Overcommit,
		CPUMillis:  cfg.Node.CPUMillis,
		Safety:     cfg.Node.SandboxMemorySafety,
	}
	prepared, err := prepareDomain(ctx, parent, req, config.Seconds(cfg.Node.SampleIntervalS), log)
	if err == nil {
		return prepared, nil
	}
	measured := cfg.Node.LocalCPUCeiling > 0 || cfg.Node.LocalMemCeiling > 0
	if measured || cfg.Node.Overcommit > 1 || cfg.Node.CgroupParent != "" || cfg.Node.Elastic.Enabled {
		return sandboxDomain{}, fmt.Errorf("sandbox domain: %w", err)
	}
	log.Warn("no sandbox cgroup domain; measured ceilings, overcommit, and elasticity disabled", "reason", err)
	return sandboxDomain{
		parent:   parent,
		budget:   cgroup.Budget{DeclaredMB: cfg.Node.MemoryMB},
		pressure: func() node.Pressure { return node.Pressure{} },
	}, nil
}

func prepareDomain(
	ctx context.Context, parent string, req cgroup.Request, interval time.Duration, log *slog.Logger,
) (sandboxDomain, error) {
	domain, err := cgroup.Resolve()
	if err != nil {
		return sandboxDomain{}, err
	}
	budget, err := domain.Setup(parent, cgroup.HostLeaf, req)
	if err != nil {
		return sandboxDomain{}, err
	}
	reader, err := pressure.NewDomainReader(parent)
	if err != nil {
		return sandboxDomain{}, err
	}
	sampler, err := pressure.NewSampler(reader, interval)
	if err != nil {
		return sandboxDomain{}, err
	}
	sampler.Start(ctx)
	log.Info("sandbox domain ready",
		"domain", domain.String(), "subtree", parent,
		"limit_mib", budget.SubtreeLimitBytes/(1024*1024),
		"declared_mib", budget.DeclaredMB, "cpu_millis", budget.CPUMillis)
	return sandboxDomain{domain: domain, parent: parent, budget: budget, pressure: sampler.Pressure()}, nil
}

func nodeEnvelope(cfg config.Config, budget cgroup.Budget) node.Resources {
	memoryMB := cfg.Node.MemoryMB
	if budget.DeclaredMB > 0 {
		memoryMB = budget.DeclaredMB
	}
	return node.Resources{MemoryMB: memoryMB, CPUMillis: cfg.Node.CPUMillis, DiskMB: cfg.Node.DiskMB}
}

func listenPrepared(address string) (net.Listener, error) {
	if path, ok := strings.CutPrefix(address, "unix://"); ok {
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return nil, err
		}
	}
	return transport.Listen(address)
}
