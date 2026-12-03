package daemon

import (
	"context"
	"fmt"
	"log/slog"
	"time"

	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/backend/agentenv"
	"psrl.dev/sandboxd/internal/backend/dockerbackend"
	"psrl.dev/sandboxd/internal/backend/opensandbox"
	"psrl.dev/sandboxd/internal/config"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/provision"
)

func buildBackends(cfg config.Config, log *slog.Logger, check bool) ([]backend.Backend, error) {
	if len(cfg.Backends) == 0 {
		return nil, fmt.Errorf("a sandbox service needs at least one backend")
	}
	owner := cfg.OwnerID
	if owner == "" {
		owner = "sandboxd-" + cfg.NodeID
	}
	built := make([]backend.Backend, 0, len(cfg.Backends))
	for _, declared := range cfg.Backends {
		mode := backend.SchedulingMode(declared.Mode)
		if declared.Mode == "" {
			mode = backend.SchedulingDirect
		}
		if check {
			if result := provisionCheck(declared, mode); result.Err != nil {
				return nil, result.Err
			}
		}
		var (
			b   backend.Backend
			err error
		)
		switch declared.Type {
		case "agentenv":
			nodes := make([]agentenv.NodeAddress, 0, len(declared.Nodes))
			for _, n := range declared.Nodes {
				nodes = append(nodes, agentenv.NodeAddress{NodeID: n.NodeID, Address: n.Address})
			}
			b, err = agentenv.New(agentenv.Config{
				Gateway:   declared.Gateway,
				Nodes:     nodes,
				Scheduler: declared.Scheduler,
				APIKey:    declared.APIKey,
			}, mode)
		case "opensandbox":
			b, err = opensandbox.New(opensandbox.Config{
				Gateway:              declared.Gateway,
				APIKey:               declared.APIKey,
				ExecdImage:           declared.ExecdImage,
				Socket:               declared.Socket,
				APIVersion:           declared.APIVersion,
				StageDir:             declared.StageDir,
				NodeID:               cfg.NodeID,
				OwnerID:              owner,
				Runtime:              declared.Runtime,
				NetworkMode:          declared.NetworkMode,
				MaxCreateConcurrency: declared.MaxCreateConcurrency,
				PortMin:              declared.PortMin,
				PortMax:              declared.PortMax,
				WarmPool: opensandbox.WarmPoolConfig{
					Image:          declared.WarmPool.Image,
					Size:           declared.WarmPool.Size,
					MemoryMB:       declared.WarmPool.MemoryMB,
					CPUCount:       declared.WarmPool.CPUCount,
					EntryTTL:       config.Seconds(declared.WarmPool.EntryTTLS),
					RefillInterval: config.Seconds(declared.WarmPool.RefillIntervalS),
				},
			}, mode)
		case "docker":
			b, err = dockerbackend.New(dockerbackend.Config{
				Socket:               declared.Socket,
				APIVersion:           declared.APIVersion,
				NodeID:               cfg.NodeID,
				OwnerID:              owner,
				Runtime:              declared.Runtime,
				NetworkMode:          declared.NetworkMode,
				MaxCreateConcurrency: declared.MaxCreateConcurrency,
				MountAllowlist:       declared.MountAllowlist,
				CgroupParent:         cfg.Node.CgroupParent,
				WarmPool: dockerbackend.WarmPoolConfig{
					Template:       config.WarmPoolTemplate(declared.WarmPool),
					Size:           declared.WarmPool.Size,
					EntryTTL:       config.Seconds(declared.WarmPool.EntryTTLS),
					RefillInterval: config.Seconds(declared.WarmPool.RefillIntervalS),
					PauseAbove:     declared.WarmPool.PauseAbove,
					ReclaimAbove:   declared.WarmPool.ReclaimAbove,
				},
			}, mode)
		default:
			return nil, fmt.Errorf("sandbox backend type %q is not supported", declared.Type)
		}
		if err != nil {
			return nil, err
		}
		if check {
			if checker, can := b.(backend.Preflighter); can {
				if err := checker.Preflight(context.Background()); err != nil {
					return nil, fmt.Errorf("backend %q preflight: %w", declared.Type, err)
				}
			}
		}
		log.Info("sandbox backend ready", "type", declared.Type, "mode", mode,
			"max_create_concurrency", declared.MaxCreateConcurrency)
		built = append(built, b)
	}
	return built, nil
}

func provisionCheck(declared config.BackendConfig, mode backend.SchedulingMode) provision.Result {
	ctx := context.Background()
	direct := mode == backend.SchedulingDirect
	switch declared.Type {
	case "opensandbox":
		if direct {
			return provision.CheckOpenSandboxDirect(ctx, declared.Socket, declared.ExecdImage, declared.StageDir)
		}
		return provision.CheckOpenSandboxGateway(ctx, declared.Gateway, declared.APIKey)
	case "agentenv":
		if direct {
			for _, n := range declared.Nodes {
				if result := provision.CheckAgentEnvNode(ctx, n.NodeID, n.Address, declared.APIKey); result.Err != nil {
					return result
				}
			}
			return provision.Result{Name: "agentenv nodes"}
		}
		return provision.CheckAgentEnvGateway(ctx, declared.Gateway, declared.APIKey)
	}
	return provision.Result{Name: declared.Type}
}

func localBackends(backends []backend.Backend) []backend.Backend {
	local := make([]backend.Backend, 0, len(backends))
	for _, b := range backends {
		if b.Mode() == backend.SchedulingDirect {
			local = append(local, b)
		}
	}
	return local
}

func backendNames(backends []backend.Backend) []string {
	names := make([]string, 0, len(backends))
	for _, b := range backends {
		names = append(names, b.Name())
	}
	return names
}

func startBackends(ctx context.Context, backends []backend.Backend, gate *node.Admission, log *slog.Logger) {
	for _, b := range backends {
		if budgeted, can := b.(backend.PoolBudgeted); can && gate != nil {
			budgeted.SetPoolBudget(gate.AsPoolBudget())
		}
		if starter, can := b.(interface{ Start(context.Context) }); can {
			starter.Start(ctx)
			log.Info("backend background work started", "backend", b.Name())
		}
	}
	if count, err := foreignContainers(ctx, backends); err != nil {
		log.Warn("could not count foreign containers", "reason", err)
	} else if count > 0 {
		log.Warn("foreign containers running outside sandbox subtree", "containers", count)
	}
}

func foreignContainers(ctx context.Context, backends []backend.Backend) (int, error) {
	total := 0
	for _, b := range backends {
		counter, can := b.(interface {
			ForeignContainers(context.Context) (int, error)
		})
		if !can {
			continue
		}
		count, err := counter.ForeignContainers(ctx)
		if err != nil {
			return total, err
		}
		total += count
	}
	return total, nil
}

func stopBackends(backends []backend.Backend) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, b := range backends {
		if stopper, can := b.(interface{ Stop(context.Context) }); can {
			stopper.Stop(ctx)
		}
	}
}
