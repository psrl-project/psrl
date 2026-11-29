package config

import (
	"path/filepath"
	"strings"
	"testing"
	"time"

	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/quota"
	"psrl.dev/sandboxd/internal/timing"
)

func examplePath(name string) string {
	return filepath.Join("..", "..", name)
}

func TestExampleConfigValidates(t *testing.T) {
	cfg, err := Load(examplePath("example.json"))
	if err != nil {
		t.Fatalf("load example.json: %v", err)
	}
	if len(cfg.Backends) == 0 || cfg.DefaultBackend == "" {
		t.Fatalf("example.json missing backends or default_backend")
	}
	for _, b := range cfg.Backends {
		if b.Mode != "" && !backend.SchedulingMode(b.Mode).Valid() {
			t.Errorf("invalid backend mode %q for %q", b.Mode, b.Type)
		}
	}
	if _, err := timing.New(Seconds(cfg.Timing.NodeTTLS), Seconds(cfg.Timing.RPCTimeoutS)); err != nil {
		t.Fatalf("timing: %v", err)
	}
	if _, err := quota.New(quota.Config{
		Total:    quota.Amount{MemoryMB: cfg.Fleet.MemoryMB, CPUMillis: cfg.Fleet.CPUMillis, DiskMB: cfg.Fleet.DiskMB, Sandboxes: 1 << 20},
		Classes:  cfg.QuotaClasses(),
		LeaseTTL: timing.OwnerLease,
	}); err != nil {
		t.Fatalf("quota: %v", err)
	}
	if _, err := node.NewAdmission(node.Config{
		Envelope:          node.Resources{MemoryMB: cfg.Node.MemoryMB, CPUMillis: cfg.Node.CPUMillis, DiskMB: cfg.Node.DiskMB},
		Classes:           cfg.NodeClasses(),
		GPUIndices:        cfg.Node.GPUIndices,
		LocalCPUCeiling:   cfg.Node.LocalCPUCeiling,
		LocalMemCeiling:   cfg.Node.LocalMemCeiling,
		Overcommit:        cfg.Node.Overcommit,
		UtilizationTarget: cfg.Node.UtilizationTarget,
		LeaseTTL:          timing.OwnerLease,
	}); err != nil {
		t.Fatalf("admission: %v", err)
	}
	if _, ok := cfg.Classes["rollout"]; !ok {
		t.Error("example.json must declare the rollout class")
	}
}

func TestClusterExampleTopology(t *testing.T) {
	ctrl, err := Load(examplePath("example_control.json"))
	if err != nil {
		t.Fatalf("load example_control.json: %v", err)
	}
	if ctrl.Role != "control" || len(ctrl.FleetNodes) < 2 || strings.HasPrefix(ctrl.Listen, "unix://") {
		t.Fatalf("invalid control example: role=%q listen=%q nodes=%d", ctrl.Role, ctrl.Listen, len(ctrl.FleetNodes))
	}
	flock := map[string]bool{}
	for _, fn := range ctrl.FleetNodes {
		flock[fn.NodeID] = true
	}
	parents := map[string]bool{}
	for _, name := range []string{"example_node.json", "example_node_b.json"} {
		n, err := Load(examplePath(name))
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		if n.Role != "node" || !flock[n.NodeID] || n.Node.CgroupParent == "" || parents[n.Node.CgroupParent] {
			t.Fatalf("invalid node example %s: %+v", name, n)
		}
		parents[n.Node.CgroupParent] = true
	}
}

func TestWarmPoolTemplateLifetime(t *testing.T) {
	entry := WarmPoolTemplate(WarmPoolDeclared{Image: "alpine:latest", MemoryMB: 256, CPUCount: 1, ResourceClass: "rollout"})
	if entry.Lifetime != node.DefaultLifetime {
		t.Fatalf("default lifetime = %s, want %s", entry.Lifetime, node.DefaultLifetime)
	}
	custom := WarmPoolTemplate(WarmPoolDeclared{Image: "alpine:latest", LifetimeS: 7200})
	if custom.Lifetime != 2*time.Hour {
		t.Fatalf("custom lifetime = %s, want 2h", custom.Lifetime)
	}
}
