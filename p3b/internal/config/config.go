// Package config defines and loads sandboxd deployment configurations.
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/quota"
)

// Config declares one sandboxd deployment (combined, control, or node role).
type Config struct {
	Role       string `json:"role"`
	Listen     string `json:"listen"`
	NodeListen string `json:"node_listen"`
	NodeID     string `json:"node_id"`

	Timing struct {
		NodeTTLS    float64 `json:"node_ttl_s"`
		RPCTimeoutS float64 `json:"rpc_timeout_s"`
	} `json:"timing"`

	Fleet struct {
		MemoryMB  int64 `json:"memory_mb"`
		CPUMillis int64 `json:"cpu_millis"`
		DiskMB    int64 `json:"disk_mb"`
	} `json:"fleet"`

	Node struct {
		MemoryMB            int64   `json:"memory_mb"`
		CPUMillis           int64   `json:"cpu_millis"`
		DiskMB              int64   `json:"disk_mb"`
		GPUIndices          []int32 `json:"gpu_indices"`
		LocalCPUCeiling     float64 `json:"local_cpu_ceiling"`
		LocalMemCeiling     float64 `json:"local_mem_ceiling"`
		Overcommit          float64 `json:"overcommit"`
		UtilizationTarget   float64 `json:"utilization_target"`
		CgroupParent        string  `json:"cgroup_parent"`
		AdmissionReserve    float64 `json:"admission_reserve"`
		SampleIntervalS     float64 `json:"sample_interval_s"`
		SandboxMemorySafety float64 `json:"sandbox_memory_safety"`
		Elastic             struct {
			Enabled                bool    `json:"enabled"`
			MinReserveMB           int64   `json:"min_reserve_mb"`
			MinReserveCPUMillis    int64   `json:"min_reserve_cpu_millis"`
			Percentile             float64 `json:"percentile"`
			GrowthMargin           float64 `json:"growth_margin"`
			ShrinkAfter            int     `json:"shrink_after"`
			ShrinkStep             float64 `json:"shrink_step"`
			ShrinkAbove            float64 `json:"shrink_above"`
			RestoreBelow           float64 `json:"restore_below"`
			ReleaseMarginMB        int64   `json:"release_margin_mb"`
			MinLimitMB             int64   `json:"min_limit_mb"`
			ReleaseMarginCPUMillis int64   `json:"release_margin_cpu_millis"`
			MinCPUMillis           int64   `json:"min_cpu_millis"`
			GrowthHorizonS         float64 `json:"growth_horizon_s"`
			SampleIntervalS        float64 `json:"sample_interval_s"`
			StartLimitMB           int64   `json:"start_limit_mb"`
			CeilingLimitMB         int64   `json:"ceiling_limit_mb"`
			CommandBurstMB         int64   `json:"command_burst_mb"`
			GrowAbove              float64 `json:"grow_above"`
			GrowFactor             float64 `json:"grow_factor"`
			EmergencyGrowFactor    float64 `json:"emergency_grow_factor"`
			ShrinkBelow            float64 `json:"shrink_below"`
			ShrinkDwellS           float64 `json:"shrink_dwell_s"`
			ShrinkFactor           float64 `json:"shrink_factor"`
			SafetyFraction         float64 `json:"safety_fraction"`
			LimitSampleIntervalS   float64 `json:"limit_sample_interval_s"`
			ReapForeign            bool    `json:"reap_foreign"`
			ReapUsageMB            int64   `json:"reap_usage_mb"`
		} `json:"elastic"`
	} `json:"node"`

	Classes map[string]struct {
		Guaranteed float64 `json:"guaranteed_share"`
		Max        float64 `json:"max_share"`
	} `json:"classes"`

	Backends []BackendConfig `json:"backends"`

	FleetNodes []struct {
		NodeID  string `json:"node_id"`
		Address string `json:"address"`
	} `json:"fleet_nodes"`

	DefaultBackend string `json:"default_backend"`
	OwnerID        string `json:"owner_id"`
}

// WarmPoolDeclared declares warm-pool pre-warming parameters for a backend.
type WarmPoolDeclared struct {
	Image           string            `json:"image"`
	Size            int               `json:"size"`
	MemoryMB        int64             `json:"memory_mb"`
	CPUCount        float64           `json:"cpu_count"`
	DiskMB          int64             `json:"disk_mb"`
	ResourceClass   string            `json:"resource_class"`
	Env             map[string]string `json:"env"`
	Workdir         string            `json:"workdir"`
	ExecMode        string            `json:"exec_mode"`
	LifetimeS       float64           `json:"lifetime_s"`
	EntryTTLS       float64           `json:"entry_ttl_s"`
	RefillIntervalS float64           `json:"refill_interval_s"`
	PauseAbove      float64           `json:"pause_above"`
	ReclaimAbove    float64           `json:"reclaim_above"`
}

// BackendConfig declares one sandbox runtime backend.
type BackendConfig struct {
	Type                 string   `json:"type"`
	Mode                 string   `json:"mode"`
	Socket               string   `json:"socket"`
	APIVersion           string   `json:"api_version"`
	Runtime              string   `json:"runtime"`
	NetworkMode          string   `json:"network_mode"`
	MaxCreateConcurrency int      `json:"max_create_concurrency"`
	MountAllowlist       []string `json:"mount_allowlist"`

	// OpenSandbox direct-mode parameters.
	ExecdImage string `json:"execd_image"`
	StageDir   string `json:"stage_dir"`
	PortMin    int    `json:"port_min"`
	PortMax    int    `json:"port_max"`

	// Provider / remote node endpoints (agentenv, opensandbox provider mode).
	Gateway   string `json:"gateway"`
	Scheduler string `json:"scheduler"`
	APIKey    string `json:"api_key"`
	Nodes     []struct {
		NodeID  string `json:"node_id"`
		Address string `json:"address"`
	} `json:"nodes"`

	WarmPool WarmPoolDeclared `json:"warm_pool"`
}

// Load reads and decodes a JSON configuration file and applies default NodeID/Listen.
func Load(path string) (Config, error) {
	if path == "" {
		return Config{}, fmt.Errorf("sandboxd requires -config")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return Config{}, err
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return Config{}, fmt.Errorf("reading %s: %w", path, err)
	}
	if cfg.NodeID == "" {
		host, err := os.Hostname()
		if err != nil {
			return Config{}, fmt.Errorf("no node_id configured and hostname unreadable: %w", err)
		}
		cfg.NodeID = host
	}
	if cfg.Listen == "" {
		cfg.Listen = "unix:///run/sandboxd.sock"
	}
	return cfg, nil
}

// Seconds converts a floating-point seconds value into time.Duration.
func Seconds(value float64) time.Duration {
	return time.Duration(value * float64(time.Second))
}

// NodeClasses converts declared class shares for node admission.
func (c Config) NodeClasses() map[string]node.ClassShare {
	out := make(map[string]node.ClassShare, len(c.Classes))
	for name, share := range c.Classes {
		out[name] = node.ClassShare{Guaranteed: share.Guaranteed, Max: share.Max}
	}
	return out
}

// QuotaClasses converts declared class shares for fleet quota accounting.
func (c Config) QuotaClasses() map[string]quota.ClassShare {
	out := make(map[string]quota.ClassShare, len(c.Classes))
	for name, share := range c.Classes {
		out[name] = quota.ClassShare{Guaranteed: share.Guaranteed, Max: share.Max}
	}
	return out
}

// ElasticConfig builds the nodeagent elastic controller configuration.
func (c Config) ElasticConfig() nodeagent.ElasticConfig {
	d := c.Node.Elastic
	base := node.FootprintConfig{
		Percentile:   d.Percentile,
		GrowthMargin: d.GrowthMargin,
		ShrinkAfter:  d.ShrinkAfter,
		ShrinkStep:   d.ShrinkStep,
	}
	mem := base
	mem.MinReserve = d.MinReserveMB
	cpu := base
	cpu.MinReserve = d.MinReserveCPUMillis
	return nodeagent.ElasticConfig{
		Enabled:                d.Enabled,
		Footprint:              mem,
		CPUFootprint:           cpu,
		ShrinkAbove:            d.ShrinkAbove,
		RestoreBelow:           d.RestoreBelow,
		ReleaseMarginMB:        d.ReleaseMarginMB,
		MinLimitMB:             d.MinLimitMB,
		ReleaseMarginCPUMillis: d.ReleaseMarginCPUMillis,
		MinCPUMillis:           d.MinCPUMillis,
		GrowthHorizonS:         d.GrowthHorizonS,
		StartLimitMB:           d.StartLimitMB,
		CeilingLimitMB:         d.CeilingLimitMB,
		CommandBurstMB:         d.CommandBurstMB,
		GrowAbove:              d.GrowAbove,
		GrowFactor:             d.GrowFactor,
		EmergencyGrowFactor:    d.EmergencyGrowFactor,
		ShrinkBelow:            d.ShrinkBelow,
		ShrinkDwellS:           d.ShrinkDwellS,
		ShrinkFactor:           d.ShrinkFactor,
		SafetyFraction:         d.SafetyFraction,
		LimitSampleIntervalS:   d.LimitSampleIntervalS,
		ReapForeign:            d.ReapForeign,
		ReapUsageMB:            d.ReapUsageMB,
	}
}

// WarmPoolTemplate converts a WarmPoolDeclared block into a backend.Spec template.
func WarmPoolTemplate(w WarmPoolDeclared) backend.Spec {
	lifetime := Seconds(w.LifetimeS)
	if lifetime <= 0 {
		lifetime = node.DefaultLifetime
	}
	return backend.Spec{
		Source:        backend.Source{Kind: "image", Reference: w.Image},
		Resources:     backend.Resources{MemoryMB: w.MemoryMB, CPUCount: w.CPUCount, DiskMB: w.DiskMB},
		ResourceClass: w.ResourceClass,
		Env:           w.Env,
		Workdir:       w.Workdir,
		ExecMode:      w.ExecMode,
		Lifetime:      lifetime,
	}
}
