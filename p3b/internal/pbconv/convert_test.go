package pbconv

import (
	"context"
	"reflect"
	"testing"
	"time"

	"google.golang.org/grpc/codes"

	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/placement"
)

func TestSpecRoundTrip(t *testing.T) {
	spec := backend.Spec{
		Source:              backend.Source{Kind: "image", Reference: "alpine:latest"},
		Resources:           backend.Resources{MemoryMB: 512, CPUCount: 0.75, DiskMB: 128, GPUCount: 1},
		ResourceClass:       "rollout",
		WorkflowID:          "workflow-7",
		IdempotencyKey:      "ticket-3",
		Env:                 map[string]string{"A": "1", "B": "2"},
		Metadata:            map[string]string{backend.OwnerMetadataKey: "worker-9"},
		Workdir:             "/workspace/repo",
		ExecMode:            "persistent",
		RequiredFeatures:    []string{"freeze", "resume_anywhere"},
		RequiredResume:      "full_state",
		Backend:             "docker",
		RequiredNodeLabel:   "pool=rl",
		ForbiddenNodeLabels: []string{"role=trainer"},
		Lifetime:            45 * time.Minute,
		BackendOptions:      map[string]map[string]string{"docker": {"network_mode": "host"}},
		Mounts:              []backend.Mount{{Source: "/host/a", Target: "/mnt/a", ReadOnly: true}},
	}
	got := SpecFromProto(SpecToProto(spec))
	if !reflect.DeepEqual(got, spec) {
		t.Fatalf("spec round-trip mismatch:\n got %+v\nwant %+v", got, spec)
	}
}

func TestNodeViewRoundTrip(t *testing.T) {
	view := placement.NodeView{
		NodeID:                "node-a",
		ClassHeadroom:         map[string]placement.Headroom{"rollout": {MemoryMB: 2048, CPUMillis: 4000}},
		Envelope:              placement.Headroom{MemoryMB: 4096, CPUMillis: 8000, GPUCount: 1},
		Granted:               placement.Headroom{MemoryMB: 1024, CPUMillis: 2000},
		Observed:              placement.Headroom{MemoryMB: 512, CPUMillis: 500},
		ThrottledPct:          12.5,
		LiveSandboxes:         3,
		CPUUsedPct:            25.0,
		MemUsedPct:            30.0,
		GPUFree:               1,
		Draining:              true,
		ClassReserveMB:        map[string]int64{"rollout": 384},
		ClassReserveCPUMillis: map[string]int64{"rollout": 400},
		ReportSeq:             42,
		InventoryReported:     true,
		InventoryTruncated:    false,
		LiveSandboxIDs:        []string{"sb-1", "sb-2"},
		LiveOwners:            []string{"owner-a"},
		Diagnostics:           map[string]float64{"reap_count": 2},
		ImageDigests:          map[string]struct{}{"img@sha256:abc": {}},
		ImageReferences:       map[string]struct{}{"alpine:latest": {}},
		Labels:                map[string]struct{}{"pool=rl": {}},
		Backends: []placement.BackendCapability{{
			Name:        "docker",
			Features:    map[string]struct{}{"host_mount": {}},
			ResumeLevel: "filesystem",
			HostMounts:  true,
		}},
	}
	got := NodeViewFromProto(NodeViewToProto(view))
	got.SeenAt = time.Time{}
	if !reflect.DeepEqual(got, view) {
		t.Fatalf("NodeView round-trip mismatch:\n got %+v\nwant %+v", got, view)
	}
}

func TestErrorAttributionRoundTrip(t *testing.T) {
	fin := time.Date(2026, 11, 29, 8, 0, 0, 0, time.UTC)
	orig := &AttributedError{
		GRPC:      codes.NotFound,
		Code:      "session_lost",
		Message:   "sandbox gone",
		Reason:    "oom",
		Exit:      137,
		ExitKnown: true,
		Finished:  fin,
		StateErr:  "OOMKilled",
	}
	wireErr := ToGRPCError(context.Background(), orig)
	decoded := FromGRPCError(wireErr)
	attr, ok := decoded.(*AttributedError)
	if !ok {
		t.Fatalf("expected *AttributedError, got %T: %v", decoded, decoded)
	}
	if attr.Code != "session_lost" || attr.Reason != "oom" || !attr.ExitKnown || attr.Exit != 137 || attr.StateErr != "OOMKilled" || !attr.Finished.Equal(fin) {
		t.Fatalf("decoded attribution mismatch: %+v", attr)
	}
}
