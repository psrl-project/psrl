// Package pbconv converts between generated protobuf messages and internal domain types.
package pbconv

import (
	"math"
	"time"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/placement"
	"psrl.dev/sandboxd/internal/quota"
)

// SpecFromProto converts a protobuf SandboxSpec into a domain backend.Spec.
func SpecFromProto(in *v1.SandboxSpec) backend.Spec {
	if in == nil {
		return backend.Spec{}
	}
	spec := backend.Spec{
		Source: backend.Source{
			Kind:      SourceKindName(in.GetSource().GetKind()),
			Reference: in.GetSource().GetReference(),
		},
		ResourceClass:       in.GetResourceClass(),
		WorkflowID:          in.GetWorkflowId(),
		IdempotencyKey:      in.GetIdempotencyKey(),
		Env:                 in.GetEnv(),
		Metadata:            in.GetMetadata(),
		Workdir:             in.GetWorkdir(),
		ExecMode:            ExecModeName(in.GetExecMode()),
		RequiredResume:      ResumeLevelName(in.GetRequiredResumeLevel()),
		Backend:             in.GetBackend(),
		RequiredNodeLabel:   in.GetRequiredNodeLabel(),
		ForbiddenNodeLabels: in.GetForbiddenNodeLabels(),
	}
	if in.GetLifetimeS() > 0 {
		spec.Lifetime = time.Duration(in.GetLifetimeS()) * time.Second
	}
	if res := in.GetResources(); res != nil {
		if res.CpuCount != nil {
			spec.Resources.CPUCount = *res.CpuCount
		}
		if res.MemoryMb != nil {
			spec.Resources.MemoryMB = *res.MemoryMb
		}
		if res.DiskMb != nil {
			spec.Resources.DiskMB = *res.DiskMb
		}
		if res.GpuCount != nil {
			spec.Resources.GPUCount = *res.GpuCount
		}
	}
	for _, feature := range in.GetRequiredFeatures() {
		if name := FeatureName(feature); name != "" {
			spec.RequiredFeatures = append(spec.RequiredFeatures, name)
		}
	}
	for _, mount := range in.GetMounts() {
		spec.Mounts = append(spec.Mounts, backend.Mount{
			Source:   mount.GetSource(),
			Target:   mount.GetTarget(),
			ReadOnly: mount.GetReadOnly(),
		})
	}
	if raw := in.GetBackendOptions(); len(raw) > 0 {
		spec.BackendOptions = make(map[string]map[string]string, len(raw))
		for name, entry := range raw {
			if values := entry.GetValues(); len(values) > 0 {
				copied := make(map[string]string, len(values))
				for k, v := range values {
					copied[k] = v
				}
				spec.BackendOptions[name] = copied
			}
		}
	}
	return spec
}

// SpecToProto converts a domain backend.Spec into a protobuf SandboxSpec.
func SpecToProto(spec backend.Spec) *v1.SandboxSpec {
	out := &v1.SandboxSpec{
		Source:              &v1.Source{Kind: SourceKindValue(spec.Source.Kind), Reference: spec.Source.Reference},
		ResourceClass:       spec.ResourceClass,
		WorkflowId:          spec.WorkflowID,
		IdempotencyKey:      spec.IdempotencyKey,
		Env:                 spec.Env,
		Metadata:            spec.Metadata,
		Workdir:             spec.Workdir,
		ExecMode:            ExecModeValue(spec.ExecMode),
		RequiredResumeLevel: ResumeLevelValue(spec.RequiredResume),
		Backend:             spec.Backend,
		RequiredNodeLabel:   spec.RequiredNodeLabel,
		ForbiddenNodeLabels: spec.ForbiddenNodeLabels,
		Resources:           &v1.Resources{},
	}
	if spec.Resources.CPUCount > 0 {
		cpu := spec.Resources.CPUCount
		out.Resources.CpuCount = &cpu
	}
	if spec.Resources.MemoryMB > 0 {
		memory := spec.Resources.MemoryMB
		out.Resources.MemoryMb = &memory
	}
	if spec.Resources.DiskMB > 0 {
		disk := spec.Resources.DiskMB
		out.Resources.DiskMb = &disk
	}
	if spec.Resources.GPUCount > 0 {
		gpus := spec.Resources.GPUCount
		out.Resources.GpuCount = &gpus
	}
	if spec.Lifetime > 0 {
		out.LifetimeS = int64(spec.Lifetime / time.Second)
	}
	for _, feature := range spec.RequiredFeatures {
		out.RequiredFeatures = append(out.RequiredFeatures, FeatureValue(feature))
	}
	for _, mount := range spec.Mounts {
		out.Mounts = append(out.Mounts, &v1.Mount{
			Source:   mount.Source,
			Target:   mount.Target,
			ReadOnly: mount.ReadOnly,
		})
	}
	if len(spec.BackendOptions) > 0 {
		out.BackendOptions = make(map[string]*v1.BackendOptions, len(spec.BackendOptions))
		for name, values := range spec.BackendOptions {
			out.BackendOptions[name] = &v1.BackendOptions{Values: values}
		}
	}
	return out
}

// HandleToProto converts a domain backend.Handle into a protobuf SandboxHandle.
func HandleToProto(h backend.Handle) *v1.SandboxHandle {
	return &v1.SandboxHandle{
		Backend:   h.Backend,
		SandboxId: h.SandboxID,
		NodeId:    h.NodeID,
	}
}

// HandleFromProto converts a protobuf SandboxHandle into a domain backend.Handle.
func HandleFromProto(h *v1.SandboxHandle) backend.Handle {
	if h == nil {
		return backend.Handle{}
	}
	return backend.Handle{
		Backend:   h.GetBackend(),
		SandboxID: h.GetSandboxId(),
		NodeID:    h.GetNodeId(),
	}
}

// PlacementRequest derives a placement.Request from a domain Spec.
func PlacementRequest(spec backend.Spec, backendName, ownerID string) placement.Request {
	req := placement.Request{
		Backend:           backendName,
		RequiredFeatures:  spec.RequiredFeatures,
		RequiredResume:    spec.RequiredResume,
		RequiresHostMount: len(spec.Mounts) > 0,
		GPUCount:          spec.Resources.GPUCount,
		RequiredLabel:     spec.RequiredNodeLabel,
		ForbiddenLabels:   spec.ForbiddenNodeLabels,
		OwnerID:           ownerID,
		ResourceClass:     OrDefault(spec.ResourceClass, "default"),
		Footprint: placement.Headroom{
			MemoryMB:  spec.Resources.MemoryMB,
			CPUMillis: int64(math.Round(spec.Resources.CPUCount * 1000)),
			GPUCount:  spec.Resources.GPUCount,
			DiskMB:    spec.Resources.DiskMB,
		},
	}
	if spec.Source.Kind == "image" && spec.Source.Reference != "" {
		if containsAt(spec.Source.Reference) {
			req.ImageDigests = []string{spec.Source.Reference}
		} else {
			req.ImageReferences = []string{spec.Source.Reference}
		}
	}
	return req
}

// QuotaAmount converts a spec's resource declaration into a quota.Amount.
func QuotaAmount(spec backend.Spec) quota.Amount {
	return quota.Amount{
		MemoryMB:  spec.Resources.MemoryMB,
		CPUMillis: int64(math.Round(spec.Resources.CPUCount * 1000)),
		GPUCount:  spec.Resources.GPUCount,
		DiskMB:    spec.Resources.DiskMB,
	}
}

// NodeResources converts a spec's resource declaration into node.Resources.
func NodeResources(spec backend.Spec) node.Resources {
	return node.Resources{
		MemoryMB:  spec.Resources.MemoryMB,
		CPUMillis: int64(math.Round(spec.Resources.CPUCount * 1000)),
		GPUCount:  spec.Resources.GPUCount,
		DiskMB:    spec.Resources.DiskMB,
	}
}

// CreatedToProto converts a backend.Created into a protobuf CreateResponse.
func CreatedToProto(created backend.Created) *v1.CreateResponse {
	return &v1.CreateResponse{
		Handle:       HandleToProto(created.Handle),
		Capabilities: CapabilitiesToProto(created.Capabilities),
		Agent: &v1.AgentEndpoint{
			Address:           created.Agent.Address,
			Headers:           created.Agent.Headers,
			CallbackHostAlias: created.Agent.CallbackHostAlias,
			CallbackPort:      created.Agent.CallbackPort,
		},
		WarmStart: created.WarmStart,
	}
}

// CreatedFromProto converts a protobuf CreateResponse into a domain backend.Created.
func CreatedFromProto(resp *v1.CreateResponse) backend.Created {
	if resp == nil {
		return backend.Created{}
	}
	return backend.Created{
		Handle:       HandleFromProto(resp.GetHandle()),
		Capabilities: CapabilitiesFromProto(resp.GetCapabilities()),
		Agent: backend.AgentEndpoint{
			Address:           resp.GetAgent().GetAddress(),
			Headers:           resp.GetAgent().GetHeaders(),
			CallbackHostAlias: resp.GetAgent().GetCallbackHostAlias(),
			CallbackPort:      resp.GetAgent().GetCallbackPort(),
		},
		WarmStart: resp.GetWarmStart(),
	}
}

// CapabilitiesToProto converts backend.Capabilities to protobuf.
func CapabilitiesToProto(capabilities backend.Capabilities) *v1.Capabilities {
	out := &v1.Capabilities{
		ResumeLevel: ResumeLevelValue(capabilities.ResumeLevel),
	}
	for _, feature := range capabilities.Features {
		if value := FeatureValue(feature); value != v1.Feature_FEATURE_UNSPECIFIED {
			out.Features = append(out.Features, value)
		}
	}
	for _, mode := range capabilities.PauseModes {
		if value := PauseModeValue(mode); value != v1.PauseMode_PAUSE_MODE_UNSPECIFIED {
			out.PauseModes = append(out.PauseModes, value)
		}
	}
	return out
}

// CapabilitiesFromProto converts protobuf Capabilities to domain backend.Capabilities.
func CapabilitiesFromProto(capabilities *v1.Capabilities) backend.Capabilities {
	out := backend.Capabilities{
		ResumeLevel: ResumeLevelName(capabilities.GetResumeLevel()),
	}
	for _, feature := range capabilities.GetFeatures() {
		if name := FeatureName(feature); name != "" {
			out.Features = append(out.Features, name)
		}
	}
	for _, mode := range capabilities.GetPauseModes() {
		if name := PauseModeName(mode); name != "" {
			out.PauseModes = append(out.PauseModes, name)
		}
	}
	return out
}

func HeadroomToProto(r node.Resources) *v1.Headroom {
	return &v1.Headroom{MemoryMb: r.MemoryMB, CpuMillis: r.CPUMillis, GpuCount: r.GPUCount, DiskMb: r.DiskMB}
}

func QuotaHeadroomToProto(a quota.Amount) *v1.Headroom {
	return &v1.Headroom{MemoryMb: a.MemoryMB, CpuMillis: a.CPUMillis, GpuCount: a.GPUCount, DiskMb: a.DiskMB}
}

func PlacementHeadroomToProto(r placement.Headroom) *v1.Headroom {
	return &v1.Headroom{MemoryMb: r.MemoryMB, CpuMillis: r.CPUMillis, GpuCount: r.GPUCount, DiskMb: r.DiskMB}
}

func PlacementHeadroomFromProto(h *v1.Headroom) placement.Headroom {
	if h == nil {
		return placement.Headroom{}
	}
	return placement.Headroom{
		MemoryMB:  h.GetMemoryMb(),
		CPUMillis: h.GetCpuMillis(),
		GPUCount:  h.GetGpuCount(),
		DiskMB:    h.GetDiskMb(),
	}
}

func PlacementHeadroom(r node.Resources) placement.Headroom {
	return placement.Headroom{MemoryMB: r.MemoryMB, CPUMillis: r.CPUMillis, GPUCount: r.GPUCount, DiskMB: r.DiskMB}
}

var featureValues = map[string]v1.Feature{
	"freeze":               v1.Feature_FREEZE,
	"hibernate":            v1.Feature_HIBERNATE,
	"filesystem_snapshot":  v1.Feature_FILESYSTEM_SNAPSHOT,
	"full_state_snapshot":  v1.Feature_FULL_STATE_SNAPSHOT,
	"restore":              v1.Feature_RESTORE,
	"native_fork":          v1.Feature_NATIVE_FORK,
	"host_mount":           v1.Feature_HOST_MOUNT,
	"resume_anywhere":      v1.Feature_RESUME_ANYWHERE,
	"warm_pool":            v1.Feature_WARM_POOL,
	"image_on_demand":      v1.Feature_IMAGE_ON_DEMAND,
	"image_block_delivery": v1.Feature_IMAGE_BLOCK_DELIVERY,
	"template_build":       v1.Feature_TEMPLATE_BUILD,
	"volume":               v1.Feature_VOLUME,
	"egress_policy":        v1.Feature_EGRESS_POLICY,
	"credential_injection": v1.Feature_CREDENTIAL_INJECTION,
	"isolation_runtime":    v1.Feature_ISOLATION_RUNTIME,
}

func FeatureName(f v1.Feature) string {
	switch f {
	case v1.Feature_FREEZE:
		return "freeze"
	case v1.Feature_HIBERNATE:
		return "hibernate"
	case v1.Feature_FILESYSTEM_SNAPSHOT:
		return "filesystem_snapshot"
	case v1.Feature_FULL_STATE_SNAPSHOT:
		return "full_state_snapshot"
	case v1.Feature_RESTORE:
		return "restore"
	case v1.Feature_NATIVE_FORK:
		return "native_fork"
	case v1.Feature_HOST_MOUNT:
		return "host_mount"
	case v1.Feature_RESUME_ANYWHERE:
		return "resume_anywhere"
	case v1.Feature_WARM_POOL:
		return "warm_pool"
	case v1.Feature_IMAGE_ON_DEMAND:
		return "image_on_demand"
	case v1.Feature_IMAGE_BLOCK_DELIVERY:
		return "image_block_delivery"
	case v1.Feature_TEMPLATE_BUILD:
		return "template_build"
	case v1.Feature_VOLUME:
		return "volume"
	case v1.Feature_EGRESS_POLICY:
		return "egress_policy"
	case v1.Feature_CREDENTIAL_INJECTION:
		return "credential_injection"
	case v1.Feature_ISOLATION_RUNTIME:
		return "isolation_runtime"
	default:
		return ""
	}
}

func FeatureValue(name string) v1.Feature { return featureValues[name] }

func ResumeLevelName(level v1.ResumeLevel) string {
	switch level {
	case v1.ResumeLevel_FILESYSTEM:
		return "filesystem"
	case v1.ResumeLevel_FULL_STATE:
		return "full_state"
	default:
		return ""
	}
}

func ResumeLevelValue(name string) v1.ResumeLevel {
	switch name {
	case "filesystem":
		return v1.ResumeLevel_FILESYSTEM
	case "full_state":
		return v1.ResumeLevel_FULL_STATE
	default:
		return v1.ResumeLevel_RESUME_LEVEL_UNSPECIFIED
	}
}

func PauseModeName(mode v1.PauseMode) string {
	switch mode {
	case v1.PauseMode_PAUSE_FREEZE:
		return "freeze"
	case v1.PauseMode_PAUSE_HIBERNATE:
		return "hibernate"
	default:
		return ""
	}
}

func PauseModeValue(name string) v1.PauseMode {
	switch name {
	case "freeze":
		return v1.PauseMode_PAUSE_FREEZE
	case "hibernate":
		return v1.PauseMode_PAUSE_HIBERNATE
	default:
		return v1.PauseMode_PAUSE_MODE_UNSPECIFIED
	}
}

func SnapshotKindName(kind v1.SnapshotKind) string {
	switch kind {
	case v1.SnapshotKind_SNAPSHOT_FILESYSTEM:
		return "filesystem"
	case v1.SnapshotKind_SNAPSHOT_FULL_STATE:
		return "full_state"
	default:
		return ""
	}
}

func SnapshotKindValue(name string) v1.SnapshotKind {
	switch name {
	case "filesystem":
		return v1.SnapshotKind_SNAPSHOT_FILESYSTEM
	case "full_state":
		return v1.SnapshotKind_SNAPSHOT_FULL_STATE
	default:
		return v1.SnapshotKind_SNAPSHOT_KIND_UNSPECIFIED
	}
}

func SourceKindName(kind v1.Source_Kind) string {
	switch kind {
	case v1.Source_IMAGE:
		return "image"
	case v1.Source_TEMPLATE:
		return "template"
	default:
		return ""
	}
}

func SourceKindValue(name string) v1.Source_Kind {
	switch name {
	case "image":
		return v1.Source_IMAGE
	case "template":
		return v1.Source_TEMPLATE
	default:
		return v1.Source_KIND_UNSPECIFIED
	}
}

func ExecModeName(mode v1.ExecMode) string {
	switch mode {
	case v1.ExecMode_PERSISTENT:
		return "persistent"
	case v1.ExecMode_ONE_SHOT:
		return "one_shot"
	default:
		return ""
	}
}

func ExecModeValue(name string) v1.ExecMode {
	switch name {
	case "persistent":
		return v1.ExecMode_PERSISTENT
	case "one_shot":
		return v1.ExecMode_ONE_SHOT
	default:
		return v1.ExecMode_EXEC_MODE_UNSPECIFIED
	}
}

func StatusValue(name string) v1.SandboxStatus {
	switch name {
	case "running":
		return v1.SandboxStatus_RUNNING
	case "paused":
		return v1.SandboxStatus_PAUSED
	case "exited":
		return v1.SandboxStatus_EXITED
	case "terminated":
		return v1.SandboxStatus_TERMINATED
	default:
		return v1.SandboxStatus_SANDBOX_STATUS_UNSPECIFIED
	}
}

func StatusName(s v1.SandboxStatus) string {
	switch s {
	case v1.SandboxStatus_RUNNING:
		return "running"
	case v1.SandboxStatus_PAUSED:
		return "paused"
	case v1.SandboxStatus_EXITED:
		return "exited"
	case v1.SandboxStatus_TERMINATED:
		return "terminated"
	default:
		return "unknown"
	}
}

func OrDefault(value, fallback string) string {
	if value == "" {
		return fallback
	}
	return value
}

func containsAt(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] == '@' {
			return true
		}
	}
	return false
}

// OwnerOf extracts the logical owner ID from a spec's metadata or workflow ID.
func OwnerOf(spec backend.Spec) string {
	if owner := spec.Metadata[backend.OwnerMetadataKey]; owner != "" {
		return owner
	}
	if spec.WorkflowID != "" {
		return spec.WorkflowID
	}
	return "anonymous"
}
