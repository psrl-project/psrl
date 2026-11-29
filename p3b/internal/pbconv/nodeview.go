package pbconv

import (
	"time"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/placement"
)

// NodeViewToProto converts a placement.NodeView into a complete protobuf NodeView.
func NodeViewToProto(view placement.NodeView) *v1.NodeView {
	out := &v1.NodeView{
		NodeId:                view.NodeID,
		ClassHeadroom:         make(map[string]*v1.Headroom, len(view.ClassHeadroom)),
		Envelope:              PlacementHeadroomToProto(view.Envelope),
		Granted:               PlacementHeadroomToProto(view.Granted),
		Observed:              PlacementHeadroomToProto(view.Observed),
		ThrottledPct:          view.ThrottledPct,
		LiveSandboxes:         int32(view.LiveSandboxes),
		CpuUsedPct:            view.CPUUsedPct,
		MemUsedPct:            view.MemUsedPct,
		GpuFree:               view.GPUFree,
		Draining:              view.Draining,
		ClassReserveMb:        view.ClassReserveMB,
		ClassReserveCpuMillis: view.ClassReserveCPUMillis,
		ReportSeq:             view.ReportSeq,
		InventoryReported:     view.InventoryReported,
		InventoryTruncated:    view.InventoryTruncated,
		LiveSandboxIds:        view.LiveSandboxIDs,
		LiveOwners:            view.LiveOwners,
		Diagnostics:           view.Diagnostics,
	}
	for class, hr := range view.ClassHeadroom {
		out.ClassHeadroom[class] = PlacementHeadroomToProto(hr)
	}
	for _, b := range view.Backends {
		bv := &v1.BackendView{
			Name:        b.Name,
			ResumeLevel: ResumeLevelValue(b.ResumeLevel),
			HostMounts:  b.HostMounts,
		}
		for f := range b.Features {
			if val := FeatureValue(f); val != v1.Feature_FEATURE_UNSPECIFIED {
				bv.Features = append(bv.Features, val)
			}
		}
		out.Backends = append(out.Backends, bv)
	}
	for d := range view.ImageDigests {
		out.ImageDigests = append(out.ImageDigests, d)
	}
	for ref := range view.ImageReferences {
		out.ImageReferences = append(out.ImageReferences, ref)
	}
	for l := range view.Labels {
		out.Labels = append(out.Labels, l)
	}
	return out
}

// NodeViewFromProto converts a protobuf NodeView into a placement.NodeView.
func NodeViewFromProto(in *v1.NodeView) placement.NodeView {
	if in == nil {
		return placement.NodeView{}
	}
	view := placement.NodeView{
		NodeID:                in.GetNodeId(),
		SeenAt:                time.Now(),
		ClassHeadroom:         make(map[string]placement.Headroom, len(in.GetClassHeadroom())),
		Envelope:              PlacementHeadroomFromProto(in.GetEnvelope()),
		Granted:               PlacementHeadroomFromProto(in.GetGranted()),
		Observed:              PlacementHeadroomFromProto(in.GetObserved()),
		ThrottledPct:          in.GetThrottledPct(),
		LiveSandboxes:         int(in.GetLiveSandboxes()),
		CPUUsedPct:            in.GetCpuUsedPct(),
		MemUsedPct:            in.GetMemUsedPct(),
		GPUFree:               in.GetGpuFree(),
		Draining:              in.GetDraining(),
		ImageDigests:          make(map[string]struct{}, len(in.GetImageDigests())),
		ImageReferences:       make(map[string]struct{}, len(in.GetImageReferences())),
		Labels:                make(map[string]struct{}, len(in.GetLabels())),
		ClassReserveMB:        in.GetClassReserveMb(),
		ClassReserveCPUMillis: in.GetClassReserveCpuMillis(),
		ReportSeq:             in.GetReportSeq(),
		InventoryReported:     in.GetInventoryReported(),
		InventoryTruncated:    in.GetInventoryTruncated(),
		LiveSandboxIDs:        in.GetLiveSandboxIds(),
		LiveOwners:            in.GetLiveOwners(),
		Diagnostics:           in.GetDiagnostics(),
	}
	for class, hr := range in.GetClassHeadroom() {
		view.ClassHeadroom[class] = PlacementHeadroomFromProto(hr)
	}
	for _, bv := range in.GetBackends() {
		feats := make(map[string]struct{}, len(bv.GetFeatures()))
		for _, f := range bv.GetFeatures() {
			if name := FeatureName(f); name != "" {
				feats[name] = struct{}{}
			}
		}
		view.Backends = append(view.Backends, placement.BackendCapability{
			Name:        bv.GetName(),
			Features:    feats,
			ResumeLevel: ResumeLevelName(bv.GetResumeLevel()),
			HostMounts:  bv.GetHostMounts(),
		})
	}
	for _, d := range in.GetImageDigests() {
		view.ImageDigests[d] = struct{}{}
	}
	for _, ref := range in.GetImageReferences() {
		view.ImageReferences[ref] = struct{}{}
	}
	for _, l := range in.GetLabels() {
		view.Labels[l] = struct{}{}
	}
	return view
}
