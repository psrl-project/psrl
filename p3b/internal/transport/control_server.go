package transport

import (
	"context"
	"errors"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/pbconv"
	"psrl.dev/sandboxd/internal/timing"
)

// ControlGRPCServer adapts Control (and an optional co-located Node) to the
// generated v1.SandboxControlServer gRPC service.
type ControlGRPCServer struct {
	v1.UnimplementedSandboxControlServer

	control   *control.Control
	node      *nodeagent.Node
	dataPlane func(nodeID string) string
}

// NewControlGRPCServer builds the SDK-facing gRPC control-plane handler.
// localNode may be nil in a control-only deployment.
func NewControlGRPCServer(ctrl *control.Control, localNode *nodeagent.Node) *ControlGRPCServer {
	return &ControlGRPCServer{
		control: ctrl,
		node:    localNode,
	}
}

// WithDataPlane registers a resolver mapping node IDs to direct node-plane
// gRPC addresses so SDK data-plane traffic bypasses the control plane.
func (s *ControlGRPCServer) WithDataPlane(resolve func(nodeID string) string) *ControlGRPCServer {
	s.dataPlane = resolve
	return s
}

func (s *ControlGRPCServer) applyTopology(resp *v1.CreateResponse) *v1.CreateResponse {
	if resp == nil || s.dataPlane == nil {
		return resp
	}
	addr := s.dataPlane(resp.GetHandle().GetNodeId())
	if addr == "" {
		return resp
	}
	if resp.Agent == nil {
		resp.Agent = &v1.AgentEndpoint{}
	}
	resp.Agent.NodePlane = addr
	if resp.Agent.GetAddress() == "" {
		resp.Agent.DataPlane = addr
	}
	return resp
}

func (s *ControlGRPCServer) Create(ctx context.Context, req *v1.CreateRequest) (*v1.CreateResponse, error) {
	resp, err := s.control.Create(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return s.applyTopology(resp), nil
}

func (s *ControlGRPCServer) CreateGroup(ctx context.Context, req *v1.CreateGroupRequest) (*v1.CreateGroupResponse, error) {
	resp, err := s.control.CreateGroup(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	for _, member := range resp.GetMembers() {
		s.applyTopology(member)
	}
	return resp, nil
}

func (s *ControlGRPCServer) Release(ctx context.Context, req *v1.SandboxHandle) (*v1.Empty, error) {
	resp, err := s.control.Release(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) Status(ctx context.Context, req *v1.SandboxHandle) (*v1.StatusResponse, error) {
	resp, err := s.control.Status(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) ProvisionStatus(_ context.Context, req *v1.ProvisionStatusRequest) (*v1.ProvisionStatusResponse, error) {
	state, known := s.control.ProvisionState(req.GetTicket())
	if !known {
		return &v1.ProvisionStatusResponse{State: "unknown"}, nil
	}
	return &v1.ProvisionStatusResponse{
		State:          state.State,
		ElapsedS:       state.Elapsed.Seconds(),
		SinceProgressS: state.SinceProgress.Seconds(),
	}, nil
}

func (s *ControlGRPCServer) Pause(ctx context.Context, req *v1.PauseRequest) (*v1.Empty, error) {
	resp, err := s.control.Pause(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) Resume(ctx context.Context, req *v1.SandboxHandle) (*v1.Empty, error) {
	resp, err := s.control.Resume(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) Snapshot(ctx context.Context, req *v1.SnapshotRequest) (*v1.SnapshotRef, error) {
	resp, err := s.control.Snapshot(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) DeleteSnapshot(ctx context.Context, req *v1.SnapshotRef) (*v1.Empty, error) {
	resp, err := s.control.DeleteSnapshot(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) RenewOwner(ctx context.Context, req *v1.RenewOwnerRequest) (*v1.Empty, error) {
	if req.GetOwner() == "" {
		return nil, pbconv.ToGRPCError(ctx, status.Error(codes.InvalidArgument, "renew_owner requires an owner"))
	}
	s.control.RenewOwner(ctx, req.GetOwner())
	return &v1.Empty{}, nil
}

func (s *ControlGRPCServer) Touch(_ context.Context, req *v1.SandboxHandle) (*v1.Empty, error) {
	if s.node != nil {
		s.node.Touch(pbconv.HandleFromProto(req))
	}
	return &v1.Empty{}, nil
}

func (s *ControlGRPCServer) Exec(ctx context.Context, req *v1.ExecRequest) (*v1.ExecResponse, error) {
	nodes := s.control.Nodes()
	if nodes == nil {
		return nil, pbconv.ToGRPCError(ctx, status.Error(codes.Unimplemented, "no node client is configured"))
	}
	opts := execOptionsFromProto(req)
	res, err := nodes.ExecOn(ctx, pbconv.HandleFromProto(req.GetHandle()), req.GetCommand(), req.GetCwd(), req.GetEnv(), opts)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, preserveDataError(err))
	}
	return &v1.ExecResponse{
		ExitCode:  int32(res.ExitCode),
		Stdout:    res.Stdout,
		Stderr:    res.Stderr,
		Truncated: res.Truncated,
	}, nil
}

func (s *ControlGRPCServer) ReadBytes(ctx context.Context, req *v1.ReadBytesRequest) (*v1.ReadBytesResponse, error) {
	nodes := s.control.Nodes()
	if nodes == nil {
		return nil, pbconv.ToGRPCError(ctx, status.Error(codes.Unimplemented, "no node client is configured"))
	}
	data, err := nodes.ReadBytesOn(ctx, pbconv.HandleFromProto(req.GetHandle()), req.GetPath())
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, preserveDataError(err))
	}
	return &v1.ReadBytesResponse{Data: data}, nil
}

func (s *ControlGRPCServer) WriteBytes(ctx context.Context, req *v1.WriteBytesRequest) (*v1.Empty, error) {
	nodes := s.control.Nodes()
	if nodes == nil {
		return nil, pbconv.ToGRPCError(ctx, status.Error(codes.Unimplemented, "no node client is configured"))
	}
	if err := nodes.WriteBytesOn(ctx, pbconv.HandleFromProto(req.GetHandle()), req.GetPath(), req.GetData()); err != nil {
		return nil, pbconv.ToGRPCError(ctx, preserveDataError(err))
	}
	return &v1.Empty{}, nil
}

func (s *ControlGRPCServer) Fleet(ctx context.Context, req *v1.Empty) (*v1.FleetReport, error) {
	resp, err := s.control.Fleet(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) Quota(ctx context.Context, req *v1.Empty) (*v1.QuotaReport, error) {
	resp, err := s.control.Quota(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *ControlGRPCServer) ServiceDiagnostics(_ context.Context, _ *v1.Empty) (*v1.ServiceDiagnosticsResponse, error) {
	return s.control.ServiceDiagnosticsProto(), nil
}

func (s *ControlGRPCServer) Contract(_ context.Context, _ *v1.Empty) (*v1.ContractReport, error) {
	return &v1.ContractReport{
		OwnerHeartbeatIntervalS: timing.OwnerHeartbeatInterval.Seconds(),
		OwnerSilenceTtlS:        timing.OwnerSilenceTTL.Seconds(),
		OwnerLeaseS:             timing.OwnerLease.Seconds(),
		SweepIntervalS:          timing.SweepInterval.Seconds(),
		ReservationTtlS:         timing.ReservationTTL.Seconds(),
		RuntimeProbeIntervalS:   node.DefaultRuntimeProbeInterval.Seconds(),
	}, nil
}

func execOptionsFromProto(req *v1.ExecRequest) backend.ExecOptions {
	var opts backend.ExecOptions
	if req.TimeoutS != nil && *req.TimeoutS > 0 {
		opts.Timeout = time.Duration(*req.TimeoutS * float64(time.Second))
	}
	if req.SilenceTimeoutS != nil && *req.SilenceTimeoutS > 0 {
		opts.SilenceTimeout = time.Duration(*req.SilenceTimeoutS * float64(time.Second))
	}
	return opts
}

// preserveDataError keeps typed attribution intact and classifies bare
// transport/runtime errors explicitly.
func preserveDataError(err error) error {
	var coded interface{ WireCode() string }
	if errors.As(err, &coded) && coded.WireCode() != "" {
		return err
	}
	switch {
	case status.Code(err) == codes.NotFound:
		return err
	case errors.Is(err, backend.ErrPathNotFound):
		return err
	case errors.Is(err, backend.ErrSessionLost):
		return status.Error(codes.NotFound, err.Error())
	case status.Code(err) != codes.Unknown:
		return err
	default:
		return status.Error(codes.Unavailable, err.Error())
	}
}
