package transport

import (
	"context"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/pbconv"
)

// NodeGRPCServer adapts a nodeagent.Node to the generated v1.SandboxNodeServer
// gRPC service for both control-to-node RPCs and direct SDK-to-node data traffic.
type NodeGRPCServer struct {
	v1.UnimplementedSandboxNodeServer

	node *nodeagent.Node
}

// NewNodeGRPCServer constructs the node-plane gRPC handler.
func NewNodeGRPCServer(agent *nodeagent.Node) *NodeGRPCServer {
	return &NodeGRPCServer{node: agent}
}

func (s *NodeGRPCServer) Admit(ctx context.Context, req *v1.AdmitRequest) (*v1.AdmitResponse, error) {
	resp, err := s.node.Admit(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *NodeGRPCServer) CreateOn(ctx context.Context, req *v1.CreateOnRequest) (*v1.CreateResponse, error) {
	resp, err := s.node.CreateOn(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *NodeGRPCServer) ReleaseOn(ctx context.Context, req *v1.SandboxHandle) (*v1.Empty, error) {
	resp, err := s.node.ReleaseOn(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}

func (s *NodeGRPCServer) StatusOn(ctx context.Context, req *v1.SandboxHandle) (*v1.StatusResponse, error) {
	st, err := s.node.StatusOn(ctx, pbconv.HandleFromProto(req))
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return &v1.StatusResponse{Status: pbconv.StatusValue(st)}, nil
}

func (s *NodeGRPCServer) RenewOwner(ctx context.Context, req *v1.RenewOwnerRequest) (*v1.Empty, error) {
	if req.GetOwner() == "" {
		return nil, pbconv.ToGRPCError(ctx, status.Error(codes.InvalidArgument, "renew_owner requires an owner"))
	}
	s.node.RenewOwner(req.GetOwner())
	return &v1.Empty{}, nil
}

func (s *NodeGRPCServer) Touch(_ context.Context, req *v1.SandboxHandle) (*v1.Empty, error) {
	s.node.Touch(pbconv.HandleFromProto(req))
	return &v1.Empty{}, nil
}

func (s *NodeGRPCServer) Exec(ctx context.Context, req *v1.ExecRequest) (*v1.ExecResponse, error) {
	res, err := s.node.Exec(
		ctx,
		pbconv.HandleFromProto(req.GetHandle()),
		req.GetCommand(),
		req.GetCwd(),
		req.GetEnv(),
		execOptionsFromProto(req),
	)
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

func (s *NodeGRPCServer) ReadBytes(ctx context.Context, req *v1.ReadBytesRequest) (*v1.ReadBytesResponse, error) {
	data, err := s.node.ReadBytes(ctx, pbconv.HandleFromProto(req.GetHandle()), req.GetPath())
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, preserveDataError(err))
	}
	return &v1.ReadBytesResponse{Data: data}, nil
}

func (s *NodeGRPCServer) WriteBytes(ctx context.Context, req *v1.WriteBytesRequest) (*v1.Empty, error) {
	if err := s.node.WriteBytes(ctx, pbconv.HandleFromProto(req.GetHandle()), req.GetPath(), req.GetData()); err != nil {
		return nil, pbconv.ToGRPCError(ctx, preserveDataError(err))
	}
	return &v1.Empty{}, nil
}

func (s *NodeGRPCServer) Report(ctx context.Context, req *v1.Empty) (*v1.NodeView, error) {
	return s.node.Report(ctx, req)
}

func (s *NodeGRPCServer) Sweep(ctx context.Context, req *v1.Empty) (*v1.SweepReport, error) {
	resp, err := s.node.Sweep(ctx, req)
	if err != nil {
		return nil, pbconv.ToGRPCError(ctx, err)
	}
	return resp, nil
}
