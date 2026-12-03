package transport

import (
	"context"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/pbconv"
)

var _ control.NodeClient = (*LocalNodeClient)(nil)

// LocalNodeClient calls a co-located nodeagent.Node in-process with zero
// network or serialization overhead.
type LocalNodeClient struct {
	node *nodeagent.Node
}

// NewLocalNodeClient returns an in-process NodeClient.
func NewLocalNodeClient(agent *nodeagent.Node) *LocalNodeClient {
	return &LocalNodeClient{node: agent}
}

func (l *LocalNodeClient) Admit(ctx context.Context, _ string, spec backend.Spec) (string, []int32, string, error) {
	resp, err := l.node.Admit(ctx, &v1.AdmitRequest{Spec: pbconv.SpecToProto(spec)})
	if err != nil {
		return "", nil, "", err
	}
	return resp.GetLeaseId(), resp.GetGpuIndices(), resp.GetRefusal(), nil
}

func (l *LocalNodeClient) CreateOn(
	ctx context.Context, _, leaseID, backendName string, spec backend.Spec, callback string,
) (backend.Created, error) {
	resp, err := l.node.CreateOn(ctx, &v1.CreateOnRequest{
		LeaseId:        leaseID,
		Spec:           pbconv.SpecToProto(spec),
		CallbackTarget: callback,
		Backend:        backendName,
	})
	if err != nil {
		return backend.Created{}, err
	}
	return pbconv.CreatedFromProto(resp), nil
}

func (l *LocalNodeClient) ReleaseOn(ctx context.Context, handle backend.Handle) error {
	_, err := l.node.ReleaseOn(ctx, pbconv.HandleToProto(handle))
	return err
}

func (l *LocalNodeClient) StatusOn(ctx context.Context, handle backend.Handle) (string, error) {
	return l.node.StatusOn(ctx, handle)
}

func (l *LocalNodeClient) RenewOwnerOn(_ context.Context, _, owner string) error {
	l.node.RenewOwner(owner)
	return nil
}

func (l *LocalNodeClient) ExecOn(
	ctx context.Context, handle backend.Handle, command, cwd string, env map[string]string, opts backend.ExecOptions,
) (backend.ExecResult, error) {
	return l.node.Exec(ctx, handle, command, cwd, env, opts)
}

func (l *LocalNodeClient) ReadBytesOn(ctx context.Context, handle backend.Handle, path string) ([]byte, error) {
	return l.node.ReadBytes(ctx, handle, path)
}

func (l *LocalNodeClient) WriteBytesOn(ctx context.Context, handle backend.Handle, path string, data []byte) error {
	return l.node.WriteBytes(ctx, handle, path, data)
}
