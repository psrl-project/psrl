package transport

import (
	"context"
	"fmt"
	"sort"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/monitor"
	"psrl.dev/sandboxd/internal/pbconv"
	"psrl.dev/sandboxd/internal/placement"
)

var _ control.NodeClient = (*FleetNodeClient)(nil)

// GRPCNodeClient talks to one remote node agent over a persistent,
// HTTP/2-multiplexed gRPC channel with keepalive and automatic reconnection.
type GRPCNodeClient struct {
	address       string
	timeout       time.Duration
	createTimeout time.Duration

	conn   *grpc.ClientConn
	client v1.SandboxNodeClient
}

// NewGRPCNodeClient opens a lazy, multiplexed HTTP/2 gRPC channel to address.
func NewGRPCNodeClient(address string, timeout, createTimeout time.Duration) (*GRPCNodeClient, error) {
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	if createTimeout <= 0 {
		createTimeout = timeout
	}
	conn, err := grpc.NewClient(DialTarget(address), DialOptions()...)
	if err != nil {
		return nil, fmt.Errorf("dial node %s: %w", address, err)
	}
	return &GRPCNodeClient{
		address:       address,
		timeout:       timeout,
		createTimeout: createTimeout,
		conn:          conn,
		client:        v1.NewSandboxNodeClient(conn),
	}, nil
}

// Address returns the configured address for this node.
func (c *GRPCNodeClient) Address() string { return c.address }

// Close tears down the underlying HTTP/2 connection.
func (c *GRPCNodeClient) Close() error {
	if c.conn == nil {
		return nil
	}
	return c.conn.Close()
}

func (c *GRPCNodeClient) withBudget(ctx context.Context, budget time.Duration) (context.Context, context.CancelFunc) {
	if d, ok := ctx.Deadline(); ok && time.Until(d) < budget {
		return ctx, func() {}
	}
	return context.WithTimeout(ctx, budget)
}

func (c *GRPCNodeClient) Admit(ctx context.Context, spec backend.Spec) (string, []int32, string, error) {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	resp, err := c.client.Admit(ctx, &v1.AdmitRequest{Spec: pbconv.SpecToProto(spec)})
	if err != nil {
		return "", nil, "", pbconv.FromGRPCError(err)
	}
	return resp.GetLeaseId(), resp.GetGpuIndices(), resp.GetRefusal(), nil
}

func (c *GRPCNodeClient) CreateOn(
	ctx context.Context, leaseID, backendName string, spec backend.Spec, callback string,
) (backend.Created, error) {
	ctx, cancel := c.withBudget(ctx, c.createTimeout)
	defer cancel()
	resp, err := c.client.CreateOn(ctx, &v1.CreateOnRequest{
		LeaseId:        leaseID,
		Spec:           pbconv.SpecToProto(spec),
		CallbackTarget: callback,
		Backend:        backendName,
	})
	if err != nil {
		return backend.Created{}, pbconv.FromGRPCError(err)
	}
	return pbconv.CreatedFromProto(resp), nil
}

func (c *GRPCNodeClient) ReleaseOn(ctx context.Context, handle backend.Handle) error {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	_, err := c.client.ReleaseOn(ctx, pbconv.HandleToProto(handle))
	return pbconv.FromGRPCError(err)
}

func (c *GRPCNodeClient) StatusOn(ctx context.Context, handle backend.Handle) (string, error) {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	resp, err := c.client.StatusOn(ctx, pbconv.HandleToProto(handle))
	if err != nil {
		return "", pbconv.FromGRPCError(err)
	}
	return pbconv.StatusName(resp.GetStatus()), nil
}

func (c *GRPCNodeClient) RenewOwner(ctx context.Context, owner string) error {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	_, err := c.client.RenewOwner(ctx, &v1.RenewOwnerRequest{Owner: owner})
	return pbconv.FromGRPCError(err)
}

func (c *GRPCNodeClient) ExecOn(
	ctx context.Context, handle backend.Handle, command, cwd string, env map[string]string, opts backend.ExecOptions,
) (backend.ExecResult, error) {
	budget := c.timeout
	if opts.Timeout > 0 {
		if want := opts.Timeout + 30*time.Second; want > budget {
			budget = want
		}
	}
	ctx, cancel := c.withBudget(ctx, budget)
	defer cancel()
	req := &v1.ExecRequest{
		Handle:  pbconv.HandleToProto(handle),
		Command: command,
		Cwd:     cwd,
		Env:     env,
	}
	if opts.Timeout > 0 {
		t := opts.Timeout.Seconds()
		req.TimeoutS = &t
	}
	if opts.SilenceTimeout > 0 {
		st := opts.SilenceTimeout.Seconds()
		req.SilenceTimeoutS = &st
	}
	resp, err := c.client.Exec(ctx, req)
	if err != nil {
		return backend.ExecResult{}, pbconv.FromGRPCError(err)
	}
	return backend.ExecResult{
		ExitCode:  int(resp.GetExitCode()),
		Stdout:    resp.GetStdout(),
		Stderr:    resp.GetStderr(),
		Truncated: resp.GetTruncated(),
	}, nil
}

func (c *GRPCNodeClient) ReadBytesOn(ctx context.Context, handle backend.Handle, path string) ([]byte, error) {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	resp, err := c.client.ReadBytes(ctx, &v1.ReadBytesRequest{
		Handle: pbconv.HandleToProto(handle),
		Path:   path,
	})
	if err != nil {
		return nil, pbconv.FromGRPCError(err)
	}
	return resp.GetData(), nil
}

func (c *GRPCNodeClient) WriteBytesOn(ctx context.Context, handle backend.Handle, path string, data []byte) error {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	_, err := c.client.WriteBytes(ctx, &v1.WriteBytesRequest{
		Handle: pbconv.HandleToProto(handle),
		Path:   path,
		Data:   data,
	})
	return pbconv.FromGRPCError(err)
}

// Report fetches the node's complete placement.NodeView over gRPC.
func (c *GRPCNodeClient) Report(ctx context.Context) (placement.NodeView, error) {
	ctx, cancel := c.withBudget(ctx, c.timeout)
	defer cancel()
	resp, err := c.client.Report(ctx, &v1.Empty{})
	if err != nil {
		return placement.NodeView{}, pbconv.FromGRPCError(err)
	}
	return pbconv.NodeViewFromProto(resp), nil
}

// FleetNodeClient routes NodeClient calls to per-node multiplexed GRPCNodeClients.
type FleetNodeClient struct {
	mu    sync.RWMutex
	nodes map[string]*GRPCNodeClient
}

// NewFleetNodeClient creates a fleet router with persistent gRPC channels to each node.
func NewFleetNodeClient(addresses map[string]string, timeout, createTimeout time.Duration) (*FleetNodeClient, error) {
	nodes := make(map[string]*GRPCNodeClient, len(addresses))
	for id, addr := range addresses {
		client, err := NewGRPCNodeClient(addr, timeout, createTimeout)
		if err != nil {
			for _, c := range nodes {
				_ = c.Close()
			}
			return nil, fmt.Errorf("node %q: %w", id, err)
		}
		nodes[id] = client
	}
	return &FleetNodeClient{nodes: nodes}, nil
}

// Close closes every node gRPC channel.
func (f *FleetNodeClient) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	var firstErr error
	for _, c := range f.nodes {
		if err := c.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

// Address returns the configured gRPC address for nodeID, or "".
func (f *FleetNodeClient) Address(nodeID string) string {
	f.mu.RLock()
	c := f.nodes[nodeID]
	f.mu.RUnlock()
	if c == nil {
		return ""
	}
	return c.Address()
}

// Nodes returns all configured node IDs in deterministic sorted order.
func (f *FleetNodeClient) Nodes() []string {
	f.mu.RLock()
	defer f.mu.RUnlock()
	ids := make([]string, 0, len(f.nodes))
	for id := range f.nodes {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func (f *FleetNodeClient) clientFor(nodeID string) (*GRPCNodeClient, error) {
	f.mu.RLock()
	c, ok := f.nodes[nodeID]
	f.mu.RUnlock()
	if !ok {
		return nil, status.Errorf(codes.NotFound, "unknown node %q", nodeID)
	}
	return c, nil
}

func (f *FleetNodeClient) Admit(ctx context.Context, nodeID string, spec backend.Spec) (string, []int32, string, error) {
	c, err := f.clientFor(nodeID)
	if err != nil {
		return "", nil, "", err
	}
	return c.Admit(ctx, spec)
}

func (f *FleetNodeClient) CreateOn(
	ctx context.Context, nodeID, leaseID, backendName string, spec backend.Spec, callback string,
) (backend.Created, error) {
	c, err := f.clientFor(nodeID)
	if err != nil {
		return backend.Created{}, err
	}
	return c.CreateOn(ctx, leaseID, backendName, spec, callback)
}

func (f *FleetNodeClient) ReleaseOn(ctx context.Context, handle backend.Handle) error {
	c, err := f.clientFor(handle.NodeID)
	if err != nil {
		return err
	}
	return c.ReleaseOn(ctx, handle)
}

func (f *FleetNodeClient) StatusOn(ctx context.Context, handle backend.Handle) (string, error) {
	c, err := f.clientFor(handle.NodeID)
	if err != nil {
		return "", err
	}
	return c.StatusOn(ctx, handle)
}

func (f *FleetNodeClient) RenewOwnerOn(ctx context.Context, nodeID, owner string) error {
	c, err := f.clientFor(nodeID)
	if err != nil {
		return err
	}
	return c.RenewOwner(ctx, owner)
}

func (f *FleetNodeClient) ExecOn(
	ctx context.Context, handle backend.Handle, command, cwd string, env map[string]string, opts backend.ExecOptions,
) (backend.ExecResult, error) {
	c, err := f.clientFor(handle.NodeID)
	if err != nil {
		return backend.ExecResult{}, err
	}
	return c.ExecOn(ctx, handle, command, cwd, env, opts)
}

func (f *FleetNodeClient) ReadBytesOn(ctx context.Context, handle backend.Handle, path string) ([]byte, error) {
	c, err := f.clientFor(handle.NodeID)
	if err != nil {
		return nil, err
	}
	return c.ReadBytesOn(ctx, handle, path)
}

func (f *FleetNodeClient) WriteBytesOn(ctx context.Context, handle backend.Handle, path string, data []byte) error {
	c, err := f.clientFor(handle.NodeID)
	if err != nil {
		return err
	}
	return c.WriteBytesOn(ctx, handle, path, data)
}

// PollFleet concurrently polls Report from every node, updates mon, and invokes
// onView for grant reconciliation.
func (f *FleetNodeClient) PollFleet(ctx context.Context, mon *monitor.Monitor, onView func(placement.NodeView)) {
	ids := f.Nodes()
	var wg sync.WaitGroup
	for _, id := range ids {
		wg.Add(1)
		go func(nodeID string) {
			defer wg.Done()
			c, err := f.clientFor(nodeID)
			if err != nil {
				return
			}
			view, err := c.Report(ctx)
			if err != nil {
				return
			}
			mon.Report(view)
			if onView != nil {
				onView(view)
			}
		}(id)
	}
	wg.Wait()
}
