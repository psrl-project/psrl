package transport

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
	"psrl.dev/sandboxd/internal/control"
	"psrl.dev/sandboxd/internal/monitor"
	"psrl.dev/sandboxd/internal/node"
	"psrl.dev/sandboxd/internal/nodeagent"
	"psrl.dev/sandboxd/internal/pbconv"
	"psrl.dev/sandboxd/internal/placement"
	"psrl.dev/sandboxd/internal/quota"
)

type fakeExecBackend struct {
	mu      sync.Mutex
	nextID  atomic.Uint64
	files   map[string]map[string][]byte
	execErr error
}

func newFakeExecBackend() *fakeExecBackend {
	return &fakeExecBackend{files: map[string]map[string][]byte{}}
}

func (f *fakeExecBackend) Name() string                       { return "fake" }
func (f *fakeExecBackend) Mode() backend.SchedulingMode       { return backend.SchedulingDirect }
func (f *fakeExecBackend) Capabilities() backend.Capabilities { return backend.Capabilities{} }

func (f *fakeExecBackend) Create(_ context.Context, nodeID string, _ backend.Spec, _ string) (backend.Created, error) {
	id := fmt.Sprintf("sb-%d", f.nextID.Add(1))
	f.mu.Lock()
	f.files[id] = map[string][]byte{}
	f.mu.Unlock()
	return backend.Created{
		Handle: backend.Handle{Backend: "fake", SandboxID: id, NodeID: nodeID},
	}, nil
}

func (f *fakeExecBackend) Release(_ context.Context, h backend.Handle) error {
	f.mu.Lock()
	delete(f.files, h.SandboxID)
	f.mu.Unlock()
	return nil
}

func (f *fakeExecBackend) Status(_ context.Context, h backend.Handle) (string, error) {
	f.mu.Lock()
	_, ok := f.files[h.SandboxID]
	f.mu.Unlock()
	if !ok {
		return "exited", nil
	}
	return "running", nil
}

func (f *fakeExecBackend) Exec(
	_ context.Context, _ backend.Handle, _, command, _ string, _ map[string]string, _ backend.ExecOptions,
) (backend.ExecResult, error) {
	if f.execErr != nil {
		return backend.ExecResult{}, f.execErr
	}
	return backend.ExecResult{ExitCode: 0, Stdout: "out:" + command, Stderr: "err:" + command}, nil
}

func (f *fakeExecBackend) ReadFile(_ context.Context, h backend.Handle, path string) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	data, ok := f.files[h.SandboxID][path]
	if !ok {
		return nil, fmt.Errorf("missing %s: %w", path, backend.ErrPathNotFound)
	}
	return append([]byte(nil), data...), nil
}

func (f *fakeExecBackend) WriteFile(_ context.Context, h backend.Handle, path string, data []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.files[h.SandboxID]; !ok {
		return backend.ErrSessionLost
	}
	f.files[h.SandboxID][path] = append([]byte(nil), data...)
	return nil
}

func startNodeServer(t *testing.T, nodeID string, bk backend.Backend) (string, *nodeagent.Node) {
	t.Helper()
	adm, err := node.NewAdmission(node.Config{
		Envelope:        node.Resources{MemoryMB: 16384, CPUMillis: 16000},
		Classes:         map[string]node.ClassShare{"default": {Guaranteed: 0.5, Max: 1.0}},
		LocalCPUCeiling: 0.95,
		LocalMemCeiling: 0.95,
		LeaseTTL:        5 * time.Minute,
	})
	if err != nil {
		t.Fatalf("admission: %v", err)
	}
	lc, err := node.NewLifecycle(nodeID, adm, time.Minute)
	if err != nil {
		t.Fatalf("lifecycle: %v", err)
	}
	adm.SetPressure(node.Pressure{Valid: true})
	agent, err := nodeagent.NewNode(nodeagent.NodeConfig{
		NodeID:    nodeID,
		Admission: adm,
		Lifecycle: lc,
		Backends:  []backend.Backend{bk},
		Pressure:  func() node.Pressure { return node.Pressure{Valid: true} },
	})
	if err != nil {
		t.Fatalf("nodeagent: %v", err)
	}
	lis, err := Listen("127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	srv, _ := NewGRPCServer()
	v1.RegisterSandboxNodeServer(srv, NewNodeGRPCServer(agent))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(func() {
		srv.Stop()
		_ = lis.Close()
	})
	return lis.Addr().String(), agent
}

func TestTwoPlaneGRPCMultiplexedAndBinaryData(t *testing.T) {
	ctx := context.Background()
	bk1 := newFakeExecBackend()
	bk2 := newFakeExecBackend()
	addr1, _ := startNodeServer(t, "node-a", bk1)
	addr2, _ := startNodeServer(t, "node-b", bk2)

	fleetClient, err := NewFleetNodeClient(map[string]string{
		"node-a": addr1,
		"node-b": addr2,
	}, 10*time.Second, 30*time.Second)
	if err != nil {
		t.Fatalf("fleet client: %v", err)
	}
	t.Cleanup(func() { _ = fleetClient.Close() })

	mon := monitor.New(2 * time.Minute)
	fleetClient.PollFleet(ctx, mon, nil)

	reg, err := backend.NewRegistry([]backend.Backend{bk1}, "fake")
	if err != nil {
		t.Fatalf("registry: %v", err)
	}
	ledger, err := quota.New(quota.Config{
		Total:    quota.Amount{MemoryMB: 32768, CPUMillis: 32000},
		Classes:  map[string]quota.ClassShare{"default": {Guaranteed: 0.5, Max: 1.0}},
		LeaseTTL: time.Hour,
	})
	if err != nil {
		t.Fatalf("ledger: %v", err)
	}
	place, err := placement.New(placement.Config{ReservationTTL: 30 * time.Second, NodeTTL: 2 * time.Minute, SweepInterval: 10 * time.Second}, mon)
	if err != nil {
		t.Fatalf("placement: %v", err)
	}
	ctrl, err := control.NewControl(control.ControlConfig{
		Registry:  reg,
		Ledger:    ledger,
		Placement: place,
		Monitor:   mon,
		Nodes:     fleetClient,
	})
	if err != nil {
		t.Fatalf("control: %v", err)
	}

	lis, err := Listen("127.0.0.1:0")
	if err != nil {
		t.Fatalf("control listen: %v", err)
	}
	srv, _ := NewGRPCServer()
	v1.RegisterSandboxControlServer(srv, NewControlGRPCServer(ctrl, nil).WithDataPlane(fleetClient.Address))
	go func() { _ = srv.Serve(lis) }()
	t.Cleanup(func() {
		srv.Stop()
		_ = lis.Close()
	})

	conn, err := grpc.NewClient(DialTarget(lis.Addr().String()), DialOptions()...)
	if err != nil {
		t.Fatalf("dial control: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })

	// 1. Standard gRPC health probe
	hc, err := healthpb.NewHealthClient(conn).Check(ctx, &healthpb.HealthCheckRequest{})
	if err != nil || hc.GetStatus() != healthpb.HealthCheckResponse_SERVING {
		t.Fatalf("health check failed: resp=%v err=%v", hc, err)
	}

	client := v1.NewSandboxControlClient(conn)
	mem := int64(256)
	cpu := 1.0
	created, err := client.Create(ctx, &v1.CreateRequest{
		Spec: &v1.SandboxSpec{
			Source:        &v1.Source{Kind: v1.Source_IMAGE, Reference: "alpine:latest"},
			Resources:     &v1.Resources{MemoryMb: &mem, CpuCount: &cpu},
			ResourceClass: "default",
		},
	})
	if err != nil {
		t.Fatalf("create failed: %v", err)
	}
	if created.GetAgent().GetDataPlane() == "" || created.GetAgent().GetNodePlane() == "" {
		t.Fatalf("expected topology-resolved data_plane/node_plane, got %+v", created.GetAgent())
	}

	// 2. Direct binary WriteBytes/ReadBytes (including NUL and invalid UTF-8 bytes)
	rawPayload := []byte{0x00, 0x01, 0xff, 0xfe, 'p', '3', 'b', 0x00, 0x80}
	if _, err := client.WriteBytes(ctx, &v1.WriteBytesRequest{
		Handle: created.GetHandle(),
		Path:   "/tmp/blob.bin",
		Data:   rawPayload,
	}); err != nil {
		t.Fatalf("write_bytes failed: %v", err)
	}
	gotBlob, err := client.ReadBytes(ctx, &v1.ReadBytesRequest{
		Handle: created.GetHandle(),
		Path:   "/tmp/blob.bin",
	})
	if err != nil {
		t.Fatalf("read_bytes failed: %v", err)
	}
	if !bytes.Equal(gotBlob.GetData(), rawPayload) {
		t.Fatalf("binary round-trip mismatch: got %x want %x", gotBlob.GetData(), rawPayload)
	}

	// 3. Missing path returns path_not_found attribution (NOT session_lost)
	_, err = client.ReadBytes(ctx, &v1.ReadBytesRequest{
		Handle: created.GetHandle(),
		Path:   "/does/not/exist",
	})
	decoded := pbconv.FromGRPCError(err)
	var attr *pbconv.AttributedError
	if !errors.As(decoded, &attr) || attr.Code != "path_not_found" {
		t.Fatalf("expected path_not_found attribution, got %T (%v)", decoded, err)
	}

	// 4. High-concurrency HTTP/2 multiplexing burst (64 concurrent Execs on one channel)
	const concurrency = 64
	var wg sync.WaitGroup
	errCh := make(chan error, concurrency)
	for i := 0; i < concurrency; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			cmd := fmt.Sprintf("cmd-%d", idx)
			resp, err := client.Exec(ctx, &v1.ExecRequest{
				Handle:  created.GetHandle(),
				Command: cmd,
			})
			if err != nil {
				errCh <- err
				return
			}
			if resp.GetStdout() != "out:"+cmd || resp.GetStderr() != "err:"+cmd {
				errCh <- fmt.Errorf("unexpected output for %s: %+v", cmd, resp)
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent exec failed: %v", err)
	}

	// 5. Contract, ServiceDiagnostics, Fleet, Quota, Release
	contract, err := client.Contract(ctx, &v1.Empty{})
	if err != nil || contract.GetOwnerLeaseS() <= 0 {
		t.Fatalf("contract failed: resp=%v err=%v", contract, err)
	}
	diag, err := client.ServiceDiagnostics(ctx, &v1.Empty{})
	if err != nil || diag.GetFleet().GetLiveNodes() != 2 {
		t.Fatalf("diagnostics failed: resp=%v err=%v", diag, err)
	}
	if _, err := client.Release(ctx, created.GetHandle()); err != nil {
		t.Fatalf("release failed: %v", err)
	}

	// 6. Post-release Exec reports session_lost attribution
	_, err = client.Exec(ctx, &v1.ExecRequest{Handle: created.GetHandle(), Command: "echo hi"})
	decoded = pbconv.FromGRPCError(err)
	if !errors.As(decoded, &attr) || attr.Code != "session_lost" || status.Code(err) != codes.NotFound {
		t.Fatalf("expected session_lost after release, got %T (%v)", decoded, err)
	}
}
