// Package transport implements high-performance HTTP/2 gRPC servers and
// multiplexed clients for the sandboxd control plane and node plane.
package transport

import (
	"context"
	"fmt"
	"net"
	"os"
	"strings"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/keepalive"
)

const (
	// MaxMessageBytes bounds single gRPC request/response payloads (64 MiB),
	// allowing large file transfers and command output tails without hitting
	// gRPC's default 4 MiB limit.
	MaxMessageBytes = 64 << 20

	// MaxConcurrentStreams allows high rollout burst fan-out over a single
	// persistent HTTP/2 connection without head-of-line queuing.
	MaxConcurrentStreams = 1024

	initialStreamWindowBytes = 4 << 20
	initialConnWindowBytes   = 16 << 20
	socketBufferBytes        = 64 << 10
)

// ServerOptions returns gRPC server options tuned for high-concurrency,
// low-latency sandbox control and node traffic.
func ServerOptions() []grpc.ServerOption {
	return []grpc.ServerOption{
		grpc.MaxRecvMsgSize(MaxMessageBytes),
		grpc.MaxSendMsgSize(MaxMessageBytes),
		grpc.MaxConcurrentStreams(MaxConcurrentStreams),
		grpc.InitialWindowSize(initialStreamWindowBytes),
		grpc.InitialConnWindowSize(initialConnWindowBytes),
		grpc.ReadBufferSize(socketBufferBytes),
		grpc.WriteBufferSize(socketBufferBytes),
		grpc.KeepaliveParams(keepalive.ServerParameters{
			Time:    30 * time.Second,
			Timeout: 10 * time.Second,
		}),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{
			MinTime:             10 * time.Second,
			PermitWithoutStream: true,
		}),
	}
}

// DialOptions returns gRPC client options tuned for persistent multiplexed
// HTTP/2 channels between control plane and node agents.
func DialOptions() []grpc.DialOption {
	return []grpc.DialOption{
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(
			grpc.MaxCallRecvMsgSize(MaxMessageBytes),
			grpc.MaxCallSendMsgSize(MaxMessageBytes),
		),
		grpc.WithInitialWindowSize(initialStreamWindowBytes),
		grpc.WithInitialConnWindowSize(initialConnWindowBytes),
		grpc.WithReadBufferSize(socketBufferBytes),
		grpc.WithWriteBufferSize(socketBufferBytes),
		grpc.WithKeepaliveParams(keepalive.ClientParameters{
			Time:                20 * time.Second,
			Timeout:             10 * time.Second,
			PermitWithoutStream: true,
		}),
	}
}

// NewGRPCServer constructs a tuned gRPC server with standard grpc.health.v1 registered.
func NewGRPCServer(extra ...grpc.ServerOption) (*grpc.Server, *health.Server) {
	opts := append(ServerOptions(), extra...)
	srv := grpc.NewServer(opts...)
	hs := health.NewServer()
	hs.SetServingStatus("", healthpb.HealthCheckResponse_SERVING)
	healthpb.RegisterHealthServer(srv, hs)
	return srv, hs
}

// Listen binds either a Unix domain socket ("unix:///path") or TCP address ("host:port").
func Listen(address string) (net.Listener, error) {
	if path, ok := strings.CutPrefix(address, "unix://"); ok {
		_ = os.Remove(path)
		return net.Listen("unix", path)
	}
	return net.Listen("tcp", address)
}

// DialTarget converts a sandboxd address ("unix:///path" or "host:port") to a
// canonical gRPC target URI.
func DialTarget(address string) string {
	if strings.HasPrefix(address, "unix://") {
		return address
	}
	if strings.Contains(address, "://") {
		return address
	}
	return "passthrough:///" + address
}

// ServeWithShutdown serves srv on lis until ctx is cancelled, then drains
// active RPCs for up to grace before forcing Stop.
func ServeWithShutdown(ctx context.Context, srv *grpc.Server, hs *health.Server, lis net.Listener, grace time.Duration) error {
	if grace <= 0 {
		grace = 5 * time.Second
	}
	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Serve(lis)
	}()

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		if hs != nil {
			hs.SetServingStatus("", healthpb.HealthCheckResponse_NOT_SERVING)
		}
		done := make(chan struct{})
		go func() {
			srv.GracefulStop()
			close(done)
		}()
		select {
		case <-done:
		case <-time.After(grace):
			srv.Stop()
		}
		err := <-errCh
		if addr, ok := lis.Addr().(*net.UnixAddr); ok && addr.Name != "" {
			_ = os.Remove(addr.Name)
		}
		if err != nil && err != grpc.ErrServerStopped {
			return fmt.Errorf("grpc server shutdown: %w", err)
		}
		return nil
	}
}
