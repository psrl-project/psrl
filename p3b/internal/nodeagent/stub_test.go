package nodeagent

import (
	"context"
	"fmt"
	"sync/atomic"

	"psrl.dev/sandboxd/internal/backend"
)

type providerStub struct{}

func (providerStub) Name() string                       { return "stub" }
func (providerStub) Mode() backend.SchedulingMode       { return backend.SchedulingProvider }
func (providerStub) Capabilities() backend.Capabilities { return backend.Capabilities{} }

var stubSandboxIDs atomic.Uint64

func (providerStub) Create(context.Context, string, backend.Spec, string) (backend.Created, error) {
	id := stubSandboxIDs.Add(1)
	return backend.Created{
		Handle: backend.Handle{Backend: "stub", SandboxID: fmt.Sprintf("sb-%d", id)},
	}, nil
}

func (providerStub) Release(context.Context, backend.Handle) error          { return nil }
func (providerStub) Status(context.Context, backend.Handle) (string, error) { return "running", nil }
