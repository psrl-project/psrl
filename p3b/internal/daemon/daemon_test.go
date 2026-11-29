package daemon

import (
	"log/slog"
	"path/filepath"
	"testing"
)

func TestControlPreflightNeedsNoLocalDaemon(t *testing.T) {
	if err := Preflight(filepath.Join("..", "..", "example_control.json"), slog.Default()); err != nil {
		t.Fatalf("control preflight failed: %v", err)
	}
}
