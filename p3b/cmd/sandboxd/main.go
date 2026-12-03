// Command sandboxd runs the two-plane gRPC sandbox service (combined, control, or node role).
package main

import (
	"context"
	"flag"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"psrl.dev/sandboxd/internal/daemon"
)

func main() {
	configPath := flag.String("config", "", "path to deployment JSON config")
	checkOnly := flag.Bool("preflight", false, "validate config and backends, then exit")
	flag.Parse()

	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo}))
	if *checkOnly {
		if err := daemon.Preflight(*configPath, log); err != nil {
			log.Error("preflight failed", "error", err)
			os.Exit(1)
		}
		return
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if err := daemon.Run(ctx, *configPath, log); err != nil {
		log.Error("sandboxd exited", "error", err)
		os.Exit(1)
	}
}
