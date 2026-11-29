package pbconv

import (
	"context"
	"errors"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	v1 "psrl.dev/sandboxd/api/v1"
	"psrl.dev/sandboxd/internal/backend"
)

// ErrorTrailerKey is the binary gRPC trailing metadata key carrying a serialized
// ErrorDetail message so both Go and Python clients decode rich attribution
// without requiring googleapis-common-protos on the client side.
const ErrorTrailerKey = "x-sandbox-error-bin"

// AttributedError preserves typed error attribution across gRPC hops.
type AttributedError struct {
	GRPC      codes.Code
	Code      string
	Message   string
	Reason    string
	Exit      int
	ExitKnown bool
	Finished  time.Time
	StateErr  string
	Preserved bool
}

func (e *AttributedError) Error() string              { return e.Message }
func (e *AttributedError) WireCode() string           { return e.Code }
func (e *AttributedError) ExitReason() string         { return e.Reason }
func (e *AttributedError) ExitCode() (int, bool)      { return e.Exit, e.ExitKnown }
func (e *AttributedError) FinishedAt() time.Time      { return e.Finished }
func (e *AttributedError) StateError() string         { return e.StateErr }
func (e *AttributedError) SandboxPreserved() bool     { return e.Preserved }
func (e *AttributedError) GRPCStatus() *status.Status { return status.New(e.GRPC, e.Message) }

// DetailFromError derives the gRPC status code and structured ErrorDetail for err.
func DetailFromError(err error) (codes.Code, *v1.ErrorDetail) {
	if err == nil {
		return codes.OK, nil
	}
	grpcCode := status.Code(err)
	wireCode := wireCodeOf(err)
	if wireCode == "" {
		switch {
		case errors.Is(err, backend.ErrPathNotFound):
			wireCode = "path_not_found"
			grpcCode = codes.NotFound
		case errors.Is(err, backend.ErrSessionLost):
			wireCode = "session_lost"
			grpcCode = codes.NotFound
		case errors.Is(err, context.DeadlineExceeded) || grpcCode == codes.DeadlineExceeded:
			wireCode = "command_timeout"
			grpcCode = codes.DeadlineExceeded
		default:
			wireCode = grpcCodeToWire(grpcCode)
		}
	}
	if grpcCode == codes.Unknown {
		grpcCode = wireToGRPCCode(wireCode)
	}
	detail := &v1.ErrorDetail{
		Code:             wireCode,
		ExitReason:       exitReasonOf(err),
		StateError:       stateErrorOf(err),
		SandboxPreserved: wireCode == "command_timeout" || sandboxPreservedOf(err),
	}
	if ec, ok := exitCodeOf(err); ok {
		v := int32(ec)
		detail.ExitCode = &v
	}
	if fin := finishedAtOf(err); !fin.IsZero() {
		detail.FinishedAt = fin.UTC().Format(time.RFC3339Nano)
	}
	return grpcCode, detail
}

// ToGRPCError attaches structured ErrorDetail to both the gRPC status details
// and the trailing metadata of ctx so Go and Python callers preserve attribution.
func ToGRPCError(ctx context.Context, err error) error {
	if err == nil {
		return nil
	}
	grpcCode, detail := DetailFromError(err)
	msg := err.Error()
	if st, ok := status.FromError(err); ok && st.Message() != "" {
		msg = st.Message()
	}
	if ctx != nil && detail != nil {
		if raw, merr := proto.Marshal(detail); merr == nil {
			_ = grpc.SetTrailer(ctx, metadata.Pairs(ErrorTrailerKey, string(raw)))
		}
	}
	st := status.New(grpcCode, msg)
	if detail != nil {
		if detailed, derr := st.WithDetails(detail); derr == nil {
			return detailed.Err()
		}
	}
	return st.Err()
}

// FromGRPCError reconstructs an AttributedError when a gRPC error carries ErrorDetail.
func FromGRPCError(err error) error {
	if err == nil {
		return nil
	}
	st, ok := status.FromError(err)
	if !ok {
		return err
	}
	for _, d := range st.Details() {
		if detail, ok := d.(*v1.ErrorDetail); ok {
			out := &AttributedError{
				GRPC:      st.Code(),
				Code:      detail.GetCode(),
				Message:   st.Message(),
				Reason:    detail.GetExitReason(),
				StateErr:  detail.GetStateError(),
				Preserved: detail.GetSandboxPreserved(),
			}
			if detail.ExitCode != nil {
				out.Exit = int(*detail.ExitCode)
				out.ExitKnown = true
			}
			if detail.GetFinishedAt() != "" {
				if parsed, perr := time.Parse(time.RFC3339Nano, detail.GetFinishedAt()); perr == nil {
					out.Finished = parsed
				}
			}
			return out
		}
	}
	return err
}

func grpcCodeToWire(c codes.Code) string {
	switch c {
	case codes.ResourceExhausted:
		return "capacity_timeout"
	case codes.FailedPrecondition:
		return "cannot_admit"
	case codes.Unimplemented:
		return "capability_unsupported"
	case codes.InvalidArgument:
		return "invalid_argument"
	case codes.NotFound:
		return "session_lost"
	case codes.DeadlineExceeded:
		return "command_timeout"
	case codes.Unavailable:
		return "transport"
	default:
		return "internal"
	}
}

func wireToGRPCCode(w string) codes.Code {
	switch w {
	case "capacity_timeout":
		return codes.ResourceExhausted
	case "cannot_admit":
		return codes.FailedPrecondition
	case "capability_unsupported":
		return codes.Unimplemented
	case "invalid_argument":
		return codes.InvalidArgument
	case "session_lost", "path_not_found":
		return codes.NotFound
	case "command_timeout":
		return codes.DeadlineExceeded
	case "transport":
		return codes.Unavailable
	default:
		return codes.Internal
	}
}

func wireCodeOf(err error) string {
	var coded interface{ WireCode() string }
	if errors.As(err, &coded) {
		return coded.WireCode()
	}
	return ""
}

func exitReasonOf(err error) string {
	var attributed interface{ ExitReason() string }
	if errors.As(err, &attributed) {
		return attributed.ExitReason()
	}
	return ""
}

func exitCodeOf(err error) (int, bool) {
	var attributed interface{ ExitCode() (int, bool) }
	if errors.As(err, &attributed) {
		return attributed.ExitCode()
	}
	return 0, false
}

func finishedAtOf(err error) time.Time {
	var attributed interface{ FinishedAt() time.Time }
	if errors.As(err, &attributed) {
		return attributed.FinishedAt()
	}
	return time.Time{}
}

func stateErrorOf(err error) string {
	var attributed interface{ StateError() string }
	if errors.As(err, &attributed) {
		return attributed.StateError()
	}
	return ""
}

func sandboxPreservedOf(err error) bool {
	var attributed interface{ SandboxPreserved() bool }
	if errors.As(err, &attributed) {
		return attributed.SandboxPreserved()
	}
	return false
}
