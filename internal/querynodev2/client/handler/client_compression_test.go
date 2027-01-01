package handler

import (
	"context"
	"net"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/stats"

	_ "github.com/milvus-io/milvus/internal/util/grpcclient" // registers the compressors
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/resolver"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

type unusedResolverBuilder struct{ resolver.Builder }

func (unusedResolverBuilder) Scheme() string { return "unused" }

type searchOnViewServer struct {
	viewpb.UnimplementedViewQueryServiceServer
}

func (searchOnViewServer) SearchOnView(context.Context, *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	return &viewpb.SearchOnViewResponse{}, nil
}

// encodingRecorder records the encoding of the messages an endpoint receives.
type encodingRecorder struct {
	mu       sync.Mutex
	received []string
}

func (*encodingRecorder) TagRPC(ctx context.Context, _ *stats.RPCTagInfo) context.Context { return ctx }
func (*encodingRecorder) TagConn(ctx context.Context, _ *stats.ConnTagInfo) context.Context {
	return ctx
}
func (*encodingRecorder) HandleConn(context.Context, stats.ConnStats) {}
func (r *encodingRecorder) HandleRPC(_ context.Context, s stats.RPCStats) {
	if header, ok := s.(*stats.InHeader); ok {
		r.mu.Lock()
		defer r.mu.Unlock()
		r.received = append(r.received, header.Compression)
	}
}

func (r *encodingRecorder) get() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.received...)
}

func TestQueryConnectionFollowsConfiguredCompression(t *testing.T) {
	paramtable.Init()
	params := paramtable.Get()
	cfg := &params.QueryNodeGrpcClientCfg

	for _, tc := range []struct {
		enabled   bool
		algorithm string
		expected  string
	}{
		{true, "s2", "s2"},
		{true, "snappy", "snappy"},
		{true, "zstd", "zstd"},
		{true, "unknown", "zstd"},
		{false, "s2", ""},
	} {
		t.Run(strconv.FormatBool(tc.enabled)+"/"+tc.algorithm, func(t *testing.T) {
			t.Cleanup(func() {
				params.Reset(cfg.CompressionEnabled.Key)
				params.Reset(cfg.CompressionAlgorithm.Key)
			})
			require.NoError(t, params.Save(cfg.CompressionEnabled.Key, strconv.FormatBool(tc.enabled)))
			require.NoError(t, params.Save(cfg.CompressionAlgorithm.Key, tc.algorithm))

			requests, responses := &encodingRecorder{}, &encodingRecorder{}
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			server := grpc.NewServer(grpc.StatsHandler(requests))
			viewpb.RegisterViewQueryServiceServer(server, searchOnViewServer{})
			go server.Serve(listener)
			t.Cleanup(server.Stop)

			// Keep the production options, except for the service discovery that
			// needs a session registry.
			options := append(getDialOptions(unusedResolverBuilder{}),
				grpc.WithDefaultServiceConfig("{}"), grpc.WithStatsHandler(responses))
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			conn, err := grpc.DialContext(ctx, "passthrough:///"+listener.Addr().String(), options...)
			require.NoError(t, err)
			defer conn.Close()

			_, err = viewpb.NewViewQueryServiceClient(conn).SearchOnView(ctx, &viewpb.SearchOnViewRequest{})
			require.NoError(t, err)
			require.Equal(t, []string{tc.expected}, requests.get())
			// The server answers with the encoding of the request.
			require.Equal(t, []string{tc.expected}, responses.get())
		})
	}
}
