package handler

import (
	"context"
	"time"

	clientv3 "go.etcd.io/etcd/client/v3"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"google.golang.org/grpc"

	"github.com/milvus-io/milvus/internal/json"
	"github.com/milvus-io/milvus/internal/util/sessionutil"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/balancer/picker"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/discoverer"
	streamingserviceinterceptor "github.com/milvus-io/milvus/internal/util/streamingutil/service/interceptor"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/lazygrpc"
	"github.com/milvus-io/milvus/internal/util/streamingutil/service/resolver"
	"github.com/milvus-io/milvus/pkg/v3/tracer"
	"github.com/milvus-io/milvus/pkg/v3/util/interceptor"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type Client interface {
	QueryViewClient() QueryViewClient
	Close()
}

func NewClient(etcdCli *clientv3.Client) Client {
	role := sessionutil.GetSessionPrefixByRole(typeutil.QueryNodeRole)
	rb := resolver.NewSessionBuilder(etcdCli, discoverer.OptSDPrefix(role), discoverer.OptSDVersionRange(">=2.6.0-dev"))
	dialTimeout := paramtable.Get().QueryNodeGrpcClientCfg.DialTimeout.GetAsDuration(time.Millisecond)
	dialOptions := getDialOptions(rb)
	conn := lazygrpc.NewConn(func(ctx context.Context) (*grpc.ClientConn, error) {
		ctx, cancel := context.WithTimeout(ctx, dialTimeout)
		defer cancel()
		return grpc.DialContext(
			ctx,
			resolver.SessionResolverScheme+":///"+typeutil.QueryNodeRole,
			dialOptions...,
		)
	})
	client := &clientImpl{
		lifetime:       typeutil.NewLifetime(),
		rb:             rb,
		sessionChanges: newSessionChanges(rb.Resolver()),
	}
	client.queryViewClient = newQueryViewClient(client, conn)
	return client
}

func getDialOptions(rb resolver.Builder) []grpc.DialOption {
	cfg := &paramtable.Get().QueryNodeGrpcClientCfg
	tlsCfg := &paramtable.Get().InternalTLSCfg
	defaultServiceConfig := map[string]interface{}{
		"loadBalancingConfig": []map[string]interface{}{
			{picker.ServerIDPickerBalancerName: map[string]interface{}{}},
		},
		"methodConfig": []map[string]interface{}{
			{
				"name": []map[string]string{
					{"service": "milvus.proto.view.ViewQueryService"},
				},
				"waitForReady": false,
			},
		},
	}
	defaultServiceConfigJSON, err := json.Marshal(defaultServiceConfig)
	if err != nil {
		panic(err)
	}
	creds, err := tlsCfg.GetClientCreds(context.Background())
	if err != nil {
		panic(err)
	}
	dialOptions := cfg.GetDialOptionsFromConfig()
	if cfg.CompressionEnabled.GetAsBool() {
		// Override the pinned zstd with the configured algorithm, as
		// grpcclient.ClientBase does. This connection only carries
		// ViewQueryService, and every version that serves it registers all the
		// algorithms the config accepts, so no peer rejects the encoding during
		// a rolling upgrade: an older one does not know the service at all.
		dialOptions = append(dialOptions, grpc.WithDefaultCallOptions(
			grpc.UseCompressor(cfg.CompressionAlgorithm.GetValue()),
		))
	}
	dialOptions = append(dialOptions,
		grpc.WithBlock(),
		grpc.WithDisableRetry(),
		grpc.WithResolvers(rb),
		grpc.WithTransportCredentials(creds),
		grpc.WithChainUnaryInterceptor(
			otelgrpc.UnaryClientInterceptor(tracer.GetInterceptorOpts()...),
			interceptor.ClusterInjectionUnaryClientInterceptor(),
			streamingserviceinterceptor.NewServiceUnaryClientInterceptor(typeutil.QueryNodeRole),
		),
		grpc.WithChainStreamInterceptor(
			otelgrpc.StreamClientInterceptor(tracer.GetInterceptorOpts()...),
			interceptor.ClusterInjectionStreamClientInterceptor(),
			streamingserviceinterceptor.NewServiceStreamClientInterceptor(typeutil.QueryNodeRole),
		),
		grpc.WithReturnConnectionError(),
		grpc.WithDefaultServiceConfig(string(defaultServiceConfigJSON)),
	)
	return dialOptions
}
