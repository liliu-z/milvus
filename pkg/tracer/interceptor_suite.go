// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package tracer

import (
	"context"

	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
)

var filterFunc = func(info *otelgrpc.InterceptorInfo) bool {
	var fullMethod string
	if info.UnaryServerInfo != nil {
		fullMethod = info.UnaryServerInfo.FullMethod
	} else if info.StreamServerInfo != nil {
		fullMethod = info.StreamServerInfo.FullMethod
	}
	if fullMethod == `/milvus.proto.rootcoord.RootCoord/UpdateChannelTimeTick` ||
		fullMethod == `/milvus.proto.rootcoord.RootCoord/AllocTimestamp` {
		return false
	}
	return true
}

// GetInterceptorOpts returns the Option of gRPC open-tracing
func GetInterceptorOpts() []otelgrpc.Option {
	opts := []otelgrpc.Option{
		otelgrpc.WithTracerProvider(otel.GetTracerProvider()),
		otelgrpc.WithInterceptorFilter(filterFunc),
	}
	return opts
}

// UnaryClientInterceptor is otelgrpc.UnaryClientInterceptor without the cost of
// a client span that nothing records: see inUnsampledSpan.
func UnaryClientInterceptor() grpc.UnaryClientInterceptor {
	traced := otelgrpc.UnaryClientInterceptor(GetInterceptorOpts()...)
	propagator := otel.GetTextMapPropagator()
	return func(ctx context.Context, method string, req, reply any, cc *grpc.ClientConn, invoker grpc.UnaryInvoker, opts ...grpc.CallOption) error {
		if inUnsampledSpan(ctx) {
			return invoker(injectTraceContext(ctx, propagator), method, req, reply, cc, opts...)
		}
		return traced(ctx, method, req, reply, cc, invoker, opts...)
	}
}

// StreamClientInterceptor is the streaming counterpart of UnaryClientInterceptor.
func StreamClientInterceptor() grpc.StreamClientInterceptor {
	traced := otelgrpc.StreamClientInterceptor(GetInterceptorOpts()...)
	propagator := otel.GetTextMapPropagator()
	return func(ctx context.Context, desc *grpc.StreamDesc, cc *grpc.ClientConn, method string, streamer grpc.Streamer, opts ...grpc.CallOption) (grpc.ClientStream, error) {
		if inUnsampledSpan(ctx) {
			return streamer(injectTraceContext(ctx, propagator), desc, cc, method, opts...)
		}
		return traced(ctx, desc, cc, method, streamer, opts...)
	}
}

// inUnsampledSpan reports whether ctx belongs to a span this process already
// decided not to sample. The ParentBased sampler never samples a child of such a
// span, so starting one only builds attributes that are thrown away.
//
// Every other parent still needs the sampler: no span at all (a new root), and a
// remote one, which may be synthesized from a client_request_id.
func inUnsampledSpan(ctx context.Context) bool {
	span := trace.SpanFromContext(ctx)
	sc := span.SpanContext()
	return sc.IsValid() && !sc.IsRemote() && !sc.IsSampled() && !span.IsRecording()
}

// injectTraceContext writes the span context and baggage of ctx into its outgoing
// metadata, replacing any earlier value as otelgrpc does. The receiver sees the
// enclosing span as its parent instead of an unrecorded client span.
func injectTraceContext(ctx context.Context, propagator propagation.TextMapPropagator) context.Context {
	md, ok := metadata.FromOutgoingContext(ctx)
	if !ok {
		md = metadata.MD{}
	}
	propagator.Inject(ctx, metadataCarrier(md))
	return metadata.NewOutgoingContext(ctx, md)
}

// metadataCarrier adapts gRPC metadata to propagation.TextMapCarrier.
type metadataCarrier metadata.MD

func (c metadataCarrier) Get(key string) string {
	if values := metadata.MD(c).Get(key); len(values) > 0 {
		return values[0]
	}
	return ""
}

func (c metadataCarrier) Set(key, value string) {
	metadata.MD(c).Set(key, value)
}

func (c metadataCarrier) Keys() []string {
	keys := make([]string, 0, len(c))
	for key := range c {
		keys = append(keys, key)
	}
	return keys
}
