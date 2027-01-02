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
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	sdk "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/stats"
)

const testMethod = "/milvus.proto.view.ViewQueryService/SearchOnViewStream"

// useProvider installs a tracer provider sampling at ratio, as SetTracerProvider does.
func useProvider(t testing.TB, ratio float64, processor sdk.SpanProcessor) {
	t.Helper()
	tp := sdk.NewTracerProvider(
		sdk.WithSampler(newClientRequestIDSampler(sdk.TraceIDRatioBased(ratio))),
		sdk.WithSpanProcessor(processor),
	)
	prevProvider, prevPropagator := otel.GetTracerProvider(), otel.GetTextMapPropagator()
	otel.SetTracerProvider(tp)
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	t.Cleanup(func() {
		otel.SetTracerProvider(prevProvider)
		otel.SetTextMapPropagator(prevPropagator)
	})
}

func testConn(t testing.TB) *grpc.ClientConn {
	t.Helper()
	cc, err := grpc.NewClient("passthrough:///streamingnode-1", grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = cc.Close() })
	return cc
}

// sentHeaders returns the metadata one unary and one stream call put on the wire.
func sentHeaders(t *testing.T, ctx context.Context, cc *grpc.ClientConn, unary grpc.UnaryClientInterceptor, stream grpc.StreamClientInterceptor) [2]metadata.MD {
	t.Helper()
	var sent [2]metadata.MD
	err := unary(ctx, testMethod, nil, nil, cc, func(ctx context.Context, _ string, _, _ any, _ *grpc.ClientConn, _ ...grpc.CallOption) error {
		sent[0], _ = metadata.FromOutgoingContext(ctx)
		return nil
	})
	require.NoError(t, err)
	_, err = stream(ctx, &grpc.StreamDesc{ServerStreams: true}, cc, testMethod, func(ctx context.Context, _ *grpc.StreamDesc, _ *grpc.ClientConn, _ string, _ ...grpc.CallOption) (grpc.ClientStream, error) {
		sent[1], _ = metadata.FromOutgoingContext(ctx)
		return nil, nil
	})
	require.NoError(t, err)
	return sent
}

func receivedSpanContext(md metadata.MD) trace.SpanContext {
	return trace.SpanContextFromContext(otel.GetTextMapPropagator().Extract(context.Background(), metadataCarrier(md)))
}

// TestClientInterceptorsPropagateLikeOtelgrpc compares the headers sent and the spans
// recorded through the plain otelgrpc interceptors with ours for every kind of parent
// a call can have.
func TestClientInterceptorsPropagateLikeOtelgrpc(t *testing.T) {
	traceID, err := trace.TraceIDFromHex(testClientTraceID)
	require.NoError(t, err)
	spanID, err := trace.SpanIDFromHex(testUpstreamSpan)
	require.NoError(t, err)
	state, err := trace.ParseTraceState("vendor=value")
	require.NoError(t, err)
	parent := func(flags trace.TraceFlags, remote bool) func(context.Context) context.Context {
		sc := trace.NewSpanContext(trace.SpanContextConfig{TraceID: traceID, SpanID: spanID, TraceFlags: flags, TraceState: state, Remote: remote})
		return func(ctx context.Context) context.Context { return trace.ContextWithSpanContext(ctx, sc) }
	}

	for _, test := range []struct {
		name    string
		ratio   float64
		parent  func(context.Context) context.Context
		sampled bool
	}{
		{"no parent, sampled root", 1, nil, true},
		{"no parent, unsampled root", 0, nil, false},
		// The ratio of 1 also covers a sampling config raised while the request runs.
		{"unsampled local parent", 1, parent(0, false), false},
		{"sampled local parent", 0, parent(trace.FlagsSampled, false), true},
		{"unsampled remote parent", 1, parent(0, true), false},
		{"sampled remote parent", 0, parent(trace.FlagsSampled, true), true},
		{"client_request_id parent", 1, func(ctx context.Context) context.Context {
			return clientRequestIDPropagator{}.Extract(ctx, propagation.MapCarrier{clientRequestIDKey: testClientTraceID})
		}, true},
		{"unsampled span started here", 0, func(ctx context.Context) context.Context {
			ctx, _ = otel.Tracer("test").Start(ctx, "Proxy-Search")
			return ctx
		}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			useProvider(t, test.ratio, recorder)
			cc := testConn(t)
			member, err := baggage.NewMember("tenant", "a")
			require.NoError(t, err)
			bag, err := baggage.New(member)
			require.NoError(t, err)
			// A stale traceparent must be replaced, not sent next to the new one.
			ctx := metadata.AppendToOutgoingContext(baggage.ContextWithBaggage(context.Background(), bag),
				"ServerID", "7", "traceparent", "00-"+testUpstreamSpan+testUpstreamSpan+"-"+testUpstreamSpan+"-01")
			if test.parent != nil {
				ctx = test.parent(ctx)
			}
			before := sentHeaders(t, ctx, cc, otelgrpc.UnaryClientInterceptor(GetInterceptorOpts()...), otelgrpc.StreamClientInterceptor(GetInterceptorOpts()...))
			recorded := len(recorder.Started())
			recorder.Reset()
			after := sentHeaders(t, ctx, cc, UnaryClientInterceptor(), StreamClientInterceptor())
			assert.Len(t, recorder.Started(), recorded)
			if test.sampled {
				assert.Equal(t, 2, recorded, "a sampled call still records its client span")
			}

			for i := range before {
				old, got := receivedSpanContext(before[i]), receivedSpanContext(after[i])
				require.True(t, old.IsValid())
				require.True(t, got.IsValid())
				assert.Equal(t, test.sampled, got.IsSampled())
				assert.Equal(t, old.TraceFlags(), got.TraceFlags())
				if parentSC := trace.SpanContextFromContext(ctx); parentSC.IsValid() {
					assert.Equal(t, parentSC.TraceID(), old.TraceID())
					assert.Equal(t, parentSC.TraceID(), got.TraceID())
					// Only an unsampled local parent goes out itself, without a client span.
					assert.Equal(t, !parentSC.IsRemote() && !parentSC.IsSampled(), parentSC.SpanID() == got.SpanID())
				}
				assert.Len(t, after[i].Get("traceparent"), 1)
				// Trace and span IDs are generated per call; everything else must match.
				before[i].Delete("traceparent")
				after[i].Delete("traceparent")
				assert.Equal(t, before[i], after[i])
				assert.Equal(t, []string{"tenant=a"}, after[i].Get("baggage"))
				assert.Equal(t, []string{"7"}, after[i].Get("ServerID"))
			}
		})
	}
}

// TestStatsHandlerSkipsOnlyUnrecordedSpans drives one RPC through the server handler,
// replacing the provider while it runs as a runtime config change does.
func TestStatsHandlerSkipsOnlyUnrecordedSpans(t *testing.T) {
	for _, sampled := range []bool{true, false} {
		flags := "-00"
		if sampled {
			flags = "-01"
		}
		recorder := tracetest.NewSpanRecorder()
		useProvider(t, 0, recorder)
		NotifyTracerProviderUpdated()
		handler := GetDynamicOtelGrpcServerStatsHandler()

		ctx := metadata.NewIncomingContext(context.Background(), metadata.Pairs("traceparent", "00-"+testClientTraceID+"-"+testUpstreamSpan+flags))
		ctx = handler.TagRPC(ctx, &stats.RPCTagInfo{FullMethodName: testMethod})
		sc := trace.SpanContextFromContext(ctx)
		assert.Equal(t, testClientTraceID, sc.TraceID().String(), "logs and downstream calls need the trace ID")
		assert.Equal(t, sampled, sc.IsSampled())
		handler.HandleRPC(ctx, &stats.Begin{})
		handler.HandleRPC(ctx, &stats.InPayload{Length: 1})
		if !sampled {
			var event stats.RPCStats = &stats.InPayload{Length: 1}
			assert.Zero(t, testing.AllocsPerRun(100, func() { handler.HandleRPC(ctx, event) }))
		}

		useProvider(t, 0, tracetest.NewSpanRecorder())
		NotifyTracerProviderUpdated()
		handler.HandleRPC(ctx, &stats.End{Error: errors.New("failed")})

		ended := recorder.Ended()
		if !sampled {
			assert.Empty(t, ended)
			continue
		}
		require.Len(t, ended, 1)
		assert.Equal(t, testUpstreamSpan, ended[0].Parent().SpanID().String())
		assert.Contains(t, ended[0].Attributes(), attribute.Int("rpc.grpc.status_code", 2))
	}
}

func BenchmarkClientInterceptor(b *testing.B) {
	for _, sampled := range []bool{false, true} {
		name, ratio := "unsampled", 0.0
		if sampled {
			name, ratio = "sampled", 1.0
		}
		b.Run(name, func(b *testing.B) {
			useProvider(b, ratio, sdk.NewSimpleSpanProcessor(tracetest.NewNoopExporter()))
			cc := testConn(b)
			ctx := metadata.AppendToOutgoingContext(context.Background(), "mlog-s-module", "proxy", "milvus-query-view-pchannel", "by-dev-rootcoord-dml_0")
			ctx, _ = otel.Tracer("bench").Start(ctx, "Proxy-Search")
			desc := &grpc.StreamDesc{ServerStreams: true}
			streamer := func(context.Context, *grpc.StreamDesc, *grpc.ClientConn, string, ...grpc.CallOption) (grpc.ClientStream, error) {
				return nil, errors.New("stop")
			}
			for _, impl := range []struct {
				name   string
				stream grpc.StreamClientInterceptor
			}{
				{"otelgrpc", otelgrpc.StreamClientInterceptor(GetInterceptorOpts()...)},
				{"milvus", StreamClientInterceptor()},
			} {
				b.Run(impl.name, func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						_, _ = impl.stream(ctx, desc, cc, testMethod, streamer)
					}
				})
			}
		})
	}
}
