// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package dql

import (
	"context"
	"math/rand"
	"net"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
	"golang.org/x/sys/unix"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	queryreducestream "github.com/milvus-io/milvus/internal/util/queryutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/commonpbutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// pathServer and pathGRPC put the worker RPCs of pathWorkers on gRPC, with one
// in-memory connection per node, to include the cost of each RPC kind.
type pathServer struct {
	viewpb.UnimplementedViewQueryServiceServer
	workers *pathWorkers
	node    qviews.WorkNode
}

func (s *pathServer) SearchOnView(ctx context.Context, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	return s.workers.SearchOnView(ctx, s.node, req)
}

func (s *pathServer) QueryOnView(ctx context.Context, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
	return s.workers.QueryOnView(ctx, s.node, req)
}

func (s *pathServer) SearchOnViewStream(stream viewpb.ViewQueryService_SearchOnViewStreamServer) error {
	initial, err := stream.Recv()
	if err != nil {
		return err
	}
	response, err := s.workers.SearchOnView(stream.Context(), s.node, initial.GetRequest())
	if err != nil {
		return err
	}
	return searchreducestream.SplitSearchResult(response.GetLegacyResults(), int(initial.GetRequest().GetStreamChunkBytes()), func(chunk *internalpb.SearchResults) error {
		return stream.Send(&viewpb.SearchOnViewStreamResponse{Payload: &viewpb.SearchOnViewStreamResponse_Chunk{Chunk: chunk}})
	})
}

func (s *pathServer) QueryOnViewStream(stream viewpb.ViewQueryService_QueryOnViewStreamServer) error {
	initial, err := stream.Recv()
	if err != nil {
		return err
	}
	response, err := s.workers.QueryOnView(stream.Context(), s.node, initial.GetRequest())
	if err != nil {
		return err
	}
	return queryreducestream.SplitRetrieveResult(response.GetLegacyResults(), int(initial.GetRequest().GetStreamChunkBytes()), func(chunk *internalpb.RetrieveResults) error {
		return stream.Send(&viewpb.QueryOnViewStreamResponse{Payload: &viewpb.QueryOnViewStreamResponse_Chunk{Chunk: chunk}})
	})
}

type pathGRPC struct {
	queryclient.ViewQueryServiceClient
	nodes []viewpb.ViewQueryServiceClient
}

func (c *pathGRPC) SearchOnView(ctx context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	return c.nodes[node.(qviews.QueryNode).ID].SearchOnView(ctx, req)
}

func (c *pathGRPC) QueryOnView(ctx context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
	return c.nodes[node.(qviews.QueryNode).ID].QueryOnView(ctx, req)
}

func (c *pathGRPC) SearchOnViewStream(ctx context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (reduce.ReduceStream[*internalpb.SearchResults], error) {
	return reduce.NewSearchGRPCReduceStream(ctx, c.nodes[node.(qviews.QueryNode).ID], req)
}

func (c *pathGRPC) QueryOnViewStream(ctx context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (reduce.ReduceStream[*internalpb.RetrieveResults], error) {
	return reduce.NewQueryGRPCReduceStream(ctx, c.nodes[node.(qviews.QueryNode).ID], req)
}

func newPathGRPC(b *testing.B, workers *pathWorkers) *pathGRPC {
	client := &pathGRPC{}
	for node := int64(0); node < workers.nodes; node++ {
		listener := bufconn.Listen(1 << 20)
		server := grpc.NewServer()
		viewpb.RegisterViewQueryServiceServer(server, &pathServer{workers: workers, node: qviews.NewQueryNode(node)})
		go func() { _ = server.Serve(listener) }()
		conn, err := grpc.NewClient("passthrough:///path", grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithContextDialer(func(context.Context, string) (net.Conn, error) { return listener.Dial() }))
		require.NoError(b, err)
		b.Cleanup(func() { _ = conn.Close(); server.Stop() })
		client.nodes = append(client.nodes, viewpb.NewViewQueryServiceClient(conn))
	}
	return client
}

// BenchmarkSmallResult runs requests over two shards and four nodes, each of
// which returns a full page, with the default configuration. The grpc cases
// include the worker's side of each RPC but no segment execution.
func BenchmarkSmallResult(b *testing.B) {
	paramtable.Init()
	level := mlog.GetLevel()
	mlog.SetLevel(mlog.InfoLevel)
	defer mlog.SetLevel(level)
	schema := mustNewSchemaInfo(pathSchema())
	placeholder := make([]byte, 768*4)
	request := func(rows int64) *internalpb.SearchRequest {
		plan, err := proto.Marshal(&planpb.PlanNode{Node: &planpb.PlanNode_VectorAnns{VectorAnns: &planpb.VectorANNS{
			FieldId: 103, VectorType: planpb.VectorType_FloatVector, PlaceholderTag: "$0",
			QueryInfo: &planpb.QueryInfo{Topk: rows, MetricType: "IP", SearchParams: `{"ef":64}`, RoundDecimal: -1},
		}}})
		require.NoError(b, err)
		return &internalpb.SearchRequest{Nq: 1, Topk: rows, MetricType: "IP", PlaceholderGroup: placeholder, SerializedExprPlan: plan}
	}
	search := func(client queryclient.Client, rows int64) error {
		task := pathSearchTask(context.Background(), schema, client, request(rows), rows, 0)
		return merr.Combine(task.Execute(task.ctx), task.PostExecute(task.ctx))
	}
	hybrid := func(client queryclient.Client, rows int64) error {
		sub := request(rows)
		req := &internalpb.SearchRequest{Nq: 1, IsAdvanced: true}
		for field := int64(0); field < 2; field++ {
			req.SubReqs = append(req.SubReqs, &internalpb.SubSearchRequest{Nq: 1, Topk: rows, MetricType: "IP", FieldId: field, PlaceholderGroup: placeholder, SerializedExprPlan: sub.SerializedExprPlan})
		}
		task := pathSearchTask(context.Background(), schema, client, req, rows, 0)
		return merr.Combine(task.Execute(task.ctx), task.PostExecute(task.ctx))
	}
	query := func(client queryclient.Client, rows int64) error {
		outputs, fieldIDs := []string{"pk", "rank", "price"}, []int64{100, 101, 105, common.TimeStampField}
		task := &QueryTask{
			ctx: context.Background(), schema: schema, viewQueryClient: client, request: &milvuspb.QueryRequest{},
			RetrieveRequest: &internalpb.RetrieveRequest{Base: commonpbutil.NewMsgBase(), Limit: rows, OutputFieldsId: fieldIDs},
			plan:            &planpb.PlanNode{Node: &planpb.PlanNode_Query{Query: &planpb.QueryPlanNode{Limit: rows}}, OutputFieldIds: fieldIDs},
			queryParams:     &queryParams{limit: rows}, userOutputFields: outputs, translatedOutputFields: outputs,
		}
		return merr.Combine(task.Execute(task.ctx), task.PostExecute(task.ctx))
	}
	for _, tc := range []struct {
		name string
		rows int64
		run  func(queryclient.Client, int64) error
	}{{"search_top10", 10, search}, {"search_top1000", 1000, search}, {"hybrid_top10", 10, hybrid}, {"query_limit10", 10, query}} {
		rng := rand.New(rand.NewSource(1))
		workers := &pathWorkers{nodes: 4, searches: make(map[string][]*internalpb.SearchResults), queries: make(map[string]*internalpb.RetrieveResults)}
		for shard, channel := range pathChannels {
			for node := int64(0); node < workers.nodes; node++ {
				ids := make([]int64, tc.rows) // Distinct rows of each worker.
				for i := range ids {
					ids[i] = (int64(i)*workers.nodes+node)*int64(len(pathChannels)) + int64(shard)
				}
				key := pathWorkerKey(channel, node)
				for range 2 {
					result := pathSearchResult(rng, [][]int64{slices.Clone(ids)}, tc.rows, "IP")
					result.ResultData.FieldsData = result.ResultData.FieldsData[:1] // Only the primary key.
					workers.searches[key] = append(workers.searches[key], result)
				}
				workers.queries[key] = pathQueryResult(ids, 1)
			}
		}
		for _, transport := range []string{"local", "grpc"} {
			b.Run(tc.name+"/"+transport, func(b *testing.B) {
				var service queryclient.ViewQueryServiceClient = workers
				if transport == "grpc" {
					service = newPathGRPC(b, workers)
				}
				client := newPathClient(workers, service)
				defer client.Close()
				workers.batch.Store(0)
				workers.streamed.Store(0)
				var before, after unix.Rusage
				require.NoError(b, unix.Getrusage(unix.RUSAGE_SELF, &before))
				b.ReportAllocs()
				b.SetParallelism(4) // Keep the processors busy while requests wait for RPCs.
				b.ResetTimer()
				b.RunParallel(func(pb *testing.PB) {
					for pb.Next() {
						if err := tc.run(client, tc.rows); err != nil {
							b.Error(err)
							return
						}
					}
				})
				b.StopTimer()
				require.NoError(b, unix.Getrusage(unix.RUSAGE_SELF, &after))
				cpu := after.Utime.Nano() + after.Stime.Nano() - before.Utime.Nano() - before.Stime.Nano()
				b.ReportMetric(float64(cpu)/float64(b.N), "cpu-ns/op")
				if transport == "local" { // The server side of gRPC does not count its streams.
					b.ReportMetric(float64(workers.streamed.Load())/float64(b.N), "streams/op")
				}
			})
		}
	}
}
