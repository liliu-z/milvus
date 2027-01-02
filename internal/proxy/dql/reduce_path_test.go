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
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	queryreducestream "github.com/milvus-io/milvus/internal/util/queryutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/commonpbutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func pathParams(kvs ...any) (params []*commonpb.KeyValuePair) {
	for i := 0; i < len(kvs); i += 2 {
		params = append(params, &commonpb.KeyValuePair{Key: kvs[i].(string), Value: strconv.Itoa(kvs[i+1].(int))})
	}
	return params
}

// TestFixedFieldBytes compares the width with the payload size of one value.
func TestFixedFieldBytes(t *testing.T) {
	scalar := func(data *schemapb.ScalarField) *schemapb.FieldData {
		return &schemapb.FieldData{Field: &schemapb.FieldData_Scalars{Scalars: data}}
	}
	small := scalar(&schemapb.ScalarField{Data: &schemapb.ScalarField_IntData{IntData: &schemapb.IntArray{Data: []int32{math.MinInt32}}}})
	vector := func(data *schemapb.VectorField) *schemapb.FieldData {
		data.Dim = 16
		return &schemapb.FieldData{Field: &schemapb.FieldData_Vectors{Vectors: data}}
	}
	for dataType, value := range map[schemapb.DataType]*schemapb.FieldData{
		schemapb.DataType_Int8:           small,
		schemapb.DataType_Int16:          small,
		schemapb.DataType_Int32:          small,
		schemapb.DataType_Int64:          scalar(&schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: []int64{math.MinInt64}}}}),
		schemapb.DataType_Float:          scalar(&schemapb.ScalarField{Data: &schemapb.ScalarField_FloatData{FloatData: &schemapb.FloatArray{Data: []float32{1}}}}),
		schemapb.DataType_Double:         scalar(&schemapb.ScalarField{Data: &schemapb.ScalarField_DoubleData{DoubleData: &schemapb.DoubleArray{Data: []float64{1}}}}),
		schemapb.DataType_Timestamptz:    scalar(&schemapb.ScalarField{Data: &schemapb.ScalarField_TimestamptzData{TimestamptzData: &schemapb.TimestamptzArray{Data: []int64{1}}}}),
		schemapb.DataType_FloatVector:    vector(&schemapb.VectorField{Data: &schemapb.VectorField_FloatVector{FloatVector: &schemapb.FloatArray{Data: make([]float32, 16)}}}),
		schemapb.DataType_BinaryVector:   vector(&schemapb.VectorField{Data: &schemapb.VectorField_BinaryVector{BinaryVector: make([]byte, 2)}}),
		schemapb.DataType_Float16Vector:  vector(&schemapb.VectorField{Data: &schemapb.VectorField_Float16Vector{Float16Vector: make([]byte, 32)}}),
		schemapb.DataType_BFloat16Vector: vector(&schemapb.VectorField{Data: &schemapb.VectorField_Bfloat16Vector{Bfloat16Vector: make([]byte, 32)}}),
		schemapb.DataType_Int8Vector:     vector(&schemapb.VectorField{Data: &schemapb.VectorField_Int8Vector{Int8Vector: make([]byte, 16)}}),
	} {
		value = proto.CloneOf(value)
		value.Type = dataType
		field := &schemapb.FieldSchema{DataType: dataType, TypeParams: pathParams(common.DimKey, 16)}
		require.Equal(t, typeutil.CalcFieldDataPayloadSize(value), fixedFieldBytes(field), dataType)
		field.Nullable = true
		require.Equal(t, typeutil.CalcFieldDataPayloadSize(value)+1, fixedFieldBytes(field), dataType)
	}
	require.Positive(t, fixedFieldBytes(&schemapb.FieldSchema{DataType: schemapb.DataType_Bool}))

	require.Zero(t, fixedFieldBytes(nil))
	require.Zero(t, fixedFieldBytes(&schemapb.FieldSchema{DataType: schemapb.DataType_FloatVector}), "no dimension")
	for _, dataType := range []schemapb.DataType{
		schemapb.DataType_VarChar, schemapb.DataType_Array, schemapb.DataType_JSON, schemapb.DataType_Geometry, schemapb.DataType_Text,
		schemapb.DataType_SparseFloatVector, schemapb.DataType_ArrayOfVector,
	} {
		require.Zero(t, fixedFieldBytes(&schemapb.FieldSchema{
			DataType: dataType, ElementType: schemapb.DataType_Int64,
			TypeParams: pathParams(common.DimKey, 16, common.MaxLengthKey, 1, common.MaxCapacityKey, 1),
		}), dataType)
	}
}

func TestFitsOneChunk(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "varchar", DataType: schemapb.DataType_VarChar, TypeParams: pathParams(common.MaxLengthKey, 65535)},
			{FieldID: 102, Name: "vector", DataType: schemapb.DataType_FloatVector, TypeParams: pathParams(common.DimKey, 768)},
			{FieldID: 103, Name: "$meta", DataType: schemapb.DataType_JSON, IsDynamic: true},
		},
		StructArrayFields: []*schemapb.StructArrayFieldSchema{{FieldID: 105, Name: "chunks", Fields: []*schemapb.FieldSchema{
			{FieldID: 106, Name: "chunks[page]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float, TypeParams: pathParams(common.MaxCapacityKey, 100)},
		}}},
	}
	const chunk = 256 * 1024
	for _, tc := range []struct {
		name   string
		fields []int64
		rows   int64
		want   bool
	}{
		{"primary key only", []int64{100}, chunk / 48, true},
		{"primary key beyond a chunk", []int64{100}, chunk/48 + 1, false},
		{"vectors", []int64{100, 102}, 84, true},
		{"more vectors", []int64{100, 102}, 85, false},
		{"repeated field", []int64{100, 102, 102, 102}, 84, true},
		{"VARCHAR", []int64{100, 101}, 1, false},
		{"dynamic field", []int64{100, 103}, 1, false},
		{"struct sub-field", []int64{100, 106}, 1, false},
		{"unknown field", []int64{100, 104}, 1, false},
		{"system field", []int64{100, common.TimeStampField}, 10, true},
		{"unlimited", []int64{100}, typeutil.Unlimited, false},
		{"unknown rows", []int64{100}, 0, false},
		{"more rows than bytes", []int64{100}, math.MaxInt64, false},
	} {
		require.Equal(t, tc.want, fitsOneChunk(schema, tc.fields, tc.rows, chunk), tc.name)
	}

	savePathQuota(t, 480)
	require.True(t, fitsOneChunk(schema, []int64{100}, 10, chunk))
	require.False(t, fitsOneChunk(schema, []int64{100}, 11, chunk), "the output quota may reject it")

	external := proto.CloneOf(schema)
	external.Fields[1].ExternalField = "source"
	require.False(t, fitsOneChunk(external, []int64{100}, 1, chunk))
}

func TestResultFitsOneChunk(t *testing.T) {
	schema := mustNewSchemaInfo(pathSchema())
	varcharKey := pathSchema()
	varcharKey.Fields[0].DataType, varcharKey.Fields[0].TypeParams = schemapb.DataType_VarChar, pathParams(common.MaxLengthKey, 8)
	const key, price = 8 + rowOverheadBytes, 8 + 1
	search := func(edit func(*SearchTask)) bool {
		task := &SearchTask{schema: schema, SearchRequest: &internalpb.SearchRequest{Nq: 2, Topk: 10, GroupByFieldId: -1, GroupSize: 1, OutputFieldsId: []int64{105}}}
		edit(task)
		return task.resultFitsOneChunk(2 * 10 * (key + price))
	}
	subs := func(n int) []*internalpb.SubSearchRequest {
		return slices.Repeat([]*internalpb.SubSearchRequest{{Nq: 1, Topk: 10, GroupSize: 1}}, n)
	}
	require.True(t, search(func(*SearchTask) {}))
	require.False(t, search(func(task *SearchTask) { task.Nq++ }))
	require.False(t, search(func(task *SearchTask) { task.Topk++ }))
	require.False(t, search(func(task *SearchTask) { task.OutputFieldsId = append(task.OutputFieldsId, 101) }))
	require.False(t, search(func(task *SearchTask) { task.OutputFieldsId = []int64{102} }))
	require.True(t, search(func(task *SearchTask) { task.OutputFieldsId, task.needRequery = []int64{101, 102}, true }))
	require.False(t, search(func(task *SearchTask) { task.schema, task.needRequery = mustNewSchemaInfo(varcharKey), true }))
	require.False(t, search(func(task *SearchTask) { task.rerankMeta = &funcScoreRerankMeta{inputFieldIDs: []int64{101}} }))
	require.True(t, search(func(task *SearchTask) { task.IsAdvanced, task.SubReqs = true, subs(2) }))
	require.False(t, search(func(task *SearchTask) { task.IsAdvanced, task.SubReqs = true, subs(3) }), "one worker returns all sub-results together")
	require.False(t, search(func(task *SearchTask) {
		task.IsAdvanced, task.SubReqs = true, subs(2)
		task.SubReqs[0].SerializedExprPlan = make([]byte, 600) // A Chunk for both sub-searches.
	}), "one worker receives all sub-searches together")
	for _, hybrid := range []bool{false, true} {
		require.False(t, search(func(task *SearchTask) {
			task.Nq, task.GroupByFieldId, task.IsAdvanced, task.SubReqs = 1, 101, hybrid, subs(1)
		}))
		require.False(t, search(func(task *SearchTask) {
			task.Nq, task.GroupByFieldIds, task.IsAdvanced, task.SubReqs = 1, []int64{101}, hybrid, subs(1)
		}))
	}

	query := func(expr string, output string, params queryParams, edit func(*QueryTask)) bool {
		task := pathQueryTask(t, schema, nil, expr, params, output)
		edit(task)
		return task.resultFitsOneChunk(10 * (key + price))
	}
	same := func(*QueryTask) {}
	page := func(limit int64) queryParams { return queryParams{limit: limit} }
	require.True(t, query("pk > 0", "price", page(10), same))
	require.False(t, query("pk > 0", "price", page(11), same))
	require.False(t, query("pk > 0", "label", page(1), same))
	require.False(t, query("pk > 0", "price", page(typeutil.Unlimited), same))
	require.True(t, query("pk in [1,2,3,4,5,6,7,8,9,10]", "price", page(typeutil.Unlimited), same))
	require.False(t, query("pk in [1,2,3,4,5,6,7,8,9,10,11]", "price", page(typeutil.Unlimited), same))
	require.False(t, query("rank in [1,2]", "price", page(typeutil.Unlimited), same))
	require.True(t, query("pk > 0", "price", queryParams{limit: 10, orderByFields: []string{"price"}}, same))
	require.False(t, query("pk > 0", "price", queryParams{limit: 10, orderByFields: []string{"rank"}}, same))
	require.False(t, query("pk > 0", "price", queryParams{limit: 1, orderByFields: []string{"label"}}, same))
	require.True(t, query("pk > 0", "price", queryParams{limit: 10, reduceType: reduce.IReduceInOrder}, same))
	require.False(t, query("pk > 0", "price", queryParams{limit: 1, reduceType: reduce.IReduceInOrderForBest}, same))
	require.True(t, query("pk > 0", "count(*)", page(typeutil.Unlimited), func(task *QueryTask) { task.schema = mustNewSchemaInfo(varcharKey) }))
	require.True(t, query("pk > 0", "max(price)", page(typeutil.Unlimited), same))
	require.False(t, query("pk > 0", "max(label)", page(typeutil.Unlimited), same))
	require.False(t, query("pk > 0", "count(*)", queryParams{limit: 1, groupByFields: []string{"rank"}}, same))
	require.False(t, query("pk > 0", "price", page(1), func(task *QueryTask) { task.request.FunctionChains = []*schemapb.FunctionChain{{}} }), "computed columns have no limit")
	require.False(t, query("pk > 0", "price", page(1), func(task *QueryTask) {
		task.plan.GetQuery().Predicates = &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{}}}
	}), "the limit counts elements, and each row lists its matches")
	require.False(t, query("pk > 0", "price", page(1), func(task *QueryTask) { task.plan = nil }))
}

func pathSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "rank", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "label", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: pathParams(common.MaxLengthKey, 64)},
		{FieldID: 103, Name: "body", DataType: schemapb.DataType_VarChar, TypeParams: pathParams(common.MaxLengthKey, 2048)},
		{
			FieldID: 104, Name: "tags", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar, Nullable: true,
			TypeParams: pathParams(common.MaxLengthKey, 32, common.MaxCapacityKey, 8),
		},
		{FieldID: 105, Name: "price", DataType: schemapb.DataType_Double, Nullable: true},
	}}
}

// pathWorkers serves complete worker results over either worker RPC, the way
// viewquery does: batch returns the result, a stream splits that same result.
type pathWorkers struct {
	queryclient.QueryPlanClient
	queryclient.ViewQueryServiceClient
	nodes           int64
	searches        map[string][]*internalpb.SearchResults // by vchannel, node and sub-search field
	queries         map[string]*internalpb.RetrieveResults // by vchannel and node
	batch, streamed atomic.Int32

	failure  error // of the first failures worker RPCs of the first shard
	failures int32
	attempts atomic.Int32 // worker RPCs of the first shard
}

func (w *pathWorkers) fail(vchannel string) error {
	if vchannel == pathChannels[0] && w.attempts.Add(1) <= w.failures {
		return w.failure
	}
	return nil
}

var pathChannels = []string{"path-dml_0_1v0", "path-dml_1_1v1"}

// newPathClient uses the default replica selection of the Proxy.
func newPathClient(workers *pathWorkers, service queryclient.ViewQueryServiceClient) queryclient.Client {
	return queryclient.NewLegacyViewQueryClient(queryclient.ViewQueryClientConfig{
		ReplicaSelection: func() queryclient.ReplicaSelectionConfig {
			return queryclient.ReplicaSelectionConfig{LatencyWeighted: true, HedgeEnabled: true, HedgeMinDelay: 200 * time.Millisecond}
		},
	}, workers, service, workers)
}

func (*pathWorkers) ResolveVChannels(context.Context, int64) ([]string, error) {
	return pathChannels, nil
}

type pathSubscription struct{ qviews.ReplicaSnapshot }

func (s pathSubscription) Snapshot() qviews.ReplicaSnapshot { return s.ReplicaSnapshot }
func (pathSubscription) Close() error                       { return nil }

func (*pathWorkers) SubscribeReplicas(_ string, handler wal.ReplicaWatchHandler) (wal.ReplicaWatchSubscription, error) {
	sub := pathSubscription{qviews.ReplicaSnapshot{Valid: true, Replicas: []qviews.Replica{{ReplicaID: 1}}}}
	handler(sub.Snapshot())
	return sub, nil
}

func (w *pathWorkers) GetQueryPlan(_ context.Context, shard qviews.ShardID, req *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
	ts := uint64(100 + slices.Index(pathChannels, shard.VChannel))
	plan := &viewpb.QueryPlan{
		ShardId: shard.IntoProto(), Version: &viewpb.QueryViewVersion{QueryVersion: 1},
		Mvcc: &viewpb.QueryPlanMVCC{GrowingTimetick: ts, TransformingTimetick: ts},
	}
	if search := req.GetLegacySearchRequest(); search != nil {
		plan.Request = &viewpb.QueryPlan_LegacySearchRequest{LegacySearchRequest: proto.CloneOf(search)}
	} else {
		plan.Request = &viewpb.QueryPlan_LegacyRetrieveRequest{LegacyRetrieveRequest: proto.CloneOf(req.GetLegacyRetrieveRequest())}
	}
	for node := int64(0); node < w.nodes; node++ {
		plan.WorkNodes = append(plan.WorkNodes, &viewpb.QueryPlanWorkNode{Node: &viewpb.QueryPlanWorkNode_QueryNode{QueryNode: &viewpb.QueryWorkNode{NodeId: node}}})
	}
	return &viewpb.GetQueryPlanResponse{Primary: &viewpb.PlannedQuery{Plan: plan}}, nil
}

func pathWorkerKey(vchannel string, node int64) string { return fmt.Sprintf("%s/%d", vchannel, node) }

func (w *pathWorkers) SearchOnView(_ context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	w.batch.Add(1)
	if err := w.fail(req.GetShardId().GetVchannel()); err != nil {
		return nil, err
	}
	results := w.searches[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	if !req.GetLegacyReq().GetIsAdvanced() {
		return &viewpb.SearchOnViewResponse{LegacyResults: proto.CloneOf(results[0])}, nil
	}
	hybrid := proto.CloneOf(results[0])
	hybrid.ResultData, hybrid.IsAdvanced = nil, true
	for i, result := range results {
		hybrid.SubResults = append(hybrid.SubResults, &internalpb.SubSearchResults{
			ReqIndex: int64(i), MetricType: result.GetMetricType(), NumQueries: result.GetNumQueries(), TopK: result.GetTopK(),
			ResultData: proto.CloneOf(result.GetResultData()),
		})
	}
	return &viewpb.SearchOnViewResponse{LegacyResults: hybrid}, nil
}

func (w *pathWorkers) SearchOnViewStream(_ context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (reduce.ReduceStream[*internalpb.SearchResults], error) {
	w.streamed.Add(1)
	stream := &fakeLegacySearchStream{}
	if err := w.fail(req.GetShardId().GetVchannel()); err != nil {
		stream.recv = []fakeLegacySearchRecv{{err: err}}
		return stream, nil
	}
	result := w.searches[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)][req.GetLegacyReq().GetFieldId()]
	err := searchreducestream.SplitSearchResult(proto.CloneOf(result), int(req.GetStreamChunkBytes()), func(chunk *internalpb.SearchResults) error {
		stream.recv = append(stream.recv, fakeLegacySearchRecv{chunk: proto.CloneOf(chunk)})
		return nil
	})
	return stream, err
}

func (w *pathWorkers) QueryOnView(_ context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
	w.batch.Add(1)
	if err := w.fail(req.GetShardId().GetVchannel()); err != nil {
		return nil, err
	}
	result := w.queries[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	return &viewpb.QueryOnViewResponse{LegacyResults: proto.CloneOf(result)}, nil
}

func (w *pathWorkers) QueryOnViewStream(_ context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (reduce.ReduceStream[*internalpb.RetrieveResults], error) {
	w.streamed.Add(1)
	stream := &fakeLegacyQueryStream{}
	if err := w.fail(req.GetShardId().GetVchannel()); err != nil {
		stream.recv = []fakeLegacyQueryRecv{{err: err}}
		return stream, nil
	}
	result := w.queries[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	err := queryreducestream.SplitRetrieveResult(proto.CloneOf(result), int(req.GetStreamChunkBytes()), func(chunk *internalpb.RetrieveResults) error {
		stream.recv = append(stream.recv, fakeLegacyQueryRecv{chunk: proto.CloneOf(chunk)})
		return nil
	})
	return stream, err
}

// pathRows returns distinct primary keys of one shard. Workers of a shard draw
// from the same small range, so they often return versions of the same row.
func pathRows(rng *rand.Rand, shard int, limit int64) []int64 {
	if rng.Intn(4) == 0 {
		return nil
	}
	rows := rng.Perm(40)[:1+rng.Intn(int(limit))]
	ids := make([]int64, len(rows))
	for i, row := range rows {
		ids[i] = int64(row*len(pathChannels) + shard)
	}
	return ids
}

// pathFields returns the fixed-width columns.
func pathFields(ids []int64) []*schemapb.FieldData {
	rank, price := &schemapb.LongArray{}, &schemapb.DoubleArray{}
	var valid []bool
	for _, id := range ids {
		rank.Data = append(rank.Data, id%7)
		valid = append(valid, id%5 != 0)
		price.Data = append(price.Data, float64(id%5))
	}
	long := func(field int64, data *schemapb.LongArray) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: data}}}}
	}
	return []*schemapb.FieldData{long(100, &schemapb.LongArray{Data: slices.Clone(ids)}), long(101, rank), {
		FieldId: 105, Type: schemapb.DataType_Double, ValidData: valid,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_DoubleData{DoubleData: price}}},
	}}
}

// pathWideFields returns the variable-width columns.
func pathWideFields(ids []int64) []*schemapb.FieldData {
	label, body, tags := &schemapb.StringArray{}, &schemapb.StringArray{}, &schemapb.ArrayArray{ElementType: schemapb.DataType_VarChar}
	var labelValid, valid []bool
	for _, id := range ids {
		labelValid = append(labelValid, id%5 != 0)
		label.Data = append(label.Data, strings.Repeat("l", int(id%5)))
		body.Data = append(body.Data, strings.Repeat(string(rune('a'+id%26)), int(id%5)*512))
		row := &schemapb.StringArray{}
		if id%3 != 0 {
			row.Data = slices.Repeat([]string{fmt.Sprintf("tag-%d", id)}, int(id%9))
		}
		valid = append(valid, id%3 != 0)
		tags.Data = append(tags.Data, &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: row}})
	}
	return []*schemapb.FieldData{{
		FieldId: 102, Type: schemapb.DataType_VarChar, ValidData: labelValid,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: label}}},
	}, {
		FieldId: 103, Type: schemapb.DataType_VarChar,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: body}}},
	}, {
		FieldId: 104, Type: schemapb.DataType_Array, ValidData: valid,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: tags}}},
	}}
}

// pathSearchResult gives the rows of each query random scores.
func pathSearchResult(rng *rand.Rand, rows [][]int64, topK int64, metric string) *internalpb.SearchResults {
	nq := int64(len(rows))
	data := &schemapb.SearchResultData{NumQueries: nq, TopK: topK, Ids: &schemapb.IDs{}}
	var all []int64
	for _, ids := range rows {
		scores := make(map[int64]float32, len(ids))
		for _, id := range ids {
			scores[id] = -float32(rng.Intn(6)) / 8 // Coarse scores produce ties.
			if scores[id] == -5.0/8 {
				scores[id] = -math.MaxFloat32 // An overflowed distance.
			}
		}
		slices.SortFunc(ids, func(a, b int64) int {
			if scores[a] != scores[b] {
				if scores[a] > scores[b] {
					return -1
				}
				return 1
			}
			return int(a - b)
		})
		for _, id := range ids {
			typeutil.AppendPKs(data.Ids, id)
			data.Scores = append(data.Scores, scores[id])
		}
		data.Topks = append(data.Topks, int64(len(ids)))
		all = append(all, ids...)
	}
	data.FieldsData = pathFields(all)
	return &internalpb.SearchResults{
		Status: merr.Success(), MetricType: metric, NumQueries: nq, TopK: topK, ResultData: data,
		ScannedRemoteBytes: rng.Int63n(100), ScannedTotalBytes: rng.Int63n(100), FeatureBits: uint64(1) << rng.Intn(8),
		CostAggregation: &internalpb.CostAggregation{TotalRelatedDataSize: rng.Int63n(100)},
	}
}

func pathQueryResult(ids []int64, timestamp int64) *internalpb.RetrieveResults {
	result := &internalpb.RetrieveResults{Status: merr.Success(), AllRetrieveCount: int64(len(ids))}
	if len(ids) == 0 {
		return result
	}
	result.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}}
	result.FieldsData = append(pathFields(ids), &schemapb.FieldData{
		FieldId: common.TimeStampField, Type: schemapb.DataType_Int64,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{
			LongData: &schemapb.LongArray{Data: slices.Repeat([]int64{timestamp}, len(ids))},
		}}},
	})
	return result
}

// pathOutput is everything a request reports about its result.
type pathOutput struct {
	code     int32
	response proto.Message
	metadata []any
}

// runPathModes runs one request with Batch, with Streaming Reduce split into
// tiny Chunks, and with the default configuration. routed says whether the
// default selected Batch.
func runPathModes(t *testing.T, workers *pathWorkers, run func(queryclient.Client) pathOutput) (batch, stream, output pathOutput, routed bool) {
	t.Helper()
	params := paramtable.Get()
	cfg := &params.ProxyCfg
	client := newPathClient(workers, workers)
	defer client.Close()
	defer func() {
		require.NoError(t, params.Reset(cfg.EnableReduceStream.Key))
		require.NoError(t, params.Reset(cfg.ReduceStreamChunkBytes.Key))
	}()
	mode := func(enabled, chunkBytes string) (pathOutput, bool) {
		require.NoError(t, params.Save(cfg.EnableReduceStream.Key, enabled))
		require.NoError(t, params.Save(cfg.ReduceStreamChunkBytes.Key, chunkBytes))
		workers.batch.Store(0)
		workers.streamed.Store(0)
		output := run(client)
		require.NotEqual(t, workers.batch.Load() > 0, workers.streamed.Load() > 0)
		return output, workers.batch.Load() > 0
	}
	batch, usesBatch := mode("false", "262144")
	require.True(t, usesBatch)
	stream, usesBatch = mode("true", "32") // Less than one key with its overhead.
	require.False(t, usesBatch)
	output, routed = mode("true", "262144")
	return batch, stream, output, routed
}

func requireSamePathOutput(t *testing.T, want, got pathOutput) {
	t.Helper()
	require.Equal(t, want.code, got.code)
	require.True(t, proto.Equal(want.response, got.response), "want=%v\ngot=%v", want.response, got.response)
	require.Equal(t, want.metadata, got.metadata)
}

// savePathQuota lowers the output quota for one test.
func savePathQuota(t *testing.T, quota int64) {
	t.Helper()
	item := &paramtable.Get().QuotaConfig.MaxOutputSize
	require.NoError(t, paramtable.Get().Save(item.Key, strconv.FormatInt(quota, 10)))
	t.Cleanup(func() { require.NoError(t, paramtable.Get().Reset(item.Key)) })
}

// pathSearchTask completes request with what PreExecute derives from it.
func pathSearchTask(ctx context.Context, schema *schemaInfo, client queryclient.Client, request *internalpb.SearchRequest, limit, offset int64, outputs ...string) *SearchTask {
	task := &SearchTask{
		ctx: ctx, schema: schema, viewQueryClient: client, SearchRequest: proto.CloneOf(request),
		request:          &milvuspb.SearchRequest{},
		userOutputFields: outputs, translatedOutputFields: outputs,
	}
	task.Base = commonpbutil.NewMsgBase()
	for range max(1, len(request.GetSubReqs())) {
		task.queryInfos = append(task.queryInfos, &planpb.QueryInfo{
			Topk: request.GetTopk(), RoundDecimal: -1, GroupByFieldId: request.GetGroupByFieldId(), GroupByFieldIds: request.GetGroupByFieldIds(), GroupSize: request.GetGroupSize(),
		})
	}
	if request.GetIsAdvanced() {
		task.rankParams = &rankParams{limit: limit, offset: offset, roundDecimal: -1, groupByFieldIds: request.GetGroupByFieldIds(), groupSize: request.GetGroupSize()}
		task.rerankMeta = newRerankMetaFromLegacy(nil)
	}
	return task
}

// pathQueryTask compiles a request the way PreExecute does.
func pathQueryTask(t *testing.T, schema *schemaInfo, client queryclient.Client, expr string, params queryParams, outputs ...string) *QueryTask {
	t.Helper()
	task := &QueryTask{
		ctx: t.Context(), schema: schema, viewQueryClient: client, queryParams: &params,
		request:         &milvuspb.QueryRequest{Expr: expr, OutputFields: outputs},
		RetrieveRequest: &internalpb.RetrieveRequest{Base: commonpbutil.NewMsgBase(), Limit: params.limit, ReduceType: int32(params.reduceType)},
	}
	if params.limit != typeutil.Unlimited {
		task.Limit += params.offset
	}
	require.NoError(t, task.createPlan(task.ctx))
	return task
}

func runPathSearch(task *SearchTask) pathOutput {
	if err := task.Execute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	if err := task.PostExecute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	return pathOutput{response: task.result, metadata: []any{task.queryChannelsTs, task.storageCost, task.relatedDataSize}}
}

func runPathQuery(task *QueryTask) pathOutput {
	if err := task.Execute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	if err := task.PostExecute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	// createPlan collects the outputs from a set, so their order is random.
	slices.Sort(task.result.OutputFields)
	slices.SortFunc(task.result.FieldsData, func(a, b *schemapb.FieldData) int { return int(a.GetFieldId() - b.GetFieldId()) })
	return pathOutput{response: task.result, metadata: []any{task.allQueryCnt, task.storageCost}}
}

// TestSmallSearchMatchesStreaming compares complete responses and metadata of
// the same worker results on both paths.
func TestSmallSearchMatchesStreaming(t *testing.T) {
	for _, hybrid := range []bool{false, true} {
		for seed := int64(0); seed < 100; seed++ {
			t.Run(fmt.Sprintf("hybrid=%t/%d", hybrid, seed), func(t *testing.T) {
				rng := rand.New(rand.NewSource(seed))
				nq, topK := 1+rng.Int63n(3), 1+rng.Int63n(8)
				offset := rng.Int63n(topK)
				metrics := []string{"IP", "L2", "COSINE"}
				metric := metrics[rng.Intn(3)]
				elements := !hybrid && rng.Intn(3) == 0
				outputs, fieldIDs := []string{"rank", "price"}, []int64{101, 105}
				wide := rng.Intn(3) == 0
				if wide {
					outputs, fieldIDs = append(outputs, "label", "body", "tags"), append(fieldIDs, 102, 103, 104)
				}
				subs := 1
				if hybrid {
					subs = 2 + rng.Intn(2)
				}
				request := &internalpb.SearchRequest{Nq: nq, Topk: topK, Offset: offset, MetricType: metric, OutputFieldsId: fieldIDs}
				if hybrid {
					request.IsAdvanced, request.Topk, request.Offset, request.MetricType = true, 0, 0, ""
					for i := 0; i < subs; i++ {
						request.SubReqs = append(request.SubReqs, &internalpb.SubSearchRequest{Nq: nq, Topk: 1 + rng.Int63n(8), MetricType: metrics[rng.Intn(3)], FieldId: int64(i)})
					}
				}
				workers := &pathWorkers{nodes: 3, searches: make(map[string][]*internalpb.SearchResults)}
				for shard, channel := range pathChannels {
					for node := int64(0); node < workers.nodes; node++ {
						key := pathWorkerKey(channel, node)
						for i := 0; i < subs; i++ {
							resultTopK, resultMetric := topK, metric
							if hybrid {
								resultTopK, resultMetric = request.SubReqs[i].Topk, request.SubReqs[i].MetricType
							}
							rows := make([][]int64, nq)
							for query := range rows {
								rows[query] = pathRows(rng, shard, resultTopK)
							}
							result := pathSearchResult(rng, rows, resultTopK, resultMetric)
							ids := result.ResultData.GetIds().GetIntId().GetData()
							if wide {
								result.ResultData.FieldsData = append(result.ResultData.FieldsData, pathWideFields(ids)...)
							}
							if elements {
								result.ResultData.ElementIndices = &schemapb.LongArray{}
								for range ids {
									result.ResultData.ElementIndices.Data = append(result.ResultData.ElementIndices.Data, rng.Int63n(2))
								}
							}
							if i > 0 { // Batch reports a node's storage reads once for all sub-searches.
								result.ScannedRemoteBytes, result.ScannedTotalBytes, result.CostAggregation = 0, 0, nil
								result.FeatureBits = workers.searches[key][0].FeatureBits
							}
							workers.searches[key] = append(workers.searches[key], result)
						}
					}
				}
				run := func(client queryclient.Client) pathOutput {
					return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(pathSchema()), client, request, topK, offset, outputs...))
				}
				batch, stream, output, routed := runPathModes(t, workers, run)
				require.Zero(t, stream.code)
				require.Equal(t, !wide, routed)
				requireSamePathOutput(t, stream, output)
				requireSamePathOutput(t, stream, batch)

				// Batch and streaming count this quota differently, so the default
				// must choose Batch only if the result cannot reach it.
				savePathQuota(t, 1+rng.Int63n(12000))
				_, stream, output, _ = runPathModes(t, workers, run)
				requireSamePathOutput(t, stream, output)
			})
		}
	}
}

func TestSmallQueryMatchesStreaming(t *testing.T) {
	for _, kind := range []string{"page", "lookup", "order_by", "iterator", "iterator_for_best"} {
		for seed := int64(0); seed < 60; seed++ {
			t.Run(fmt.Sprintf("%s/%d", kind, seed), func(t *testing.T) {
				rng := rand.New(rand.NewSource(seed))
				limit, offset := 1+rng.Int63n(8), rng.Int63n(4)
				mode := reduce.IReduceNoOrder
				switch kind {
				case "iterator":
					mode, offset = reduce.IReduceInOrder, 0
				case "iterator_for_best":
					mode, offset = reduce.IReduceInOrderForBest, 0
				}
				outputs := []string{"pk", "price"}
				projected, wide := rng.Intn(2) == 0, rng.Intn(3) == 0
				if projected { // ORDER BY returns this column in any case.
					outputs = append(outputs, "rank")
				}
				if wide {
					outputs = append(outputs, "label", "body", "tags")
				}
				workers := &pathWorkers{nodes: 3, queries: make(map[string]*internalpb.RetrieveResults)}
				for shard, channel := range pathChannels {
					for node := int64(0); node < workers.nodes; node++ {
						ids := pathRows(rng, shard, 20)
						slices.SortFunc(ids, func(a, b int64) int {
							if kind == "order_by" && a%7 != b%7 {
								return int(a%7 - b%7)
							}
							return int(a - b)
						})
						more := kind != "lookup" && kind != "iterator_for_best" && len(ids) > int(limit+offset)
						if more {
							ids = ids[:limit+offset]
						}
						result := pathQueryResult(ids, 1+node)
						if len(ids) > 0 && wide {
							result.FieldsData = append(result.FieldsData, pathWideFields(ids)...)
						}
						if !projected && kind != "order_by" {
							result.FieldsData = slices.DeleteFunc(result.FieldsData, func(field *schemapb.FieldData) bool { return field.GetFieldId() == 101 })
						}
						result.HasMoreResult = more
						result.ScannedRemoteBytes, result.ScannedTotalBytes = rng.Int63n(100), rng.Int63n(100)
						workers.queries[pathWorkerKey(channel, node)] = result
					}
				}
				run := func(client queryclient.Client) pathOutput {
					expr, params := "pk >= 0", queryParams{limit: limit, offset: offset, reduceType: mode, isIterator: mode != reduce.IReduceNoOrder}
					switch kind {
					case "lookup":
						keys := strings.Trim(strings.Join(strings.Fields(fmt.Sprint(rng.Perm(80))), ","), "[]")
						expr, params.limit, params.offset = "pk in ["+keys+"]", typeutil.Unlimited, 0
					case "order_by":
						params.orderByFields = []string{"rank"}
					}
					task := pathQueryTask(t, mustNewSchemaInfo(pathSchema()), client, expr, params, outputs...)
					return runPathQuery(task)
				}
				batch, stream, output, routed := runPathModes(t, workers, run)
				require.Zero(t, stream.code)
				require.Equal(t, !wide && kind != "iterator_for_best", routed)
				requireSamePathOutput(t, stream, output)
				requireSamePathOutput(t, stream, batch)

				savePathQuota(t, 1+rng.Int63n(12000))
				_, stream, output, _ = runPathModes(t, workers, run)
				requireSamePathOutput(t, stream, output)
			})
		}
	}
}

// TestDefaultPathMatchesStreaming covers requests whose Batch result differs
// from, or depends on a detail shared with, the Streaming Reduce result.
func TestDefaultPathMatchesStreaming(t *testing.T) {
	const limit = -math.MaxFloat32
	schema := mustNewSchemaInfo(pathSchema())
	longColumn := func(field int64, values []int64) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: values}},
		}}}
	}
	stringColumn := func(field int64, values ...string) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_VarChar, ValidData: slices.Repeat([]bool{true}, len(values)), Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: values}}},
		}}
	}
	arrayColumn := func(rows int) *schemapb.FieldData { // 4 KiB per row
		row := &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: slices.Repeat([]string{strings.Repeat("x", 1024)}, 4)}}}
		return &schemapb.FieldData{FieldId: 104, Type: schemapb.DataType_Array, ValidData: slices.Repeat([]bool{true}, rows), Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: &schemapb.ArrayArray{Data: slices.Repeat([]*schemapb.ScalarField{row}, rows), ElementType: schemapb.DataType_VarChar}}},
		}}
	}
	// Rows of 4 KiB that were written before the limits were lowered to those of
	// the schema.
	longColumns := map[string]func(int) *schemapb.FieldData{
		"label": func(rows int) *schemapb.FieldData {
			return stringColumn(102, slices.Repeat([]string{strings.Repeat("x", 4096)}, rows)...)
		},
		"tags": arrayColumn,
	}
	hits := func(topK int64, ids []int64, scores []float32, fields ...*schemapb.FieldData) *internalpb.SearchResults {
		data := &schemapb.SearchResultData{NumQueries: 1, TopK: topK, Topks: []int64{int64(len(ids))}, Ids: &schemapb.IDs{}, Scores: scores}
		for _, id := range ids {
			typeutil.AppendPKs(data.Ids, id)
		}
		if len(ids) > 0 {
			data.FieldsData = append(fields, longColumn(100, ids))
		}
		return &internalpb.SearchResults{Status: merr.Success(), MetricType: "IP", NumQueries: 1, TopK: topK, ResultData: data}
	}
	grouped := func(result *internalpb.SearchResults, values ...string) *internalpb.SearchResults {
		result.ResultData.GroupByFieldValues = []*schemapb.FieldData{stringColumn(102, values...)}
		return result
	}
	sequence := func(first, n int64) (ids []int64) {
		for i := int64(0); i < n; i++ {
			ids = append(ids, first+2*i)
		}
		return ids
	}
	first, second := pathWorkerKey(pathChannels[0], 0), pathWorkerKey(pathChannels[1], 0)
	otherNode := pathWorkerKey(pathChannels[0], 1)

	t.Run("lowest score", func(t *testing.T) {
		workers := &pathWorkers{nodes: 2, searches: map[string][]*internalpb.SearchResults{
			first:                             {hits(2, []int64{1}, []float32{1})},
			otherNode:                         {hits(2, []int64{2}, []float32{limit})},
			second:                            {hits(2, nil, nil)},
			pathWorkerKey(pathChannels[1], 1): {hits(2, nil, nil)},
		}}
		_, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			return runPathSearch(pathSearchTask(t.Context(), schema, client, &internalpb.SearchRequest{Nq: 1, Topk: 2, MetricType: "IP"}, 2, 0))
		})
		require.True(t, routed)
		require.Equal(t, []int64{1, 2}, output.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
		requireSamePathOutput(t, stream, output)
	})

	t.Run("grouped hybrid ranks follow the shard order", func(t *testing.T) {
		a, b := grouped(hits(2, []int64{2}, []float32{0.9}), "a"), grouped(hits(2, []int64{1}, []float32{0.1}), "b")
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{first: {a, a}, second: {b, b}}}
		request := &internalpb.SearchRequest{Nq: 1, IsAdvanced: true, GroupByFieldId: 102, GroupByFieldIds: []int64{102}, GroupSize: 1}
		for field := int64(0); field < 2; field++ {
			request.SubReqs = append(request.SubReqs, &internalpb.SubSearchRequest{Nq: 1, Topk: 2, MetricType: "IP", FieldId: field, GroupByFieldId: 102, GroupSize: 1})
		}
		for range 20 { // The order of an unordered set varies between runs.
			_, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				return runPathSearch(pathSearchTask(t.Context(), schema, client, request, 1, 0))
			})
			require.False(t, routed)
			require.Equal(t, []int64{2}, stream.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
			requireSamePathOutput(t, stream, output)
		}
	})

	t.Run("equal hits keep the first shard", func(t *testing.T) {
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{
			first:  {hits(1, []int64{1}, []float32{1}, longColumn(101, []int64{10}))},
			second: {hits(1, []int64{1}, []float32{1}, longColumn(101, []int64{20}))},
		}}
		for range 20 {
			batch, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				return runPathSearch(pathSearchTask(t.Context(), schema, client, &internalpb.SearchRequest{Nq: 1, Topk: 1, MetricType: "IP", OutputFieldsId: []int64{101}}, 1, 0, "rank"))
			})
			require.True(t, routed)
			requireSamePathOutput(t, stream, output)
			requireSamePathOutput(t, stream, batch)
		}
	})

	for output, column := range longColumns {
		t.Run("quota counts all Query shards together/"+output, func(t *testing.T) {
			savePathQuota(t, 100_000)
			workers := &pathWorkers{nodes: 1, queries: make(map[string]*internalpb.RetrieveResults)}
			for shard, key := range []string{first, second} {
				ids := sequence(int64(shard), 20)
				result := pathQueryResult(ids, 1)
				result.FieldsData = []*schemapb.FieldData{longColumn(100, ids), column(20), result.FieldsData[len(result.FieldsData)-1]}
				workers.queries[key] = result
			}
			for name, params := range map[string]queryParams{"pk": {limit: 40, orderByFields: []string{output}}, output: {limit: 40}} {
				if name == "pk" && output == "tags" {
					continue // ARRAY is not sortable.
				}
				_, stream, got, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
					return runPathQuery(pathQueryTask(t, schema, client, "pk >= 0", params, name))
				})
				require.Equal(t, merr.Code(merr.ErrParameterInvalid), got.code, name)
				requireSamePathOutput(t, stream, got)
			}
		})

		t.Run("quota skips Search rows before the page/"+output, func(t *testing.T) {
			savePathQuota(t, 100_000)
			scores := func(first float32) (scores []float32) {
				for i := range 20 {
					scores = append(scores, first-float32(i))
				}
				return scores
			}
			workers := &pathWorkers{nodes: 2, searches: map[string][]*internalpb.SearchResults{
				first:                             {hits(40, sequence(0, 20), scores(100), column(20))},
				otherNode:                         {hits(40, sequence(1, 20), scores(50), column(20))},
				second:                            {hits(40, nil, nil)},
				pathWorkerKey(pathChannels[1], 1): {hits(40, nil, nil)},
			}}
			fieldID := column(1).GetFieldId()
			_, stream, got, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				return runPathSearch(pathSearchTask(t.Context(), schema, client, &internalpb.SearchRequest{Nq: 1, Topk: 40, Offset: 39, MetricType: "IP", OutputFieldsId: []int64{fieldID}}, 1, 39, output))
			})
			require.Zero(t, got.code)
			require.Equal(t, []int64{39}, got.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
			requireSamePathOutput(t, stream, got)
		})
	}

	t.Run("hybrid sends large inputs separately", func(t *testing.T) {
		for nq, want := range map[int64]bool{1: true, 80: false} {
			request := &internalpb.SearchRequest{Nq: nq, IsAdvanced: true}
			for field := int64(0); field < 2; field++ {
				request.SubReqs = append(request.SubReqs, &internalpb.SubSearchRequest{Nq: nq, Topk: 1, MetricType: "IP", FieldId: field, PlaceholderGroup: make([]byte, nq*2048*4)})
			}
			workers := &pathWorkers{nodes: 1, searches: make(map[string][]*internalpb.SearchResults)}
			rng := rand.New(rand.NewSource(nq))
			for shard, key := range []string{first, second} {
				for range request.SubReqs {
					workers.searches[key] = append(workers.searches[key], pathSearchResult(rng, slices.Repeat([][]int64{{int64(shard)}}, int(nq)), 1, "IP"))
				}
			}
			workers.searches[first][1].FeatureBits = workers.searches[first][0].FeatureBits
			_, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				output := runPathSearch(pathSearchTask(t.Context(), schema, client, request, 1, 0))
				output.metadata = nil // Batch reports a node's storage reads once for all sub-searches.
				return output
			})
			require.Zero(t, output.code)
			require.Equal(t, want, routed, nq)
			requireSamePathOutput(t, stream, output)
		}
	})

	t.Run("iterator returns more rows than its page", func(t *testing.T) {
		workers := &pathWorkers{nodes: 1, queries: map[string]*internalpb.RetrieveResults{
			first: pathQueryResult(sequence(0, 20_000), 1), second: pathQueryResult(sequence(1, 20_000), 1),
		}}
		require.Greater(t, proto.Size(workers.queries[first]), paramtable.Get().ProxyCfg.ReduceStreamChunkBytes.GetAsInt())
		params := queryParams{limit: 1000, isIterator: true, reduceType: reduce.IReduceInOrderForBest}
		task := pathQueryTask(t, schema, newPathClient(workers, workers), "pk >= 0", params, "pk", "rank", "price")
		defer task.viewQueryClient.Close()
		require.Zero(t, runPathQuery(task).code)
		require.Zero(t, workers.batch.Load(), "the page does not limit the rows of a worker")
	})

	t.Run("quota counts Search group values", func(t *testing.T) {
		savePathQuota(t, 8192)
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{
			first:  {grouped(hits(1, []int64{1}, []float32{1}), strings.Repeat("g", 16<<10))},
			second: {hits(1, nil, nil)},
		}}
		_, stream, output, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			request := &internalpb.SearchRequest{Nq: 1, Topk: 1, MetricType: "IP", GroupByFieldId: 102, GroupByFieldIds: []int64{102}, GroupSize: 1}
			return runPathSearch(pathSearchTask(t.Context(), schema, client, request, 1, 0))
		})
		require.Equal(t, merr.Code(merr.ErrParameterInvalid), output.code)
		requireSamePathOutput(t, stream, output)
	})
}

// TestSmallRequestsSurviveLostWorkers injects worker failures into small
// requests, which select Batch, and into the same requests on Streaming Reduce.
func TestSmallRequestsSurviveLostWorkers(t *testing.T) {
	mixCoord := mockey.Mock((*namespaceRequeryMockNode).MixCoord).Return(&mocks.MockMixCoordClient{}).Build()
	defer mixCoord.UnPatch()
	lookup := mockey.Mock((*mocks.MockMixCoordClient).GetQueryViewLoadInfo).Return(
		&querypb.GetQueryViewLoadInfoResponse{Status: merr.Success()}, nil).Build()
	defer lookup.UnPatch()

	schema, chunkBytes := mustNewSchemaInfo(pathSchema()), &paramtable.Get().ProxyCfg.ReduceStreamChunkBytes
	defer func() { require.NoError(t, paramtable.Get().Reset(chunkBytes.Key)) }()
	hybrid := &internalpb.SearchRequest{Nq: 1, IsAdvanced: true}
	for field := int64(0); field < 2; field++ {
		hybrid.SubReqs = append(hybrid.SubReqs, &internalpb.SubSearchRequest{Nq: 1, Topk: 1, MetricType: "IP", FieldId: field})
	}
	search := func(request *internalpb.SearchRequest) func(*testing.T, queryclient.Client) pathOutput {
		return func(t *testing.T, client queryclient.Client) pathOutput {
			task := pathSearchTask(t.Context(), schema, client, request, 1, 0)
			task.node = &namespaceRequeryMockNode{}
			return runPathSearch(task)
		}
	}
	for kind, run := range map[string]func(*testing.T, queryclient.Client) pathOutput{
		"Search": search(&internalpb.SearchRequest{Nq: 1, Topk: 1, MetricType: "IP"}),
		"Hybrid": search(hybrid),
		"Query": func(t *testing.T, client queryclient.Client) pathOutput {
			task := pathQueryTask(t, schema, client, "pk >= 0", queryParams{limit: 1}, "pk")
			task.node = &namespaceRequeryMockNode{}
			return runPathQuery(task)
		},
	} {
		for _, tc := range []struct {
			name     string
			failure  error
			failures int32
			want     error
			attempts int32 // on Batch
		}{
			{"unavailable", status.Error(codes.Unavailable, "disconnected"), 3, nil, 4},
			{"view not found", viewerror.NewGRPCStatusFromError(viewerror.NewViewNotFound("released")).Err(), 3, nil, 4},
			{"still unavailable", status.Error(codes.Unavailable, "disconnected"), math.MaxInt32, merr.ErrServiceUnavailable, 9},
			{"too large", status.Error(codes.ResourceExhausted, "message larger than max"), math.MaxInt32, merr.ErrServiceInternal, 1},
			{"invalid", viewerror.NewGRPCStatusFromError(merr.SegcoreError(2042, "invalid ef")).Err(), math.MaxInt32, merr.SegcoreError(2042, "invalid ef"), 1},
		} {
			for _, routed := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s/%s/batch=%t", kind, tc.name, routed), func(t *testing.T) {
					workers := &pathWorkers{
						nodes: 1, failure: viewerror.ConvertViewError("worker", tc.failure), failures: tc.failures,
						searches: make(map[string][]*internalpb.SearchResults), queries: make(map[string]*internalpb.RetrieveResults),
					}
					rng := rand.New(rand.NewSource(1))
					for shard, channel := range pathChannels {
						key, ids := pathWorkerKey(channel, 0), []int64{int64(shard)}
						result := pathSearchResult(rng, [][]int64{ids}, 1, "IP")
						workers.searches[key] = []*internalpb.SearchResults{result, result}
						workers.queries[key] = pathQueryResult(ids, 1)
					}
					if routed {
						require.NoError(t, paramtable.Get().Reset(chunkBytes.Key))
					} else {
						require.NoError(t, paramtable.Get().Save(chunkBytes.Key, "32"))
					}
					client := newPathClient(workers, workers)
					defer client.Close()
					output := run(t, client)
					require.Equal(t, merr.Code(tc.want), output.code)
					require.Equal(t, routed, workers.batch.Load() > 0)
					require.Equal(t, !routed, workers.streamed.Load() > 0)
					if routed {
						require.Equal(t, tc.attempts, workers.attempts.Load())
					}
				})
			}
		}
	}
}
