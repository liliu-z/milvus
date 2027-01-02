package adaptor

import (
	"context"
	"math"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/proxy"
	"github.com/milvus-io/milvus/internal/proxy/metacache"
	"github.com/milvus-io/milvus/internal/streamingnode/server/resource"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/timetick/mvcc"
	"github.com/milvus-io/milvus/internal/util/searchutil/optimizers"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/ratelimitutil"
	"github.com/milvus-io/milvus/pkg/v3/util/tsoutil"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// singleReadCluster serves two rows. Row 1 is always [1.5,0]. Insert 200 gave row 2
// the vector [1,0] and the upsert at 300 replaced that with [2,0]. Plans come from
// the real planner. The scanner receives the TimeTick behind the upsert after the
// first plan.
type singleReadCluster struct {
	queryclient.QueryPlanClient
	queryclient.ViewQueryServiceClient
	base       uint64
	writer     *walAdaptorImpl
	deliver    func()
	olderProxy bool
	plans      []singleReadPlan
	levels     []commonpb.ConsistencyLevel // Received by the workers.
	// distance is the one reported by the last read that computed any.
	distance float32
}

// Ticks are relative to base. single and barrier are what Proxy sent.
type singleReadPlan struct {
	growing, transforming uint64
	single                bool
	barrier               uint64
}

// singleReadRecallHook evaluates the recall in a number of calls and not in later
// ones, like a hook that samples each call. Sub-searches call it concurrently.
type singleReadRecallHook struct {
	optimizers.QueryHook
	remaining atomic.Int32
}

func (h *singleReadRecallHook) Run(params map[string]any) error {
	params[common.RecallEvalKey] = h.remaining.Add(-1) >= 0
	return nil
}

type singleReadSubscription struct{ qviews.ReplicaSnapshot }

func (s singleReadSubscription) Snapshot() qviews.ReplicaSnapshot { return s.ReplicaSnapshot }
func (singleReadSubscription) Close() error                       { return nil }

func (*singleReadCluster) SubscribeReplicas(_ string, handler wal.ReplicaWatchHandler) (wal.ReplicaWatchSubscription, error) {
	sub := singleReadSubscription{qviews.ReplicaSnapshot{Valid: true, Replicas: []qviews.Replica{{ReplicaID: 1}}}}
	handler(sub.Snapshot())
	return sub, nil
}

func (*singleReadCluster) ResolveVChannels(context.Context, int64) ([]string, error) {
	return []string{replicaVC}, nil
}

func (c *singleReadCluster) GetQueryPlan(ctx context.Context, shard qviews.ShardID, req *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
	if c.olderProxy {
		req.SingleRead = false
	}
	pair, err := c.writer.resolveQueryPlanMVCC(ctx, req, replicaVC)
	if err != nil {
		return nil, err
	}
	planned := singleReadPlan{growing: pair.GetGrowingTimetick() - c.base, transforming: pair.GetTransformingTimetick() - c.base, single: req.GetSingleRead()}
	if req.GetBarrierMvcc() != 0 {
		planned.barrier = req.GetBarrierMvcc() - c.base
	}
	c.plans = append(c.plans, planned)
	if len(c.plans) == 1 {
		c.deliver()
	}
	plan := &viewpb.QueryPlan{
		ShardId: shard.IntoProto(), Version: qviews.QueryViewVersion{QueryVersion: 1}.IntoProto(), Mvcc: pair,
		WorkNodes: []*viewpb.QueryPlanWorkNode{{Node: &viewpb.QueryPlanWorkNode_StreamingNode{StreamingNode: &viewpb.StreamingWorkNode{Pchannel: funcutil.ToPhysicalChannel(replicaVC)}}}},
	}
	if search := req.GetLegacySearchRequest(); search != nil {
		plan.Request = &viewpb.QueryPlan_LegacySearchRequest{LegacySearchRequest: search}
	} else {
		plan.Request = &viewpb.QueryPlan_LegacyRetrieveRequest{LegacyRetrieveRequest: req.GetLegacyRetrieveRequest()}
	}
	return &viewpb.GetQueryPlanResponse{Primary: &viewpb.PlannedQuery{Plan: plan}}, nil
}

func (c *singleReadCluster) rowAt(tick uint64) []float32 {
	if tick >= c.base+300 {
		return []float32{2, 0}
	}
	return []float32{1, 0}
}

func squaredL2(vector []byte, row []float32) float32 {
	query := typeutil.BytesToFloat32Vector(vector)
	return (query[0]-row[0])*(query[0]-row[0]) + (query[1]-row[1])*(query[1]-row[1])
}

func (c *singleReadCluster) QueryOnView(_ context.Context, _ qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
	c.levels = append(c.levels, req.GetLegacyReq().GetConsistencyLevel())
	result := &internalpb.RetrieveResults{Status: merr.Success()}
	plan := &planpb.PlanNode{}
	if err := proto.Unmarshal(req.GetLegacyReq().GetSerializedExprPlan(), plan); err != nil {
		return nil, err
	}
	if spec := plan.GetQuery().GetCalcDistance(); spec != nil {
		c.distance = squaredL2(spec.GetRefVectors()[0], c.rowAt(req.GetLegacyReq().GetMvccTimestamp()))
		return &viewpb.QueryOnViewResponse{LegacyResults: result}, nil
	}
	result.AllRetrieveCount = 1
	result.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{2}}}}
	result.FieldsData = []*schemapb.FieldData{
		{FieldId: 100, FieldName: "id", Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: []int64{2}}}}}},
		{FieldId: 101, FieldName: "embedding", Type: schemapb.DataType_FloatVector, Field: &schemapb.FieldData_Vectors{Vectors: &schemapb.VectorField{Dim: 2, Data: &schemapb.VectorField_FloatVector{FloatVector: &schemapb.FloatArray{Data: c.rowAt(req.GetLegacyReq().GetMvccTimestamp())}}}}},
	}
	return &viewpb.QueryOnViewResponse{LegacyResults: result}, nil
}

func (c *singleReadCluster) top1(placeholderGroup []byte, tick uint64) (*schemapb.SearchResultData, error) {
	group := &commonpb.PlaceholderGroup{}
	if err := proto.Unmarshal(placeholderGroup, group); err != nil {
		return nil, err
	}
	vector := group.GetPlaceholders()[0].GetValues()[0]
	id := int64(1)
	c.distance = squaredL2(vector, []float32{1.5, 0})
	if distance := squaredL2(vector, c.rowAt(tick)); distance < c.distance {
		id, c.distance = 2, distance
	}
	return &schemapb.SearchResultData{
		NumQueries: 1, TopK: 1, Topks: []int64{1}, Scores: []float32{-c.distance},
		Ids: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{id}}}},
	}, nil
}

func (c *singleReadCluster) SearchOnView(_ context.Context, _ qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	search := req.GetLegacyReq()
	c.levels = append(c.levels, search.GetConsistencyLevel())
	result := &internalpb.SearchResults{Status: merr.Success(), MetricType: "L2", NumQueries: 1, TopK: 1, IsRecallEvaluation: search.GetIsRecallEvaluation()}
	var err error
	if !search.GetIsAdvanced() {
		result.ResultData, err = c.top1(search.GetPlaceholderGroup(), search.GetMvccTimestamp())
		return &viewpb.SearchOnViewResponse{LegacyResults: result}, err
	}
	result.IsAdvanced = true
	for i, sub := range search.GetSubReqs() {
		subResult := &internalpb.SubSearchResults{MetricType: "L2", NumQueries: 1, TopK: 1, ReqIndex: int64(i)}
		if subResult.ResultData, err = c.top1(sub.GetPlaceholderGroup(), search.GetMvccTimestamp()); err != nil {
			return nil, err
		}
		result.SubResults = append(result.SubResults, subResult)
	}
	return &viewpb.SearchOnViewResponse{LegacyResults: result}, nil
}

// The upsert was acknowledged before the request, and nothing is written during it.
// A single read may miss the upsert. Two reads that are combined must agree on it.
// The ground truth of a recall evaluation reads what the evaluated search read.
func TestOnlySingleReadsUseTheDeliveredPrefix(t *testing.T) {
	resource.InitForTest(t)
	params := paramtable.Get()
	for key, value := range map[string]string{
		params.ProxyCfg.EnableReduceStream.Key:       "false",
		params.ProxyCfg.EnableAutoLoad.Key:           "false",
		params.QuotaConfig.QuotaAndLimitsEnabled.Key: "false",
		params.AutoIndexConfig.Enable.Key:            "true", // Without it no query hook runs.
	} {
		require.NoError(t, params.Save(key, value))
		t.Cleanup(func() { require.NoError(t, params.Reset(key)) })
	}
	kv := func(pairs ...string) []*commonpb.KeyValuePair {
		var out []*commonpb.KeyValuePair
		for i := 0; i < len(pairs); i += 2 {
			out = append(out, &commonpb.KeyValuePair{Key: pairs[i], Value: pairs[i+1]})
		}
		return out
	}
	placeholders, err := proto.Marshal(&commonpb.PlaceholderGroup{Placeholders: []*commonpb.PlaceholderValue{{
		Tag: "$0", Type: commonpb.PlaceholderType_FloatVector, Values: [][]byte{typeutil.Float32ArrayToBytes([]float32{2, 0})},
	}}})
	require.NoError(t, err)
	searchRequest := func(level commonpb.ConsistencyLevel) *milvuspb.SearchRequest {
		return &milvuspb.SearchRequest{
			DbName: "catalog", CollectionName: "ready", ConsistencyLevel: level, Nq: 1,
			SearchInput:  &milvuspb.SearchRequest_PlaceholderGroup{PlaceholderGroup: placeholders},
			SearchParams: kv("anns_field", "embedding", "topk", "1", "metric_type", "L2", "params", "{}", "round_decimal", "-1"),
		}
	}
	type run func(*testing.T, *proxy.Proxy, commonpb.ConsistencyLevel, uint64)
	search := func(t *testing.T, p *proxy.Proxy, level commonpb.ConsistencyLevel, _ uint64) {
		rsp, err := p.Search(t.Context(), searchRequest(level))
		require.NoError(t, merr.CheckRPCCall(rsp, err))
		require.Empty(t, rsp.GetResults().GetRecalls())
	}
	// id is the row found, which the ground truth must find too.
	recallSearch := func(id int64) run {
		return func(t *testing.T, p *proxy.Proxy, level commonpb.ConsistencyLevel, _ uint64) {
			rsp, err := p.Search(t.Context(), searchRequest(level))
			require.NoError(t, merr.CheckRPCCall(rsp, err))
			require.Equal(t, []float32{1}, rsp.GetResults().GetRecalls())
			require.Equal(t, []int64{id}, rsp.GetResults().GetIds().GetIntId().GetData())
		}
	}
	hybridSearch := func(t *testing.T, p *proxy.Proxy, level commonpb.ConsistencyLevel, _ uint64) {
		rsp, err := p.HybridSearch(t.Context(), &milvuspb.HybridSearchRequest{
			DbName: "catalog", CollectionName: "ready", ConsistencyLevel: level,
			Requests:   []*milvuspb.SearchRequest{searchRequest(level), searchRequest(level)},
			RankParams: kv("strategy", "rrf", "params", `{"k":60}`, "limit", "1"),
		})
		require.NoError(t, merr.CheckRPCCall(rsp, err))
		require.Equal(t, []int64{1}, rsp.GetResults().GetIds().GetIntId().GetData())
		require.Empty(t, rsp.GetResults().GetRecalls())
	}
	searchByPK := func(t *testing.T, p *proxy.Proxy, level commonpb.ConsistencyLevel, _ uint64) {
		req := searchRequest(level)
		req.SearchInput = &milvuspb.SearchRequest_Ids{Ids: &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: []int64{2}}}}}
		rsp, err := p.Search(t.Context(), req)
		require.NoError(t, merr.CheckRPCCall(rsp, err))
		require.Equal(t, []int64{2}, rsp.GetResults().GetIds().GetIntId().GetData())
	}
	query := func(iterator bool, extra ...string) run {
		return func(t *testing.T, p *proxy.Proxy, level commonpb.ConsistencyLevel, upserted uint64) {
			req := &milvuspb.QueryRequest{
				DbName: "catalog", CollectionName: "ready", ConsistencyLevel: level, Expr: "id == 2", OutputFields: []string{"id"},
				QueryParams: kv(append([]string{"limit", "1"}, extra...)...),
			}
			if iterator {
				req.GuaranteeTimestamp = upserted
				req.QueryParams = append(req.QueryParams, kv("iterator", "true")...)
			}
			rsp, err := p.Query(t.Context(), req)
			require.NoError(t, merr.CheckRPCCall(rsp, err))
		}
	}
	calcDistance := []string{"calc_distance", `{"metric_type":"L2","field":"embedding","vector":"id == 2","output_name":"distance"}`}

	// The upsert is the Insert at 300 with the Delete at 250.
	delivered, latest := singleReadPlan{200, 100, true, 0}, singleReadPlan{350, 250, false, 0}
	fixed := singleReadPlan{300, 250, false, 300}
	// Nothing was transformed in (100, 200], so this is what delivered reads.
	deliveredAgain := singleReadPlan{200, 200, false, 200}
	relaxed := []commonpb.ConsistencyLevel{commonpb.ConsistencyLevel_Bounded, commonpb.ConsistencyLevel_Eventually}
	strong := []commonpb.ConsistencyLevel{commonpb.ConsistencyLevel_Strong}
	const none, always = -1, math.MaxInt32
	for _, tc := range []struct {
		name       string
		levels     []commonpb.ConsistencyLevel
		run        run
		recall     int32 // The calls in which the query hook turns it on.
		olderProxy bool
		plans      []singleReadPlan
		distance   float32
	}{
		{name: "search", run: search, plans: []singleReadPlan{delivered}, distance: 0.25},
		{name: "query", run: query(false), plans: []singleReadPlan{delivered}, distance: none},
		{name: "hybrid search", run: hybridSearch, plans: []singleReadPlan{delivered}, distance: 0.25},
		{name: "search from an older Proxy", run: search, olderProxy: true, plans: []singleReadPlan{latest}},
		{name: "query from an older Proxy", run: query(false), olderProxy: true, plans: []singleReadPlan{latest}, distance: none},
		{name: "query iterator", run: query(true), plans: []singleReadPlan{fixed}, distance: none},
		{name: "search by primary key", run: searchByPK, plans: []singleReadPlan{latest, latest}},
		{name: "calc_distance", run: query(false, calcDistance...), plans: []singleReadPlan{latest, latest}},
		{name: "calc_distance in an iterator", run: query(true, calcDistance...), plans: []singleReadPlan{latest, fixed}},
		// The hook decides after the search is planned. Only a Search has a ground truth.
		{name: "evaluated search", recall: always, run: recallSearch(1), plans: []singleReadPlan{delivered, deliveredAgain}, distance: 0.25},
		{name: "evaluated search, once", recall: 1, run: recallSearch(1), plans: []singleReadPlan{delivered, deliveredAgain}, distance: 0.25},
		{name: "evaluated search", levels: strong, recall: always, run: recallSearch(2), plans: []singleReadPlan{{350, 250, true, 0}, {350, 250, false, 350}}},
		{name: "evaluated hybrid search", recall: always, run: hybridSearch, plans: []singleReadPlan{delivered}, distance: 0.25},
		{name: "evaluated search by primary key", recall: always, run: searchByPK, plans: []singleReadPlan{latest, latest, latest, latest}},
	} {
		if tc.levels == nil {
			tc.levels = relaxed
		}
		for _, level := range tc.levels {
			t.Run(tc.name+"/"+level.String(), func(t *testing.T) {
				mockey.PatchConvey("request", t, func() {
					base := tsoutil.ComposeTSByTime(time.Now().Add(-time.Second))
					w, manager, deliver := newDeliveredTestWriterAt(t, base, 220)
					mockey.Mock((*roWALAdaptorImpl).Channel).Return(types.PChannelInfo{AccessMode: types.AccessModeRW}).Build()
					mockey.Mock(mockey.GetMethod(resource.Resource().TimeTickInspector(), "TriggerSync")).To(func(types.PChannelInfo, bool) {
						publishPendingInsert(manager, base+350)
					}).Build()
					mockey.Mock((*ratelimitutil.RateCollector).Add).Return().Build() // Proxy.Init creates the collector.
					cluster := &singleReadCluster{base: base, writer: w, deliver: deliver, olderProxy: tc.olderProxy, distance: none}
					config := queryclient.ViewQueryClientConfig{MaxRetries: 1}
					if tc.recall > 0 {
						hook := &singleReadRecallHook{}
						hook.remaining.Store(tc.recall)
						config.QueryHook = hook
					}
					client := queryclient.NewLegacyViewQueryClient(config, cluster, cluster, cluster)
					defer client.Close()
					p := proxy.NewExecuteDQLTestProxy(t, 1, 1)
					proxy.SetExecuteDQLSearchDependenciesForTest(p, singleReadCache(t), client)

					tc.run(t, p, level, base+300)

					require.Equal(t, tc.plans, cluster.plans)
					require.Equal(t, tc.distance, cluster.distance)
					for _, got := range cluster.levels {
						require.Equal(t, level, got, "workers execute with the level of the user")
					}
				})
			})
		}
	}
}

func publishPendingInsert(manager *mvcc.MVCCManager, tick uint64) {
	pending := message.NewMutableMessageBeforeAppend(nil, map[string]string{"_t": strconv.FormatInt(int64(message.MessageTypeInsert), 10), "_vc": replicaVC}).WithTimeTick(tick).IntoImmutableMessage(nil)
	manager.QueryMVCC().Publish(queryMVCCMessages([]message.ImmutableMessage{pending}), tick, nil)
}

func singleReadCache(t *testing.T) proxy.Cache {
	cache := proxy.InitEmptyMetaCacheForTest()
	cache.SeedDBInfoForTest("catalog", &metacache.DatabaseInfo{DBID: 10})
	info := cache.SeedCollectionForTest("catalog", "ready", 11)
	schema, err := metacache.NewSchemaInfo(&schemapb.CollectionSchema{
		Name: "ready",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "embedding", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "2"}}},
		},
	})
	require.NoError(t, err)
	info.Schema = schema
	cache.SeedPartitionCacheForTest(11, []*metacache.PartitionInfo{{Name: "east", PartitionID: 12}}, false)
	return cache
}
