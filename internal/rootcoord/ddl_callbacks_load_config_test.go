package rootcoord

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/fieldmaskpb"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	catalogkv "github.com/milvus-io/milvus/internal/metastore/kv/queryview"
	imocks "github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/views/coord/loadmgr"
	"github.com/milvus-io/milvus/internal/views/coord/loadmgr/loadmgrtest"
	qvresource "github.com/milvus-io/milvus/internal/views/coord/resource"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/messagespb"
	"github.com/milvus-io/milvus/pkg/v3/proto/proxypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/rootcoordpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message/ce"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/tsoutil"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func TestAlterCallbacksApplyLoadConfigDirectly(t *testing.T) {
	for _, database := range []bool{false, true} {
		name := "collection"
		if database {
			name = "database"
		}
		t.Run(name, func(t *testing.T) {
			for _, p := range []*mockey.Mocker{
				mockey.Mock((*MetaTable).AlterCollection).Return(nil).Build(),
				mockey.Mock((*MetaTable).AlterDatabase).Return(nil).Build(),
				mockey.Mock((*DDLCallback).ExpireCaches).Return(nil).Build(),
			} {
				t.Cleanup(func() { p.UnPatch() })
			}
			store, err := loadmgr.RecoverLoadConfigStore(t.Context(), loadmgrtest.Dependencies(t))
			require.NoError(t, err)
			cfg := &loadmgr.LoadConfig{CollectionID: 1, PartitionIDs: []int64{10}, Replicas: []*loadmgr.ReplicaAssignment{{ReplicaID: 11, ResourceGroup: "rg"}}}
			require.NoError(t, store.Put(t.Context(), cfg))
			published := 0
			store.RegisterObserver(func(id int64, released bool) {
				require.EqualValues(t, 1, id)
				require.False(t, released)
				require.Len(t, store.GetConfig(id).Replicas, 2)
				published++
			})
			allocated := int64(11)
			for _, p := range []*mockey.Mocker{
				mockey.Mock((*testReplicaResources).ContainResourceGroup).Return(true).Build(),
				mockey.Mock((*testReplicaResources).AllocateReplicaID).To(func(*testReplicaResources, context.Context) (int64, error) {
					allocated++
					return allocated, nil
				}).Build(),
			} {
				t.Cleanup(func() { p.UnPatch() })
			}
			r := &qvresource.Resources{LoadConfigs: store, LoadManager: loadmgr.NewCollectionLoadManager(store, nil, &testReplicaResources{})}
			p := mockey.Mock(qvresource.Resource).Return(r).Build()
			t.Cleanup(func() { p.UnPatch() })
			// No MixCoord client or broadcaster is installed. The callbacks must
			// use the existing manager directly under their enclosing DDL guard.
			c := &DDLCallback{Core: &Core{meta: &MetaTable{}}}
			channel := funcutil.GetControlChannel("test")
			apply := func() error {
				if database {
					msg := message.NewAlterDatabaseMessageBuilderV2().WithHeader(&messagespb.AlterDatabaseMessageHeader{DbId: 1, DbName: "db"}).
						WithBody(&messagespb.AlterDatabaseMessageBody{AlterLoadConfig: &messagespb.AlterLoadConfigOfAlterDatabase{
							CollectionIds: []int64{1, 2}, ReplicaNumber: 2, ResourceGroups: []string{"rg"},
						}}).WithControlChannelBroadcast().MustBuildBroadcast()
					return c.alterDatabaseV1AckCallback(t.Context(), message.BroadcastResultAlterDatabaseMessageV2{
						Message: message.MustAsBroadcastAlterDatabaseMessageV2(msg), Results: map[string]*message.AppendResult{channel: {}},
					})
				}
				msg := message.NewAlterCollectionMessageBuilderV2().WithHeader(&messagespb.AlterCollectionMessageHeader{CollectionId: 1}).
					WithBody(&messagespb.AlterCollectionMessageBody{Updates: &messagespb.AlterCollectionMessageUpdates{
						AlterLoadConfig: &messagespb.AlterLoadConfigOfAlterCollection{ReplicaNumber: 2, ResourceGroups: []string{"rg"}},
					}}).WithControlChannelBroadcast().MustBuildBroadcast()
				return c.alterCollectionV2AckCallback(t.Context(), message.BroadcastResultAlterCollectionMessageV2{Message: message.MustAsBroadcastAlterCollectionMessageV2(msg)})
			}
			// A failed update is returned for a retry whatever its class: only the
			// check before it may decide that the placement is refused.
			var persistErr error
			catalog := catalogkv.NewCollectionLoadInfoCatalog(nil)
			failure := mockey.Mock(mockey.GetMethod(catalog, "Save")).To(func(context.Context, *viewpb.CollectionLoadConfig) error { return persistErr }).Build()
			t.Cleanup(func() { failure.UnPatch() })
			for _, persistErr = range []error{
				merr.WrapErrServiceUnavailableMsg("catalog unavailable"),
				merr.WrapErrParameterInvalidMsg("catalog refused"),
				merr.WrapErrResourceGroupNotFound("rg"),
			} {
				require.ErrorIs(t, apply(), persistErr)
				require.Len(t, store.GetConfig(1).Replicas, 1)
				require.Zero(t, published)
			}
			failure.UnPatch()
			require.NoError(t, apply())
			require.NoError(t, apply(), "callback replay is a no-op")
			require.Equal(t, 1, published)
			require.EqualValues(t, 15, allocated, "failed persistence may consume an ID; successful replay allocates none")
			require.Equal(t, []int64{10}, store.GetConfig(1).PartitionIDs)
			require.False(t, store.Contains(2), "ALTER must not load an unloaded collection")
		})
	}
}

// Dependency implementations are patched with mockey in each test.
type testReplicaResources struct{}

func (*testReplicaResources) AllocateReplicaID(context.Context) (int64, error) {
	panic("mock with mockey")
}

func (*testReplicaResources) ContainResourceGroup(context.Context, string) bool {
	panic("mock with mockey")
}

func mockReplicaConfigUpdate(t *testing.T, checkErr, updateErr error) {
	t.Helper()
	for _, p := range []*mockey.Mocker{
		mockey.Mock(qvresource.Resource).Return(&qvresource.Resources{LoadManager: &loadmgr.CollectionLoadManager{}}).Build(),
		mockey.Mock((*loadmgr.CollectionLoadManager).CheckReplicaConfig).Return(checkErr).Build(),
		mockey.Mock((*loadmgr.CollectionLoadManager).UpdateReplicaConfig).Return(updateErr).Build(),
	} {
		t.Cleanup(func() { p.UnPatch() })
	}
}

// placementTestCore is a core whose load manager is real, with the resource
// groups rg1, rg2 and rg3.
type placementTestCore struct {
	*Core
	groups []string
}

func newPlacementTestCore(t *testing.T, dbName string) *placementTestCore {
	t.Helper()
	c := &placementTestCore{Core: initStreamingSystemAndCore(t), groups: []string{"rg1", "rg2", "rg3"}}
	c.broker.(*mockBroker).ShowResourceGroupsFunc = func(context.Context) ([]string, error) { return c.groups, nil }
	resources := qvresource.Resource()
	resources.LoadManager = loadmgr.NewCollectionLoadManager(resources.LoadConfigs, nil, &testReplicaResources{})
	replicaID := int64(100)
	for _, p := range []*mockey.Mocker{
		mockey.Mock((*testReplicaResources).ContainResourceGroup).To(func(_ *testReplicaResources, _ context.Context, group string) bool {
			return slices.Contains(c.groups, group)
		}).Build(),
		mockey.Mock((*testReplicaResources).AllocateReplicaID).To(func(*testReplicaResources, context.Context) (int64, error) {
			replicaID++
			return replicaID, nil
		}).Build(),
	} {
		t.Cleanup(func() { p.UnPatch() })
	}
	status, err := c.CreateDatabase(t.Context(), &milvuspb.CreateDatabaseRequest{DbName: dbName})
	require.NoError(t, merr.CheckRPCCall(status, err))
	return c
}

func (c *placementTestCore) createCollection(t *testing.T, dbName, name string) int64 {
	t.Helper()
	schema, err := proto.Marshal(&schemapb.CollectionSchema{Name: name, Fields: []*schemapb.FieldSchema{{Name: "field1", DataType: schemapb.DataType_Int64}}})
	require.NoError(t, err)
	status, err := c.CreateCollection(t.Context(), &milvuspb.CreateCollectionRequest{DbName: dbName, CollectionName: name, Schema: schema})
	require.NoError(t, merr.CheckRPCCall(status, err))
	coll, err := c.meta.GetCollectionByName(t.Context(), dbName, name, typeutil.MaxTimestamp, false)
	require.NoError(t, err)
	return coll.CollectionID
}

// load places one replica in each of the listed groups.
func (c *placementTestCore) load(t *testing.T, collectionID int64, groups ...string) {
	t.Helper()
	cfg := &loadmgr.LoadConfig{CollectionID: collectionID, PartitionIDs: []int64{10}}
	for i, group := range groups {
		cfg.Replicas = append(cfg.Replicas, &loadmgr.ReplicaAssignment{ReplicaID: int64(i + 1), ResourceGroup: group})
	}
	require.NoError(t, qvresource.Resource().LoadConfigs.Put(t.Context(), cfg))
}

func (c *placementTestCore) requirePlacement(t *testing.T, collectionID int64, groups ...string) {
	t.Helper()
	var actual []string
	for _, replica := range qvresource.Resource().LoadConfigs.GetConfig(collectionID).Replicas {
		actual = append(actual, replica.ResourceGroup)
	}
	require.ElementsMatch(t, groups, actual)
}

func (c *placementTestCore) alterDatabase(dbName string, properties map[string]string, deleteKeys ...string) error {
	status, err := c.AlterDatabase(context.Background(), &rootcoordpb.AlterDatabaseRequest{
		DbName: dbName, Properties: common.NewKeyValuePairs(properties), DeleteKeys: deleteKeys,
	})
	return merr.CheckRPCCall(status, err)
}

func (c *placementTestCore) alterCollection(dbName, name string, properties map[string]string, deleteKeys ...string) error {
	status, err := c.AlterCollection(context.Background(), &milvuspb.AlterCollectionRequest{
		DbName: dbName, CollectionName: name, Properties: common.NewKeyValuePairs(properties), DeleteKeys: deleteKeys,
	})
	return merr.CheckRPCCall(status, err)
}

func TestAlterDatabaseRefusesPlacementThatDoesNotFit(t *testing.T) {
	for _, tc := range []struct {
		name       string
		properties map[string]string
		fitting    []string
		misfit     []string
	}{
		{"groups only", map[string]string{common.DatabaseResourceGroups: "rg1,rg2"}, []string{"rg1", "rg1"}, []string{"rg1"}},
		{"number only", map[string]string{common.DatabaseReplicaNumber: "3"}, []string{"rg1"}, []string{"rg1", "rg2"}},
		{"negative number", map[string]string{common.DatabaseReplicaNumber: "-1"}, nil, []string{"rg1"}},
		{"both", map[string]string{common.DatabaseReplicaNumber: "3", common.DatabaseResourceGroups: "rg1,rg2"}, nil, []string{"rg1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newPlacementTestCore(t, "db")
			fitting := c.createCollection(t, "db", "fitting")
			if tc.fitting != nil {
				c.load(t, fitting, tc.fitting...)
			}
			misfit := c.createCollection(t, "db", "misfit")
			c.load(t, misfit, tc.misfit...)

			err := c.alterDatabase("db", tc.properties)
			require.ErrorIs(t, err, merr.ErrParameterInvalid)
			require.ErrorContains(t, err, "collection misfit")
			require.ErrorContains(t, err, common.DatabaseReplicaNumber)
			require.ErrorContains(t, err, common.DatabaseResourceGroups)
			assertDatabaseReplicaNumber(t, t.Context(), c.Core, "db", 0)
			assertDatabaseResourceGroups(t, t.Context(), c.Core, "db", nil)
			c.requirePlacement(t, misfit, tc.misfit...)
			if tc.fitting != nil {
				c.requirePlacement(t, fitting, tc.fitting...)
			}

			// The advice in the error works.
			require.NoError(t, c.alterDatabase("db", map[string]string{common.DatabaseReplicaNumber: "2", common.DatabaseResourceGroups: "rg1,rg2"}))
			c.requirePlacement(t, misfit, "rg1", "rg2")
			if tc.fitting != nil {
				c.requirePlacement(t, fitting, "rg1", "rg2")
			}
		})
	}
}

func TestAlterDatabaseKeepsAcceptingRequestsThatChangeNoPlacement(t *testing.T) {
	c := newPlacementTestCore(t, "db")
	coll := c.createCollection(t, "db", "coll")
	// An unloaded collection refuses nothing.
	require.NoError(t, c.alterDatabase("db", map[string]string{common.DatabaseReplicaNumber: "2", common.DatabaseResourceGroups: "rg1,rg2"}))
	c.load(t, coll, "rg3")

	// The groups alone do not fit, but the value is already saved.
	require.NoError(t, c.alterDatabase("db", map[string]string{common.DatabaseResourceGroups: "rg1,rg2"}))
	require.NoError(t, c.alterDatabase("db", map[string]string{common.DatabaseForceDenyReadingKey: "true"}))
	require.NoError(t, c.alterDatabase("db", nil, common.DatabaseReplicaNumber))
	assertDatabaseReplicaNumber(t, t.Context(), c.Core, "db", 0)
	assertDatabaseResourceGroups(t, t.Context(), c.Core, "db", []string{"rg1", "rg2"})
	c.requirePlacement(t, coll, "rg3")
}

// Groups without a number are combined with the current replica number of each
// collection, not with the number saved on the database.
func TestAlterDatabaseDoesNotUseSavedReplicaNumber(t *testing.T) {
	c := newPlacementTestCore(t, "db")
	coll := c.createCollection(t, "db", "coll")
	require.NoError(t, c.alterDatabase("db", map[string]string{common.DatabaseReplicaNumber: "2", common.DatabaseResourceGroups: "rg1,rg2"}))
	c.load(t, coll, "rg1")

	require.ErrorIs(t, c.alterDatabase("db", map[string]string{common.DatabaseResourceGroups: "rg1,rg3"}), merr.ErrParameterInvalid)
	assertDatabaseReplicaNumber(t, t.Context(), c.Core, "db", 2)
	assertDatabaseResourceGroups(t, t.Context(), c.Core, "db", []string{"rg1", "rg2"})
	c.requirePlacement(t, coll, "rg1")
}

func TestAlterCollectionRefusesPlacementThatDoesNotFit(t *testing.T) {
	ctx := t.Context()
	c := newPlacementTestCore(t, "db")
	requireRefused := func(err error) {
		t.Helper()
		require.ErrorIs(t, err, merr.ErrParameterInvalid)
		require.ErrorContains(t, err, "collection coll")
		require.ErrorContains(t, err, common.CollectionReplicaNumber)
		require.ErrorContains(t, err, common.CollectionResourceGroups)
	}

	coll := c.createCollection(t, "db", "coll")
	c.load(t, coll, "rg1", "rg2")
	requireRefused(c.alterCollection("db", "coll", map[string]string{common.CollectionReplicaNumber: "3"}))
	assertReplicaNumber(t, ctx, c.Core, "db", "coll", 0)
	c.requirePlacement(t, coll, "rg1", "rg2")

	require.NoError(t, c.alterCollection("db", "coll", map[string]string{common.CollectionReplicaNumber: "2", common.CollectionResourceGroups: "rg1,rg3"}))
	c.requirePlacement(t, coll, "rg1", "rg3")

	// Without the saved number, the saved groups have to fit the current one.
	c.load(t, coll, "rg1")
	requireRefused(c.alterCollection("db", "coll", nil, common.CollectionReplicaNumber))
	assertReplicaNumber(t, ctx, c.Core, "db", "coll", 2)
	assertResourceGroups(t, ctx, c.Core, "db", "coll", []string{"rg1", "rg3"})
	c.requirePlacement(t, coll, "rg1")

	require.NoError(t, c.alterCollection("db", "coll", nil, common.CollectionReplicaNumber, common.CollectionResourceGroups))
	assertReplicaNumber(t, ctx, c.Core, "db", "coll", 0)
	c.requirePlacement(t, coll, "rg1")
}

func TestAlterCollectionAcceptsSavedGroupThatNoLongerExists(t *testing.T) {
	c := newPlacementTestCore(t, "db")
	coll := c.createCollection(t, "db", "coll")
	require.NoError(t, c.alterCollection("db", "coll", map[string]string{common.CollectionReplicaNumber: "2", common.CollectionResourceGroups: "rg1,rg2"}))
	c.load(t, coll, "rg3", "rg3")
	c.groups = []string{"rg1", "rg3"}

	require.NoError(t, c.alterCollection("db", "coll", nil, common.CollectionReplicaNumber))
	assertReplicaNumber(t, t.Context(), c.Core, "db", "coll", 0)
	c.requirePlacement(t, coll, "rg3", "rg3")
}

// Messages written before the check existed, or replicated from another
// cluster, can still carry a placement that does not fit.
func TestAlterCallbacksFinishWhenPlacementDoesNotFit(t *testing.T) {
	c := newPlacementTestCore(t, "db")
	misfit := c.createCollection(t, "db", "misfit")
	c.load(t, misfit, "rg1")
	fitting := c.createCollection(t, "db", "fitting")
	c.load(t, fitting, "rg1", "rg1")
	db, err := c.meta.GetDatabaseByName(t.Context(), "db", typeutil.MaxTimestamp)
	require.NoError(t, err)

	var expired []commonpb.MsgType
	proxy := newMockProxy()
	proxy.InvalidateCollectionMetaCacheFunc = func(_ context.Context, req *proxypb.InvalidateCollMetaCacheRequest) (*commonpb.Status, error) {
		expired = append(expired, req.GetBase().GetMsgType())
		return merr.Success(), nil
	}
	c.proxyClientManager.GetProxyClients().Insert(TestProxyID, proxy)
	callback := &DDLCallback{Core: c.Core}
	channel := funcutil.GetControlChannel("test")
	results := map[string]*message.AppendResult{channel: {TimeTick: tsoutil.ComposeTSByTime(time.Now().Add(time.Minute))}}

	// The second message fits the shape of the two replicas, but one of its
	// groups was dropped.
	for _, groups := range [][]string{{"rg1", "rg2"}, {"rg1", "dropped"}} {
		expired = nil
		databaseMsg := message.NewAlterDatabaseMessageBuilderV2().
			WithHeader(&messagespb.AlterDatabaseMessageHeader{DbId: db.ID, DbName: "db"}).
			WithBody(&messagespb.AlterDatabaseMessageBody{
				Properties:      []*commonpb.KeyValuePair{{Key: common.DatabaseResourceGroups, Value: strings.Join(groups, ",")}},
				AlterLoadConfig: &messagespb.AlterLoadConfigOfAlterDatabase{CollectionIds: []int64{misfit, fitting}, ResourceGroups: groups},
			}).
			WithBroadcast([]string{channel}).
			MustBuildBroadcast()
		require.NoError(t, callback.alterDatabaseV1AckCallback(t.Context(), message.BroadcastResultAlterDatabaseMessageV2{
			Message: message.MustAsBroadcastAlterDatabaseMessageV2(databaseMsg), Results: results,
		}))
		assertDatabaseResourceGroups(t, t.Context(), c.Core, "db", groups)
		c.requirePlacement(t, misfit, "rg1")
		c.requirePlacement(t, fitting, "rg1", "rg2")
		require.Equal(t, []commonpb.MsgType{commonpb.MsgType_AlterDatabase}, expired)
	}

	// The cleanup of dropped field indexes still runs after the refused placement.
	mixCoord := imocks.NewMixCoord(t)
	mixCoord.EXPECT().DescribeIndex(mock.Anything, mock.Anything).
		Return(&indexpb.DescribeIndexResponse{Status: merr.Status(merr.WrapErrIndexNotFound("idx"))}, nil).Once()
	c.mixCoord = mixCoord
	collectionMsg := message.NewAlterCollectionMessageBuilderV2().
		WithHeader(&messagespb.AlterCollectionMessageHeader{
			DbId: db.ID, CollectionId: misfit, DroppedFieldIds: []int64{101},
			UpdateMask: &fieldmaskpb.FieldMask{Paths: []string{message.FieldMaskCollectionProperties}},
			CacheExpirations: ce.NewBuilder().WithLegacyProxyCollectionMetaCache(
				ce.OptLPCMDBName("db"), ce.OptLPCMCollectionName("misfit"),
				ce.OptLPCMCollectionID(misfit), ce.OptLPCMMsgType(commonpb.MsgType_AlterCollection),
			).Build(),
		}).
		WithBody(&messagespb.AlterCollectionMessageBody{Updates: &messagespb.AlterCollectionMessageUpdates{
			Properties:      []*commonpb.KeyValuePair{{Key: common.CollectionResourceGroups, Value: "rg1,rg2"}},
			AlterLoadConfig: &messagespb.AlterLoadConfigOfAlterCollection{ResourceGroups: []string{"rg1", "rg2"}},
		}}).
		WithBroadcast([]string{channel}).
		MustBuildBroadcast()
	require.NoError(t, callback.alterCollectionV2AckCallback(t.Context(), message.BroadcastResultAlterCollectionMessageV2{
		Message: message.MustAsBroadcastAlterCollectionMessageV2(collectionMsg), Results: results,
	}))
	assertResourceGroups(t, t.Context(), c.Core, "db", "misfit", []string{"rg1", "rg2"})
	c.requirePlacement(t, misfit, "rg1")
	require.Equal(t, []commonpb.MsgType{commonpb.MsgType_AlterDatabase, commonpb.MsgType_AlterCollection}, expired)
}
