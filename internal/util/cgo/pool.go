package cgo

import (
	"runtime"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

var caller *cgoCaller

func initCaller(nodeID string) {
	// Search resizes must not change the shared limit for future creation and cleanup.
	chSize := max(1, paramtable.Get().QueryNodeCfg.SearchPoolSize.GetAsInt())
	caller = newCGOCaller(nodeID, chSize)
}

func newCGOCaller(nodeID string, limit int) *cgoCaller {
	return &cgoCaller{
		ch:            make(chan struct{}, limit),
		nodeID:        nodeID,
		queueDuration: metrics.CGOQueueDuration.WithLabelValues(nodeID),
		running:       metrics.RunningCgoCallTotal.WithLabelValues(nodeID),
	}
}

// getCGOCaller returns the cgoCaller instance.
func getCGOCaller() *cgoCaller {
	return caller
}

// cgoCaller is a limiter to restrict the number of concurrent cgo calls.
type cgoCaller struct {
	ch     chan struct{}
	nodeID string

	// Searching one segment makes several calls, so resolve their metrics once.
	queueDuration prometheus.Observer
	running       prometheus.Gauge
	durations     sync.Map // call name -> prometheus.Observer
}

// duration returns the CGODuration observer of name. Names are a few constants.
func (c *cgoCaller) duration(name string) prometheus.Observer {
	observer, ok := c.durations.Load(name)
	if !ok {
		observer, _ = c.durations.LoadOrStore(name, metrics.CGODuration.WithLabelValues(c.nodeID, name))
	}
	return observer.(prometheus.Observer)
}

// call calls the work function with a lock to restrict the number of concurrent cgo calls.
// it collect some metrics too.
func (c *cgoCaller) call(name string, work func()) {
	start := time.Now()
	c.ch <- struct{}{}
	queueTime := time.Since(start)
	c.queueDuration.Observe(queueTime.Seconds())

	runtime.LockOSThread()
	defer func() {
		runtime.UnlockOSThread()
		<-c.ch

		c.running.Dec()
		total := time.Since(start) - queueTime
		c.duration(name).Observe(total.Seconds())
	}()
	c.running.Inc()
	work()
}
