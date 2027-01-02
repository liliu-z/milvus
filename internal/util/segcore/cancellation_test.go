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

package segcore

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCancellationGuard_Creation(t *testing.T) {
	ctx := context.Background()
	guard := NewCancellationGuard(ctx)

	assert.NotNil(t, guard)
	assert.NotNil(t, guard.Source())

	guard.Close()
}

func TestCancellationGuard_SourceNotNil(t *testing.T) {
	ctx := context.Background()
	guard := NewCancellationGuard(ctx)
	defer guard.Close()

	// Source should return a non-nil pointer
	source := guard.Source()
	assert.NotNil(t, source)
}

func TestCancellationGuard_CloseIsIdempotent(t *testing.T) {
	ctx := context.Background()
	guard := NewCancellationGuard(ctx)

	released := 0
	var release func(*CancellationGuard)
	patch := mockey.Mock((*CancellationGuard).releaseSource).Origin(&release).To(func(g *CancellationGuard) {
		released++
		release(g)
	}).Build()
	defer patch.UnPatch()

	guard.Close()
	guard.Close()
	require.Equal(t, 1, released)
}

// canceled reports whether the cancellation has reached the C source.
func canceled(guard *CancellationGuard) bool {
	select {
	case <-guard.done:
		return true
	default:
		return false
	}
}

func TestCancellationGuard_ContextCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	guard := NewCancellationGuard(ctx)
	require.False(t, canceled(guard))

	cancel()

	require.Eventually(t, func() bool { return canceled(guard) }, 5*time.Second, time.Millisecond)
	// Close should still work properly after context cancellation
	guard.Close()
}

func TestCancellationGuard_CloseBeforeContextCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	guard := NewCancellationGuard(ctx)

	// Close the guard before context is canceled
	guard.Close()

	// The released source must not be touched by a later cancellation.
	cancel()
	select {
	case <-guard.done:
		t.Fatal("cancellation used a released source")
	case <-time.After(20 * time.Millisecond):
	}
}

// Close must not release the source under a cancellation that is still running.
func TestCancellationGuard_CloseWaitsForCancellation(t *testing.T) {
	var nativeCancelReturned atomic.Bool
	started, resume := make(chan struct{}), make(chan struct{})
	var cancelSource func(*CancellationGuard)
	cancelPatch := mockey.Mock((*CancellationGuard).cancelSource).Origin(&cancelSource).To(func(g *CancellationGuard) {
		close(started)
		<-resume
		cancelSource(g)
		nativeCancelReturned.Store(true)
	}).Build()
	defer cancelPatch.UnPatch()
	released := make(chan bool, 1)
	var releaseSource func(*CancellationGuard)
	releasePatch := mockey.Mock((*CancellationGuard).releaseSource).Origin(&releaseSource).To(func(g *CancellationGuard) {
		released <- nativeCancelReturned.Load()
		releaseSource(g)
	}).Build()
	defer releasePatch.UnPatch()

	ctx, cancel := context.WithCancel(context.Background())
	guard := NewCancellationGuard(ctx)
	cancel()
	<-started
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		guard.Close()
	}()
	select {
	case <-closed:
		t.Fatal("Close returned while the native cancellation was running")
	case <-time.After(50 * time.Millisecond):
	}
	close(resume)
	<-closed
	require.True(t, <-released, "the source must be released after the native cancellation returned")
}

func TestCancellationGuard_ConcurrentAccess(t *testing.T) {
	ctx := context.Background()
	guard := NewCancellationGuard(ctx)

	var wg sync.WaitGroup
	// Multiple goroutines accessing Source() concurrently
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			source := guard.Source()
			assert.NotNil(t, source)
		}()
	}

	wg.Wait()
	guard.Close()
}

func TestCancellationGuard_WithTimeout(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	guard := NewCancellationGuard(ctx)

	// Wait for timeout to trigger
	time.Sleep(100 * time.Millisecond)

	// Close should still work properly after timeout
	guard.Close()
}

func TestCancellationGuard_ImmediateClose(t *testing.T) {
	ctx := context.Background()
	guard := NewCancellationGuard(ctx)

	// Immediately close after creation
	guard.Close()
}

func TestCancellationGuard_MultipleGuards(t *testing.T) {
	ctx := context.Background()

	// Create multiple guards from the same context
	guard1 := NewCancellationGuard(ctx)
	guard2 := NewCancellationGuard(ctx)
	guard3 := NewCancellationGuard(ctx)

	// Each guard should have its own source
	assert.NotNil(t, guard1.Source())
	assert.NotNil(t, guard2.Source())
	assert.NotNil(t, guard3.Source())

	// Close all guards
	guard1.Close()
	guard2.Close()
	guard3.Close()
}

func TestCancellationGuard_CancelledContext(t *testing.T) {
	// Create an already canceled context
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	guard := NewCancellationGuard(ctx)

	// Give the goroutine time to process
	time.Sleep(10 * time.Millisecond)

	// Should still be able to close properly
	guard.Close()
}
