package scheduler_test

import (
	"testing"
	"vexel/inference/scheduler"
)

func TestSequenceStreaming(t *testing.T) {
	seq := scheduler.NewSequence(1, "Test")
	
	// Channel should be initialized
	if seq.TokenChan() == nil {
		t.Error("Sequence TokenChan is nil")
	}
	
	// Simulate scheduler pushing a token
	go func() {
		seq.PushToken(123, "Hello")
		seq.Close()
	}()

	// Consume
	token := <-seq.TokenChan()
	if token.ID != 123 || token.Text != "Hello" {
		t.Errorf("Expected {123, 'Hello'}, got %+v", token)
	}
	// Check close
	_, ok := <-seq.TokenChan()
	if ok {
		t.Error("Channel should be closed")
	}
}
