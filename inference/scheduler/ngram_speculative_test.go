package scheduler

import (
	"reflect"
	"testing"
)

func TestNGramDrafter(t *testing.T) {
	d := NewNGramDrafter(2, 4, 6)

	// No match on short or unique sequence
	if got := d.Draft([]int{1, 2, 3, 4}, 6); got != nil {
		t.Fatalf("expected nil on unique sequence, got %v", got)
	}

	// Exact 3-gram match from prompt repeated later
	hist := []int{10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30}
	got := d.Draft(hist, 4)
	want := []int{40, 50, 60, 70}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("Draft = %v, want %v", got, want)
	}

	// Most recent match wins when n-gram occurs twice
	hist2 := []int{1, 2, 100, 101, 5, 1, 2, 200, 201, 6, 1, 2}
	got2 := d.Draft(hist2, 2)
	want2 := []int{200, 201}
	if !reflect.DeepEqual(got2, want2) {
		t.Fatalf("most recent Draft = %v, want %v", got2, want2)
	}

	// Longer n-gram preferred over shorter more-recent match
	hist3 := []int{7, 8, 9, 50, 51, 99, 8, 9, 60, 61, 7, 8, 9}
	got3 := d.Draft(hist3, 2)
	want3 := []int{50, 51}
	if !reflect.DeepEqual(got3, want3) {
		t.Fatalf("longest match Draft = %v, want %v", got3, want3)
	}
}
