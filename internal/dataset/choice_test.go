package dataset

import (
	"os"
	"path/filepath"
	"regexp"
	"testing"
)

// TestGpqaGoldLetterTracksCorrectOption verifies that after the seeded option
// shuffle, the recorded gold letter still marks the correct option in the
// rendered prompt.
func TestGpqaGoldLetterTracksCorrectOption(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "gpqa.csv")
	csv := "Question,Correct Answer,Incorrect Answer 1,Incorrect Answer 2,Incorrect Answer 3\n" +
		"Which planet is largest?,Jupiter,Mars,Venus,Pluto\n" +
		"Which gas is noble?,Argon,Neon,Krypton,Xenon\n"
	if err := os.WriteFile(path, []byte(csv), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, seed := range []int64{0, 1, 7, 424242} {
		ds, err := NewGpqa(path, seed)
		if err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		g, ok := ds.(*gpqaSuite)
		if !ok {
			t.Fatalf("seed %d: unexpected concrete type %T", seed, ds)
		}
		if g.Len() != 2 {
			t.Fatalf("seed %d: len %d, want 2", seed, g.Len())
		}
		optRe := regexp.MustCompile(`(?m)^([A-D])\) ([^\n]+)$`)
		for i := 0; i < g.Len(); i++ {
			prompt := g.PromptAt(i)
			gold := g.ExpectedAt(i)
			if len(gold) != 1 || gold[0] < 'A' || gold[0] > 'D' {
				t.Fatalf("seed %d question %d: gold %q is not a single letter", seed, i, gold)
			}
			want := g.shuffled[i][gold[0]-'A']
			var goldText string
			for _, m := range optRe.FindAllStringSubmatch(prompt, -1) {
				if m[1] == gold {
					goldText = m[2]
				}
			}
			if goldText == "" {
				t.Fatalf("seed %d question %d: gold %s matches no option line", seed, i, gold)
			}
			if goldText != want {
				t.Fatalf("seed %d question %d: gold %s marks %q, want %q", seed, i, gold, goldText, want)
			}
		}
	}
}
