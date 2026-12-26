package app

import "testing"

func TestUnsupportedFields_Parse(t *testing.T) {
	cases := []struct {
		body string
		want []string
	}{
		{`{"error":{"message":"Upstream request failed: [invalid_request_error] Unsupported request field(s): prompt_cache_retention"}}`,
			[]string{"prompt_cache_retention"}},
		{`Unsupported parameter: 'foo_bar', 'baz-qux'. Supported parameters are: tools, model`,
			[]string{"foo_bar", "baz-qux"}},
		{`Unknown parameter: prompt_cache_key`, []string{"prompt_cache_key"}},
		// Semantic fields are never strippable.
		{`Unsupported request field(s): messages`, nil},
		{`Unsupported request field(s): max_tokens`, nil},
		{`Unsupported request field(s): temperature`, nil},
		{`Unsupported request field(s): reasoning_effort`, nil},
		{`Unsupported request field(s): output_config`, nil},
		// Nested paths are not top-level fields.
		{`Unsupported parameter: metadata.user_id`, nil},
		{`Model is unavailable.`, nil},
	}
	for _, c := range cases {
		got := parseUnsupportedFields([]byte(c.body))
		if len(got) != len(c.want) {
			t.Fatalf("parse(%q) = %v, want %v", c.body, got, c.want)
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Fatalf("parse(%q) = %v, want %v", c.body, got, c.want)
			}
		}
	}
}

func TestUnsupportedFields_LearnAndStrip(t *testing.T) {
	key := unsupportedFieldsKey("zen", "chat/completions", "test-model-learn")
	bodyMap := map[string]any{
		"model":                  "test-model-learn",
		"prompt_cache_retention": "24h",
		"messages":               []any{},
	}
	removed := learnAndStripUnsupportedFields(key, bodyMap,
		[]byte(`Unsupported request field(s): prompt_cache_retention`))
	if len(removed) != 1 || removed[0] != "prompt_cache_retention" {
		t.Fatalf("removed = %v", removed)
	}
	if _, ok := bodyMap["prompt_cache_retention"]; ok {
		t.Fatal("field not stripped")
	}
	// Learned: next request strips before sending.
	next := map[string]any{"prompt_cache_retention": "24h", "model": "test-model-learn"}
	if r := stripLearnedUnsupportedFields(key, next); len(r) != 1 {
		t.Fatalf("learned strip = %v", r)
	}
	if _, ok := next["prompt_cache_retention"]; ok {
		t.Fatal("learned field not stripped")
	}
	// Other models unaffected.
	other := map[string]any{"prompt_cache_retention": "24h"}
	if r := stripLearnedUnsupportedFields(
		unsupportedFieldsKey("zen", "chat/completions", "other-model"), other); len(r) != 0 {
		t.Fatalf("other model stripped: %v", r)
	}
	// Nothing present -> nothing learned, no retry signal.
	empty := map[string]any{"model": "x"}
	if r := learnAndStripUnsupportedFields(
		unsupportedFieldsKey("zen", "chat/completions", "empty-model"), empty,
		[]byte(`Unsupported request field(s): prompt_cache_retention`)); r != nil {
		t.Fatalf("empty removed = %v", r)
	}
}
