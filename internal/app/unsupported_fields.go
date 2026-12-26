package app

import (
	"strings"
	"sync"
)

// Learned unsupported top-level request fields, keyed by
// surface|endpoint|model. Some upstream models reject hint fields that
// opencode2api itself injects (e.g. prompt_cache_retention from config)
// or that downstream clients send. Instead of hardcoding model names,
// the first upstream 400 naming the field teaches us: strip it, retry
// once, and never send it to that model again in this process.
var learnedUnsupportedFields sync.Map // string -> map[string]bool (guarded by learnedUnsupportedMu)
var learnedUnsupportedMu sync.Mutex

// neverStripFields are semantic request fields: dropping them would
// change what the request means, so an upstream complaint about them
// must surface to the caller instead of being silently "fixed".
var neverStripFields = map[string]bool{
	"model": true, "messages": true, "input": true, "prompt": true,
	"stream": true, "tools": true, "tool_choice": true, "system": true,
	"instructions": true, "previous_response_id": true,
	"response_format": true, "reasoning": true, "max_tokens": true,
	"max_completion_tokens": true, "max_output_tokens": true,
	"functions": true, "function_call": true, "text": true,
	"thinking": true, "conversation": true, "metadata": true,
	// Sampling / output-shaping parameters the caller chose explicitly.
	"temperature": true, "top_p": true, "top_k": true, "stop": true,
	"seed": true, "presence_penalty": true, "frequency_penalty": true,
	"logit_bias": true, "logprobs": true, "top_logprobs": true,
	"parallel_tool_calls": true, "service_tier": true, "store": true,
	"truncation": true, "modalities": true, "audio": true, "n": true,
	"stop_sequences": true, "tool_resources": true,
	"reasoning_effort": true, "output_config": true, "include": true,
	"background": true, "max_tool_calls": true, "context_management": true,
	"verbosity": true, "web_search_options": true, "prediction": true,
	"user": true, "safety_identifier": true,
}

func unsupportedFieldsKey(surface, endpointSubpath, modelID string) string {
	return surface + "|" + strings.Trim(endpointSubpath, "/") + "|" + modelID
}

func validStrippableField(f string) bool {
	if len(f) < 2 || len(f) > 64 || neverStripFields[f] {
		return false
	}
	allDigits := true
	for i := 0; i < len(f); i++ {
		c := f[i]
		if c < '0' || c > '9' {
			allDigits = false
		}
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	return !allDigits
}

// parseUnsupportedFields extracts field names from upstream 400 bodies
// like "Unsupported request field(s): prompt_cache_retention",
// "Unsupported parameter: 'max_tokens'", "Unknown parameter: foo".
// Only the leading comma-separated list after the marker counts; prose
// after it ("Supported parameters are: ...") is never learned.
func parseUnsupportedFields(body []byte) []string {
	if len(body) > 64*1024 {
		body = body[:64*1024]
	}
	text := string(body)
	lower := strings.ToLower(text)
	markers := []string{
		"unsupported request field(s):",
		"unsupported request fields:",
		"unsupported request field:",
		"unsupported parameter:",
		"unsupported field:",
		"unknown parameter:",
		"unknown field:",
		"unrecognized request argument supplied:",
		"unrecognized parameter:",
	}
	var out []string
	seen := map[string]bool{}
	for _, m := range markers {
		from := 0
		for {
			pos := strings.Index(lower[from:], m)
			if pos < 0 {
				break
			}
			start := from + pos + len(m)
			rest := text[start:]
			if len(rest) > 512 {
				rest = rest[:512]
			}
			i := 0
			first := true
			for i < len(rest) {
				for i < len(rest) && (rest[i] == ' ' || rest[i] == '\t') {
					i++
				}
				quoted := i < len(rest) && (rest[i] == '\'' || rest[i] == '`' || rest[i] == '"')
				if quoted {
					i++
				}
				fstart := i
				for i < len(rest) && isFieldNameByte(rest[i]) {
					i++
				}
				if i == fstart {
					break
				}
				f := rest[fstart:i]
				nested := i < len(rest) && rest[i] == '.'
				fieldLike := first || quoted || strings.ContainsAny(f, "_-")
				if !nested && fieldLike && validStrippableField(f) && !seen[f] {
					seen[f] = true
					out = append(out, f)
					if len(out) >= 16 {
						return out
					}
				}
				if quoted {
					if i < len(rest) && (rest[i] == '\'' || rest[i] == '`' || rest[i] == '"') {
						i++
					} else {
						break
					}
				}
				for i < len(rest) && (rest[i] == ' ' || rest[i] == '\t') {
					i++
				}
				first = false
				if i < len(rest) && rest[i] == ',' {
					i++
					continue
				}
				break
			}
			from = start
		}
	}
	return out
}

func isFieldNameByte(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-'
}

// stripLearnedUnsupportedFields removes previously learned fields for
// this model from bodyMap before the first attempt.
func stripLearnedUnsupportedFields(key string, bodyMap map[string]any) []string {
	learnedUnsupportedMu.Lock()
	defer learnedUnsupportedMu.Unlock()
	v, ok := learnedUnsupportedFields.Load(key)
	if !ok {
		return nil
	}
	var removed []string
	for f := range v.(map[string]bool) {
		if _, exists := bodyMap[f]; exists {
			delete(bodyMap, f)
			removed = append(removed, f)
		}
	}
	return removed
}

// learnAndStripUnsupportedFields parses a 400 body, removes any named
// strippable fields present in bodyMap, remembers them for this model,
// and returns what was removed (empty = nothing to retry for).
func learnAndStripUnsupportedFields(key string, bodyMap map[string]any, errBody []byte) []string {
	fields := parseUnsupportedFields(errBody)
	if len(fields) == 0 {
		return nil
	}
	var removed []string
	for _, f := range fields {
		if _, exists := bodyMap[f]; exists {
			delete(bodyMap, f)
			removed = append(removed, f)
		}
	}
	if len(removed) == 0 {
		return nil
	}
	learnedUnsupportedMu.Lock()
	defer learnedUnsupportedMu.Unlock()
	set := map[string]bool{}
	if v, ok := learnedUnsupportedFields.Load(key); ok {
		set = v.(map[string]bool)
	}
	for _, f := range removed {
		set[f] = true
	}
	learnedUnsupportedFields.Store(key, set)
	return removed
}
