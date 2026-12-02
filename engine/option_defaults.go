package engine

import (
	"fmt"
	"strconv"
	"strings"
)

// Defaults are generated from the strength ledger, separately from the search
// implementation. An empty ledger preserves the defaults declared by each option.
func init() {
	for i := range TunableSearchParams {
		p := &TunableSearchParams[i]
		if value, ok := acceptedOptionDefaults[p.Name]; ok {
			p.Def = value
			*p.Ptr = value
		}
	}
	if reportEmbeddedNetSHA256 {
		if err := applyCandidateDefaults(candidateProfile); err != nil {
			panic(err)
		}
	}
}

func applyCandidateDefaults(profile string) error {
	params := make(map[string]*TunableParam, len(TunableSearchParams))
	for i := range TunableSearchParams {
		param := &TunableSearchParams[i]
		params[strings.ToLower(param.Name)] = param
	}
	values := make(map[*TunableParam]int)
	for i, line := range strings.Split(profile, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, raw, hasValue := strings.Cut(line, "=")
		param := params[strings.ToLower(strings.TrimSpace(name))]
		if !hasValue || param == nil {
			return fmt.Errorf("candidate profile line %d: expected a search option and value: %q", i+1, line)
		}
		if _, duplicate := values[param]; duplicate {
			return fmt.Errorf("candidate profile line %d: duplicate option %s", i+1, param.Name)
		}
		value, err := strconv.Atoi(strings.TrimSpace(raw))
		if err != nil || value < param.Min || value > param.Max {
			return fmt.Errorf("candidate profile line %d: %s expects an integer in [%d, %d]", i+1, param.Name, param.Min, param.Max)
		}
		values[param] = value
	}
	if len(values) == 0 {
		return fmt.Errorf("candidate profile contains no search options")
	}
	for param, value := range values {
		param.Def = value
		*param.Ptr = value
	}
	rebuildLMRTable()
	return nil
}
