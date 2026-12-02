package engine

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

const uciEvaluatorHCE = "hce"

type uciEvaluatorDefaults struct {
	backend, file string
	useNNUE       bool
}
type uciEvaluatorConfig struct {
	backend, file string
	useNNUE       bool
	network       *NGNN1Network
	sf17          *sf17Network
	spec          *EvalSpec
	scalePct      float64
	sf17Post      bool
}

func newUCIEvaluatorConfig() uciEvaluatorConfig { return uciEvaluatorConfig{backend: uciEvaluatorHCE} }
func (c uciEvaluatorConfig) backendName() string {
	if c.useNNUE {
		if c.network != nil {
			return c.network.backendName()
		}
		if c.sf17 != nil {
			return evaluatorBackendName(evaluatorBackendSF17)
		}
	}
	return uciEvaluatorHCE
}

func (uci *UCIEngine) ConfigureStartupEvaluator(backend, path string) error {
	backend = strings.ToLower(strings.TrimSpace(backend))
	path = strings.TrimSpace(path)
	if backend != "" && backend != uciEvaluatorHCE {
		return fmt.Errorf("only hce is supported")
	}
	if path != "" && !strings.EqualFold(path, "<empty>") {
		return fmt.Errorf("external evaluator files are unsupported")
	}
	if err := uci.searcher.SelectHCEEvaluator(); err != nil {
		return err
	}
	uci.lifecycleMu.Lock()
	uci.evaluatorConfig = newUCIEvaluatorConfig()
	uci.startupDefaults = uciEvaluatorDefaults{backend: uciEvaluatorHCE}
	uci.researchEvaluatorLocked = true
	uci.lifecycleMu.Unlock()
	return nil
}

// ConfigureEmbeddedNNUEStartup selects the embedded network before Run. An empty,
// <empty> or <embedded> EvalFile reselects it, so GUIs that echo option defaults
// keep the network; UseNNUE=false still selects the HCE.
func (uci *UCIEngine) ConfigureEmbeddedNNUEStartup() error {
	network, err := LoadDefaultNet()
	if err != nil {
		return err
	}
	if err := uci.searcher.SelectNGNN1Evaluator(network); err != nil {
		return err
	}
	uci.lifecycleMu.Lock()
	uci.evaluatorConfig = uciEvaluatorConfig{backend: uciEvaluatorHCE, file: DefaultNetName, useNNUE: true, network: network}
	uci.startupDefaults = uciEvaluatorDefaults{backend: uciEvaluatorHCE, file: DefaultNetName, useNNUE: true}
	uci.embeddedNet = network
	uci.researchEvaluatorLocked = true
	uci.lifecycleMu.Unlock()
	return nil
}

func (uci *UCIEngine) evaluatorConfigSnapshot() uciEvaluatorConfig {
	uci.lifecycleMu.Lock()
	defer uci.lifecycleMu.Unlock()
	config := uci.evaluatorConfig
	if config.backend == "" {
		config.backend = uciEvaluatorHCE
	}
	return config
}

func (uci *UCIEngine) sendEvalOptionError(output io.Writer, format string, args ...interface{}) {
	uci.sendUCIMessage(output, fmt.Sprintf("info string error eval option: "+format, args...))
}

func (uci *UCIEngine) handleEvalBackendOption(value string, output io.Writer) {
	uci.sendEvalOptionError(output, "evaluator selection is locked to hce")
}
func (uci *UCIEngine) handleEvalFileOption(value string, output io.Writer) {
	uci.joinSearch(true)
	path := strings.TrimSpace(value)
	if strings.EqualFold(path, "<empty>") {
		path = ""
	}
	config := uci.evaluatorConfigSnapshot()
	uci.loadEvaluatorConfig(config, path, output)
}

func (uci *UCIEngine) handleEvalSpecOption(value string, output io.Writer) {
	path := strings.TrimSpace(value)
	var spec *EvalSpec
	var err error
	if path != "" && !strings.EqualFold(path, "<empty>") {
		var parsed EvalSpec
		parsed, err = loadEvalSpec(path)
		if err == nil {
			spec = &parsed
		}
	}
	// Staging a descriptor leaves the active weights alone.
	uci.lifecycleMu.Lock()
	previous := uci.evaluatorConfig.spec
	// On rejection, invalidate a staged NGP1 descriptor and retain legacy descriptors.
	if err == nil || (previous != nil && previous.Encoding == pairedEncoding) {
		uci.evaluatorConfig.spec = spec
	}
	uci.lifecycleMu.Unlock()
	if err != nil {
		uci.sendEvalOptionError(output, "%v", err)
	}
}

func (uci *UCIEngine) loadEvaluatorConfig(config uciEvaluatorConfig, path string, output io.Writer) {
	uci.lifecycleMu.Lock()
	embedded := uci.embeddedNet
	uci.lifecycleMu.Unlock()
	config.file, config.network, config.sf17 = path, nil, nil
	var err error
	if embedded != nil && (path == "" || strings.EqualFold(path, DefaultNetName)) {
		config.network, config.file = embedded, DefaultNetName
	} else if path != "" {
		if config.spec == nil {
			config.network, err = LoadNGNN1(path)
		} else {
			var net describedNet
			net, err = config.spec.loadWeights(path)
			config.network, config.sf17 = net.ngn, net.sf17
		}
		if err != nil && embedded != nil {
			config.network, config.file = embedded, DefaultNetName
		}
	}
	uci.lifecycleMu.Lock()
	uci.evaluatorConfig = config
	uci.lifecycleMu.Unlock()
	uci.applyNNUEConfig(config, output)
	if err != nil && embedded != nil {
		uci.sendEvalOptionError(output, "%v; using embedded network", err)
	} else if err != nil {
		uci.sendEvalOptionError(output, "%v; using hce", err)
	}
}

func (uci *UCIEngine) handleSF17Option(name, value string, output io.Writer) {
	value = strings.ToLower(strings.TrimSpace(value))
	config := uci.evaluatorConfigSnapshot()
	if name == "evalpost" {
		if value != "raw" && value != "sf17" {
			uci.sendEvalOptionError(output, "EvalPost expects raw or sf17")
			return
		}
		config.sf17Post = value == "sf17"
	} else {
		scale, err := strconv.ParseFloat(value, 64)
		if err != nil || math.IsNaN(scale) || scale <= 0 || scale > 10000 {
			uci.sendEvalOptionError(output, "EvalScalePct expects a percentage in (0, 10000]")
			return
		}
		config.scalePct = scale
	}
	uci.joinSearch(true)
	uci.lifecycleMu.Lock()
	uci.evaluatorConfig = config
	uci.lifecycleMu.Unlock()
	if config.useNNUE && config.sf17 != nil {
		uci.applyNNUEConfig(config, output)
	}
}

func (uci *UCIEngine) handleUseNNUEOption(value string, output io.Writer) {
	value = strings.ToLower(strings.TrimSpace(value))
	if value != "true" && value != "false" {
		uci.sendEvalOptionError(output, "UseNNUE expects true or false")
		return
	}
	uci.joinSearch(true)
	uci.lifecycleMu.Lock()
	uci.evaluatorConfig.useNNUE = value == "true"
	config := uci.evaluatorConfig
	uci.lifecycleMu.Unlock()
	uci.applyNNUEConfig(config, output)
	if config.useNNUE && config.network == nil && config.sf17 == nil {
		uci.sendEvalOptionError(output, "UseNNUE has no valid EvalFile; using hce")
	}
}

func (uci *UCIEngine) applyNNUEConfig(config uciEvaluatorConfig, output io.Writer) {
	var err error
	if config.useNNUE && config.sf17 != nil {
		scale := config.sf17.scale()
		if config.scalePct != 0 {
			scale = config.scalePct / 100
		}
		err = uci.searcher.selectSF17Evaluator(config.sf17, scale, config.sf17Post)
	} else if config.useNNUE && config.network != nil {
		err = uci.searcher.SelectNGNN1Evaluator(config.network)
	} else {
		err = uci.searcher.SelectHCEEvaluator()
	}
	if err != nil {
		uci.sendEvalOptionError(output, "%v", err)
	}
}

func (uci *UCIEngine) handleEvalDiagnostic(output io.Writer, showFile bool) {
	uci.joinSearch(true)
	score, backend, err := uci.searcher.EvaluateSelected(uci.position)
	if err != nil {
		uci.sendUCIMessage(output, fmt.Sprintf("info string error eval: %v", err))
		return
	}
	policy := "base-SearchSTM"
	if backend == EvaluatorBackendPairedName {
		policy = "raw-NGP1"
	}
	uci.sendUCIMessage(output, fmt.Sprintf(
		"info string eval backend %s score_cp %d pov side-to-move policy %s correction-history excluded",
		backend, score, policy,
	))
	if showFile && backend != uciEvaluatorHCE {
		uci.sendUCIMessage(output, "info string eval file "+uci.evaluatorConfigSnapshot().file)
	}
	if sf17Available && backend == evaluatorBackendName(evaluatorBackendSF17) {
		uci.searcher.sessionMu.Lock()
		// EvaluateSelected refreshed this root under the same UCI command.
		psqt, positional := uci.searcher.worker.evaluator.sf17.raw(0, uci.position)
		uci.searcher.sessionMu.Unlock()
		uci.sendUCIMessage(output, fmt.Sprintf("info string sf17 raw psqt %d positional %d", psqt, positional))
	}
}

func (uci *UCIEngine) ConfigureHCEStartup() error {
	if err := uci.ConfigureStartupEvaluator(uciEvaluatorHCE, ""); err != nil {
		return err
	}
	uci.lifecycleMu.Lock()
	uci.researchEvaluatorLocked = true
	uci.lifecycleMu.Unlock()
	return nil
}

func (uci *UCIEngine) researchEvaluatorIsLocked() bool {
	uci.lifecycleMu.Lock()
	defer uci.lifecycleMu.Unlock()
	return uci.researchEvaluatorLocked
}
