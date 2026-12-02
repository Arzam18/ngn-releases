//go:build !ngn_diag_sfnet || ngn_candidate

package engine

import "fmt"

const sf17Available = false
const sf17DefaultScalePct = "100"
const sf17FullNodeBudget = false

type sf17Network struct{}
type sf17Worker struct{}

func validateSF17Spec(EvalSpec) error {
	return fmt.Errorf("EvalSpec: sf17-layer-stack requires an ngn_diag_sfnet build without ngn_candidate")
}

func loadSF17Weights(EvalSpec, string) (*sf17Network, error) {
	return nil, validateSF17Spec(EvalSpec{})
}
func (*sf17Network) newWorker() *sf17Worker                    { return nil }
func (*sf17Network) scale() float64                            { return 1 }
func (*sf17Worker) reset(*Position)                            {}
func (*sf17Worker) prepare(*Position, Move) ngnn1Delta         { return ngnn1Delta{} }
func (*sf17Worker) push(int, ngnn1Delta, *Position)            {}
func (*sf17Worker) evaluate(int, *Position, float64, bool) int { return 0 }

func (*sf17Worker) raw(int, *Position) (int32, int32) { return 0, 0 }
