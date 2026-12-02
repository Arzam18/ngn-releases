//go:build amd64 && !purego && !race

#include "textflag.h"

TEXT ·prefetchTTRecord(SB), NOSPLIT, $0-8
	MOVQ record+0(FP), AX
	PREFETCHT0 (AX)
	RET
