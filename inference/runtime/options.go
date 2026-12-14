package runtime

import "os"

// RuntimeOptions holds typed execution and diagnostic flags for ModelRuntime.
// Call DefaultRuntimeOptionsFromEnv() once at initialization instead of querying
// os.Getenv on hot per-token / per-layer decode paths.
type RuntimeOptions struct {
	KVFP32         bool // Force FP32 KV cache instead of FP16 (VEXEL_KV_FP32=1)
	DisableMmap    bool // Disable zero-copy mmap weight loading (VEXEL_NO_MMAP=1)
	DisableScratch bool // Disable GPU scratch bump allocator (VEXEL_NO_SCRATCH=1)
	GPUProfile     bool // Disable command-buffer batching for per-kernel profiling (VEXEL_GPU_PROFILE=1)
	DecodeTiming   bool // Collect per-stage decode timing stats (VEXEL_DECODE_TIMING=1)
	DebugDecode    bool // Verbose per-layer activation/logit dumps (DEBUG_DECODE=1)
	DebugMatMul    bool // Verbose matmul dispatch tracing (DEBUG_MATMUL=1)
}

// DefaultRuntimeOptionsFromEnv reads runtime options from environment variables once.
func DefaultRuntimeOptionsFromEnv() RuntimeOptions {
	return RuntimeOptions{
		KVFP32:         os.Getenv("VEXEL_KV_FP32") == "1",
		DisableMmap:    os.Getenv("VEXEL_NO_MMAP") == "1",
		DisableScratch: os.Getenv("VEXEL_NO_SCRATCH") == "1",
		GPUProfile:     os.Getenv("VEXEL_GPU_PROFILE") == "1",
		DecodeTiming:   os.Getenv("VEXEL_DECODE_TIMING") == "1",
		DebugDecode:    os.Getenv("DEBUG_DECODE") == "1",
		DebugMatMul:    os.Getenv("DEBUG_MATMUL") == "1",
	}
}
