#!/usr/bin/env bash
set -euo pipefail
umask 077

# Strictly pin ONLY physical GPU 5 (RTX 4090) by exact UUID
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-4875de95-9eaf-8f9f-75cc-20dbd3ad7714
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0

HF_PY=/mnt/local2/wxy/envs/llamafactory/bin/python
VLLM_PY=/mnt/local2/wxy/envs/vllm024/bin/python
ROOT=/mnt/local2/wxy/structvoi_cleanroom_1224/structvoi_cleanroom

M_Q3_4B=/mnt/local2/wxy/models/Qwen3-4B-Instruct-2507
M_Q25_3B=/mnt/local2/wxy/models/Qwen2.5-3B-Instruct
M_Q3_17B=/mnt/local2/wxy/models/Qwen3-1.7B

cd "$ROOT"

BENCH="$1"          # cmb_multi | multirc | ptm_single | qampari
SOLVER_TAG="$2"     # qwen3_4b | qwen25_3b | qwen3_17b
VERIFIER_TAG="$3"   # qwen3_4b | qwen25_3b | qwen25_7b | internlm25_7b
TRACK="$4"          # track1 | track2 | track3
N_CALIB="${5:-400}"
N_DEV="${6:-300}"
N_TEST="${7:-800}"
K_SAMPLES="${8:-20}"

resolve_model() {
  case "$1" in
    qwen3_4b) echo "$M_Q3_4B" ;;
    qwen25_3b) echo "$M_Q25_3B" ;;
    qwen3_17b) echo "$M_Q3_17B" ;;
    *) echo "$1" ;;
  esac
}

SOLVER_PATH=$(resolve_model "$SOLVER_TAG")
VERIFIER_PATH=$(resolve_model "$VERIFIER_TAG")
RUN_DIR="$ROOT/runs/$BENCH/${SOLVER_TAG}_base"
TRACK_DIR="$ROOT/runs/$BENCH/${TRACK}_${SOLVER_TAG}_to_${VERIFIER_TAG}"
mkdir -p "$RUN_DIR" "$TRACK_DIR"

echo "================================================================"
echo "[GPU5] bench=$BENCH track=$TRACK solver=$SOLVER_TAG verifier=$VERIFIER_TAG"
echo "       splits=($N_CALIB/$N_DEV/$N_TEST) K=$K_SAMPLES"
nvidia-smi --query-gpu=index,name,uuid,memory.free,utilization.gpu --format=csv
echo "================================================================"

EV_ARG=""
EV_JSON="$ROOT/runs/$BENCH/track3_matched_evidence.json"
if [[ "$TRACK" == "track3" ]]; then
  if [[ ! -f "$EV_JSON" ]]; then
    echo "[STEP] Building leakage-audited Track III matched evidence via bge-m3..."
    "$HF_PY" scripts/gpu5_retrieve.py --benchmark "$BENCH" --top-k 3
  fi
  EV_ARG="--evidence-json $EV_JSON"
fi

# 1. Base Solver Sampling (K=20 + Greedy) — shared identically across tracks for same (bench, solver)
SAMPLES_JSONL="$RUN_DIR/samples.jsonl"
if [[ ! -f "$SAMPLES_JSONL" ]]; then
  echo "[STEP 1] Sampling K=$K_SAMPLES trajectories + greedy via vLLM..."
  "$VLLM_PY" scripts/gpu5_sample_and_active.py \
    --mode sample --benchmark "$BENCH" --model-path "$SOLVER_PATH" \
    --run-tag "${SOLVER_TAG}_base" --n-samples "$K_SAMPLES" \
    --n-calib "$N_CALIB" --n-dev "$N_DEV" --n-test "$N_TEST" \
    --gpu-mem-util 0.68
fi

# 2. SEVRA Whole-Answer Active Verification (same evidence E(x) in Track 3!)
SEVRA_JSONL="$TRACK_DIR/sevra_active.jsonl"
if [[ ! -f "$SEVRA_JSONL" ]]; then
  echo "[STEP 2] Running SEVRA whole-answer active verification via vLLM..."
  "$VLLM_PY" scripts/gpu5_sample_and_active.py \
    --mode active_sevra --benchmark "$BENCH" --model-path "$SOLVER_PATH" \
    --run-tag "${TRACK}_${SOLVER_TAG}_to_${VERIFIER_TAG}" \
    --base-samples-jsonl "$SAMPLES_JSONL" \
    --n-calib "$N_CALIB" --n-dev "$N_DEV" --n-test "$N_TEST" \
    --gpu-mem-util 0.68 $EV_ARG
fi

# 3. Full-Strong-Solver Baseline (for Track 2 cross-model comparison & Cheap-Check-Strong)
STRONG_JSONL=""
if [[ "$TRACK" == "track2" ]]; then
  STRONG_DIR="$ROOT/runs/$BENCH/${VERIFIER_TAG}_strong_full"
  STRONG_JSONL="$STRONG_DIR/strong_full.jsonl"
  if [[ ! -f "$STRONG_JSONL" ]]; then
    echo "[STEP 3] Running Full-Strong-Solver baseline ($VERIFIER_TAG) via vLLM..."
    "$VLLM_PY" scripts/gpu5_sample_and_active.py \
      --mode strong_full --benchmark "$BENCH" --model-path "$VERIFIER_PATH" \
      --run-tag "${VERIFIER_TAG}_strong_full" \
      --n-calib "$N_CALIB" --n-dev "$N_DEV" --n-test "$N_TEST" \
      --gpu-mem-util 0.68
  fi
fi

# 4. True KV-Cache Prefix-Sharing Bidirectional Polarity Atomic Probing (HF PyTorch BF16)
PROBES_JSONL="$TRACK_DIR/probes.jsonl"
if [[ ! -f "$PROBES_JSONL" ]]; then
  echo "[STEP 4] Running KV-Cache prefix-sharing atomic probes ($VERIFIER_TAG)..."
  EXTRA_PROBE_FLAGS=""
  if [[ "$TRACK" == "track3" && "$BENCH" == "ptm_single" ]]; then
    EXTRA_PROBE_FLAGS="--include-retrieved-atoms"
  fi
  "$HF_PY" scripts/gpu5_probe.py \
    --benchmark "$BENCH" --verifier-model-path "$VERIFIER_PATH" \
    --base-samples-jsonl "$SAMPLES_JSONL" --out-jsonl "$PROBES_JSONL" \
    --n-calib "$N_CALIB" --n-dev "$N_DEV" --n-test "$N_TEST" \
    $EV_ARG $EXTRA_PROBE_FLAGS
fi

# 5. Clean-Room Calibration + Sealed Blind Evaluation
OUT_JSON="$TRACK_DIR/sealed_eval_report.json"
echo "[STEP 5] Running Clean-Room Calibration & Sealed Blind Evaluation..."
STRONG_FLAG=""
if [[ -n "$STRONG_JSONL" && -f "$STRONG_JSONL" ]]; then
  STRONG_FLAG="--strong-jsonl $STRONG_JSONL"
fi
"$HF_PY" scripts/gpu5_evaluate.py \
  --benchmark "$BENCH" \
  --samples-jsonl "$SAMPLES_JSONL" \
  --probes-jsonl "$PROBES_JSONL" \
  --sevra-jsonl "$SEVRA_JSONL" \
  $STRONG_FLAG \
  --out-json "$OUT_JSON" \
  --k-base 10 --max-steps 3

echo "[DONE] Completed $BENCH / $TRACK ($SOLVER_TAG -> $VERIFIER_TAG) -> $OUT_JSON"
