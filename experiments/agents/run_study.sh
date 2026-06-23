#!/usr/bin/env bash
set -uo pipefail

_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$_SELF/../.." && pwd)}"
ACON_DIR="${ACON_DIR:-$REPO/experiments/agents/acon}"
APPWORLD="$ACON_DIR/experiments/appworld"
AGENTS="$REPO/experiments/agents"; CFG="$AGENTS/configs"; TIDS="${TIDS:-$AGENTS/task_ids}"
RESULTS="${RESULTS:-$REPO/results}"
PY="${PY:-$REPO/.venv/bin/python}"
MODEL="${MODEL:-openai/gpt-4.1-mini}"
DIRMODEL="${MODEL//\//_}"
SPLIT="${SPLIT:-test_normal}"
SEEDS="${SEEDS:-1 2 3}"
ARMS="${ARMS:-nocomp fifo acon_history lre}"
BUCKETS="${BUCKETS:-med hard}"
MAXITER="${MAXITER:-50}"
MAXTASKS="${MAXTASKS:-0}"   # 0 = all tasks; >0 caps each bucket AND the train split to the first N (quick runs)
MAXPAR="${MAXPAR:-8}"
SCORER_LR="$RESULTS/lre_model_lr_s90.joblib"
SCORER_GBT="$RESULTS/lre_model_gbt_s90.joblib"
mkdir -p "$RESULTS"

if [ -f "$REPO/.env" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  K="$(grep -E '^OPENROUTER_API_KEY=' "$REPO/.env" | cut -d= -f2- || true)"; [ -n "$K" ] && export OPENAI_API_KEY="$K"
fi
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://openrouter.ai/api/v1}"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

ids()   { if [ "$MAXTASKS" -gt 0 ] 2>/dev/null; then head -n "$MAXTASKS" "$TIDS/$1_ids.txt"; else cat "$TIDS/$1_ids.txt"; fi | tr '\n' ' '; }
nwords(){ printf '%s' "$1" | wc -w | tr -d ' '; }
outdir_of(){ echo "$APPWORLD/outputs/${DIRMODEL}_$1/$SPLIT"; }

preflight() {
  echo "## preflight"
  "$PY" -c "import appworld, lre, productive_agents" 2>/dev/null \
    || { echo "  FAIL: \$PY ($PY) must import appworld + lre + productive_agents."; exit 1; }
  [ -d "$APPWORLD/data" ] || { echo "  FAIL: no AppWorld data at $APPWORLD/data"; exit 1; }
  for b in $BUCKETS; do [ -f "$TIDS/${b}_ids.txt" ] || { echo "  FAIL: missing ${b}_ids.txt"; exit 1; }; done
  for a in $ARMS; do [ -f "$CFG/gpt-4.1-mini_${a}.yaml" ] || { echo "  FAIL: missing config '$a'"; exit 1; }; done
  [ -n "${OPENAI_API_KEY:-}" ] || { echo "  FAIL: OPENAI_API_KEY unset"; exit 1; }
  echo "  OK. PY=$PY  MODEL=$MODEL  BASE_URL=$OPENAI_BASE_URL"
}

prune_partial() {
  local d="$1"; [ -d "$d" ] || return 0
  find "$d" -maxdepth 1 -type d -name 'task_*' 2>/dev/null | while read -r t; do
    [ -f "$t/results.json" ] && [ -f "$t/env_history.json" ] || { echo "  prune partial: ${t##*/}"; rm -rf "$t"; }
  done
}

cost_note() {
  printf "  %s task-runs queued (paid).\n" "$1"
}

n_taskruns() {
  local per=0 b; for b in $BUCKETS; do per=$((per + $(nwords "$(ids "$b")"))); done
  echo $(( per * $(nwords "$ARMS") * $(nwords "$SEEDS") ))
}

run_unit() {
  local arm="$1" bucket="$2" seed="$3" bg="${4:-0}"
  local tag="${arm}_${bucket}_s${seed}" cfg="$CFG/gpt-4.1-mini_${arm}.yaml"
  local log="$RESULTS/run_${tag}.log"
  if [ "$arm" = lre ]; then
    cfg="$RESULTS/_run_lre.yaml"
    sed "s#^lre_model_path:.*#lre_model_path: \"$SCORER_LR\"#" "$CFG/gpt-4.1-mini_lre.yaml" > "$cfg"
  fi
  [ -f "$cfg" ] || { echo "  SKIP $tag: missing $cfg"; return 1; }
  if [ "$arm" = lre ] && [ ! -f "$SCORER_LR" ]; then echo "  SKIP $tag: LRE needs $SCORER_LR (run: train)"; return 1; fi
  prune_partial "$(outdir_of "$tag")"
  local tids; tids="$(ids "$bucket")"
  if [ "$bg" = 1 ]; then
    ( cd "$APPWORLD" && "$PY" run_all.py --split "$SPLIT" --model_name "$MODEL" --tag "$tag" \
        --co_config_path "$cfg" --max_iter "$MAXITER" --seed "$seed" --task_ids $tids ) >>"$log" 2>&1 &
    echo "  [bg pid $!] $tag -> ${log##*/}"
  else
    echo ">> $tag (foreground) -> ${log##*/}"
    ( cd "$APPWORLD" && "$PY" run_all.py --split "$SPLIT" --model_name "$MODEL" --tag "$tag" \
        --co_config_path "$cfg" --max_iter "$MAXITER" --seed "$seed" --task_ids $tids ) >>"$log" 2>&1
  fi
}

stage_smoke() {
  preflight
  local arm; [ -f "$SCORER_LR" ] && arm=lre || arm=fifo
  local tid; tid="$(head -1 "$TIDS/med_ids.txt" | tr -d '[:space:]')"
  echo "## smoke: 1 med task ($tid), arm=$arm (LIVE)"
  local tag="smoke_${arm}_s1" log="$RESULTS/run_smoke_${arm}_s1.log"
  ( cd "$APPWORLD" && "$PY" run_all.py --split "$SPLIT" --model_name "$MODEL" --tag "$tag" \
      --co_config_path "$CFG/gpt-4.1-mini_${arm}.yaml" --max_iter "$MAXITER" --seed 1 --task_ids "$tid" ) >>"$log" 2>&1
  local d; d="$(outdir_of "$tag")"
  "$PY" "$AGENTS/replay_eval.py" --outputs_dir "$d" --tag smoke_replay
  grep -qiE 'Unknown baseline strategy|Traceback' "$log" && { echo "  FAIL: see $log"; exit 1; } || echo "  OK: no error (branch+routing)"
  [ -f "$d/task_${tid}/tgc.json" ] && echo "  OK: tgc.json (path+replay)  -> SMOKE PASSED" || { echo "  FAIL: no tgc.json"; exit 1; }
}

stage_train() {
  preflight; echo "## train: nocomp rollouts -> scorer"
  cost_note "$(nwords "$(ids train_90)")"
  prune_partial "$APPWORLD/outputs/${DIRMODEL}_train/train"
  ( cd "$APPWORLD" && "$PY" run_all.py --split train --model_name "$MODEL" --tag train \
      --co_config_path "$CFG/gpt-4.1-mini_nocomp.yaml" --max_iter "$MAXITER" --seed 42 \
      --task_ids $(ids train_90) ) >>"$RESULTS/run_train.log" 2>&1
  "$PY" "$AGENTS/train_scorer.py" --outputs "$APPWORLD/outputs/${DIRMODEL}_train/train" --backend lr --out "$SCORER_LR"
  [ -f "$SCORER_LR" ] || { echo "  FAIL: scorer not produced"; exit 1; }
  echo "  scorer -> $SCORER_LR"
}

stage_arms() {
  preflight; echo "## arms (SEQUENTIAL): ARMS=[$ARMS] BUCKETS=[$BUCKETS] SEEDS=[$SEEDS]"
  cost_note "$(n_taskruns)"
  for a in $ARMS; do for s in $SEEDS; do for b in $BUCKETS; do run_unit "$a" "$b" "$s" 0 || true; done; done; done
  echo "  done -> score, report"
}

stage_launch() {
  preflight
  local units; units=$(( $(nwords "$ARMS") * $(nwords "$BUCKETS") * $(nwords "$SEEDS") ))
  echo "## launch (PARALLEL): $units jobs  ARMS=[$ARMS] BUCKETS=[$BUCKETS] SEEDS=[$SEEDS]"
  if [ "$units" -gt "$MAXPAR" ]; then
    echo "  !! $units > MAXPAR=$MAXPAR — OpenRouter RPM + CPU contention likely. Narrow ARMS/BUCKETS/SEEDS,"
    echo "     or raise MAXPAR. (set FORCE=yes to launch anyway)"
    [ "${FORCE:-no}" = yes ] || return 1
  fi
  cost_note "$(n_taskruns)"
  for a in $ARMS; do for s in $SEEDS; do for b in $BUCKETS; do run_unit "$a" "$b" "$s" 1 || true; done; done; done
  echo "  $units jobs launched. Waiting (monitor: bash run_study.sh status ; tail -f $RESULTS/run_*.log)..."
  wait; echo "  all done -> score, report"
}

stage_score() {
  preflight; echo "## score: replay_eval per (arm,bucket,seed)"
  for a in $ARMS; do for s in $SEEDS; do for b in $BUCKETS; do
    local d; d="$(outdir_of "${a}_${b}_s${s}")"
    [ -d "$d" ] && "$PY" "$AGENTS/replay_eval.py" --outputs_dir "$d" --tag "rescore_${a}_${b}_s${s}" || true
  done; done; done
}

stage_report() {
  "$PY" "$AGENTS/report.py" --base "$APPWORLD/outputs" --model "$MODEL" --split "$SPLIT" \
    --arms "$(echo $ARMS | tr ' ' ',')" --seeds "$(echo $SEEDS | tr ' ' ',')" \
    --buckets "$(echo $BUCKETS | tr ' ' ',')" --save "$RESULTS/summaries/agent_report.json"
}

stage_status() {
  echo "## status (done/total, scored) per unit"
  for a in $ARMS; do for s in $SEEDS; do for b in $BUCKETS; do
    local tag="${a}_${b}_s${s}" d; d="$(outdir_of "${a}_${b}_s${s}")"
    local total done=0 tgc=0; total=$(nwords "$(ids "$b")")
    [ -d "$d" ] && done=$(find "$d" -name results.json 2>/dev/null | wc -l | tr -d ' ')
    [ -d "$d" ] && tgc=$(find "$d" -name tgc.json 2>/dev/null | wc -l | tr -d ' ')
    printf "  %-28s %3s/%-3s done  %3s scored\n" "$tag" "$done" "$total" "$tgc"
  done; done; done
}

stage_robustness() {
  preflight
  ls "$APPWORLD/outputs/${DIRMODEL}_train/train/task_"*/appworld_trajectory.json >/dev/null 2>&1 \
    || { echo "  need train rollouts first (run: train)"; exit 1; }
  "$PY" "$AGENTS/train_scorer.py" --outputs "$APPWORLD/outputs/${DIRMODEL}_train/train" --backend gbt --out "$SCORER_GBT"
  local gcfg="$RESULTS/_lre_gbt.yaml"
  sed "s#^lre_model_path:.*#lre_model_path: \"$SCORER_GBT\"#" "$CFG/gpt-4.1-mini_lre.yaml" > "$gcfg"
  echo "## robustness: LRE-GBT on robustness12"; cost_note 12
  local tag="lre_gbt_s1"
  ( cd "$APPWORLD" && "$PY" run_all.py --split "$SPLIT" --model_name "$MODEL" --tag "$tag" \
      --co_config_path "$gcfg" --max_iter "$MAXITER" --seed 1 --task_ids $(tr '\n' ' ' < "$TIDS/robustness12.txt") ) >>"$RESULTS/run_${tag}.log" 2>&1
  "$PY" "$AGENTS/replay_eval.py" --outputs_dir "$(outdir_of "$tag")" --tag rescore_gbt || true
}

case "${1:-help}" in
  preflight)  preflight ;;
  smoke)      stage_smoke ;;
  train)      stage_train ;;
  run)        run_unit "$2" "$3" "$4" 0 ;;
  bg)         run_unit "$2" "$3" "$4" 1; wait ;;
  arms)       stage_arms ;;
  launch)     stage_launch ;;
  score)      stage_score ;;
  report)     stage_report ;;
  status)     stage_status ;;
  robustness) stage_robustness ;;
  all)        stage_train && stage_arms && stage_score && stage_report ;;
  *)          sed -n '2,20p' "$0" ;;
esac
