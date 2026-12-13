#!/usr/bin/env bash
# CPU-only checks on alvin-desktop: no GPU, no hold, the live service untouched. Run from the project folder there:
#   bash tests/run_cpu.sh
set -uo pipefail
cd "$(dirname "$0")/.."
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
PY=/f/comfyui/venv/Scripts/python.exe
PORT=25190
export PYTHONIOENCODING=utf-8
fail=0
t() { local name=$1; shift; if "$@" > "build/t-$name.log" 2>&1; then echo "PASS $name"; else echo "FAIL $name (build/t-$name.log)"; fail=1; fi; }
mapfile -t ARGS < <(tr -d '\r' < tests/golden/llama-gpu.args)
SARGS=("${ARGS[@]}"); for i in "${!SARGS[@]}"; do [ "${SARGS[i]}" = --port ] && SARGS[i+1]=$PORT; done

t check-model build/q4e.exe check-model -m $M
t live-args build/q4e.exe "${ARGS[@]}" --dry-run
t np2-refused bash -c '! build/q4e.exe "$@" -np 2 --dry-run' _ "${ARGS[@]}"
t unknown-flag-refused bash -c '! build/q4e.exe "$@" --bogus --dry-run' _ "${ARGS[@]}"

Q4E_TEST_LOAD_DELAY_MS=1500 build/q4e.exe "${SARGS[@]}" > build/serve.log 2>&1 &
pid=$!
codes="" c=000
sleep 0.3  # past bind, inside the 1.5 s test delay. Polling a closed port costs ~2 s per try on Windows.
for _ in $(seq 1 100); do
  kill -0 $pid 2>/dev/null || break
  c=$(curl -s --max-time 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health); codes="$codes $c"
  [ "$c" = 200 ] && break; sleep 0.02
done
echo "health codes:$codes" > build/health-codes.log
t health-503-then-200 bash -c "echo '$codes' | grep -q 503 && [ '$c' = 200 ]"
t not-found-json bash -c "curl -s http://127.0.0.1:$PORT/nope | grep -q not_found_error"
t models-id bash -c "curl -s http://127.0.0.1:$PORT/v1/models | grep -q 'Qwen4-35B-A3B-abliterated'"
t probe-buffers $PY -I tests/buffers.py build/serve.log
taskkill //F //PID "$(cat /proc/$pid/winpid)" > /dev/null 2>&1; wait $pid 2>/dev/null

t dequant $PY -I tests/dequant_check.py $M build/q4e_test.exe
cat build/t-dequant.log
[ $fail = 0 ] && echo "run_cpu: PASS" || echo "run_cpu: FAIL"
exit $fail
