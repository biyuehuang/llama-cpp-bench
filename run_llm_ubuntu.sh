#!/usr/bin/env bash
set -u
set -o pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1

# ============================================================================
#  run_llm_358H_ubuntu.sh  --  llama.cpp (llama-server) 批量性能测试
#
#  用法：按需修改【1】【2】【3】，然后运行 ./run_llm_358H_ubuntu.sh。
#  每个场景：启动 llama-server -> 等待 /health -> llm_bench.py -> 停止服务。
#  全部场景结束后，合并 reports/<平台>/ 下的历史及本次 CSV。
#
#  输出：
#    reports/<平台>/*.csv / *.html           每个场景的结果
#    reports/<平台>_summary.xlsx / .html     合并报告
#    bench_logs/<平台>_<场景>_*_server.log   llama-server 日志
#
#  脚本继承当前终端的 VK_DRIVER_FILES：设置为内部 ICD 时使用内部驱动，
#  不设置时使用系统默认的 Mesa。切换驱动后须重新启动脚本。
# ============================================================================


# ==========【1. 路径】==========

SERVER_EXE="$SCRIPT_DIR/llama-b12931-bin-ubuntu-vulkan-x64/llama-b12931/llama-server"

# 等同于激活 ~/llama 后运行 python3；需要 requests，.parquet 语料还需要 pyarrow。
PYTHON_EXE="$HOME/llama/bin/python3"

# 相对路径以脚本所在目录为基准；留空使用 llm_bench.py 内置文本。
CORPUS="swebench_test.parquet"
PROMPT_DIR="./prompts"

MODEL_35B="$HOME/Documents/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
MODEL_27B="$HOME/Documents/models/Qwen3.8-27B-Q4_K_M.gguf"


# ==========【2. 测试参数】==========

PLATFORM="358H"
# Mesa / 内部驱动 A/B 测试时使用不同标签，避免合并报告覆盖同配置结果。
LLAMA_BUILD_TAG="b12931"

# -m / --host / --port 由脚本自动添加。
COMMON_ARGS=(-ngl 999 -c 131584 -rea off -fa on -np 1)

# 留空沿用 llm_bench.py 的默认测试长度，与原 Command.txt 一致。
# 如需指定：BENCH_PAIRS=(1k:512 2k:512 4k:512)
BENCH_PAIRS=()
BENCH_REPEAT=3

SERVER_HOST="127.0.0.1"
SERVER_PORT=8080
MAX_WAIT_SEC=300
SLEEP_BETWEEN_GROUPS_SEC=20


# ==========【3. 测试场景】==========
# run_case <场景名> <结果文件前缀> [llama-server 参数 ...] [-- llm_bench.py 参数 ...]
# 场景名只用字母、数字、下划线或连字符，不要重复；行首加 # 可禁用场景。
# 例如：run_case 27Bq80_conc 358H_27Bq80_conc -ctk q8_0 -ctv q8_0 -np 4 -- -j 2 4
# KV 精度及 --spec-type / --spec-draft-n-max 自动传入报告。
# 27B MTP3 使用 -c swebench_test.parquet -r 3 -s ./prompts 和下面指定的 -o 前缀。

test_plan() {
    MODEL="$MODEL_35B"
    run_case 35Bmtpoff llama-ubuntu-358H-64G-35Bmtpoff_benchmark --spec-type none
    run_case 35Bmtp3 358H-64G-b12931-ubuntu-35Bmtp3_benchmark --spec-type draft-mtp --spec-draft-n-max 3

    MODEL="$MODEL_27B"
    run_case 27Bmtpoff update-358H-64G-b12931-ubuntu-27Bmtpoff_benchmark --spec-type none
    run_case 27Bmtp3 358H-64G-b12931-ubuntu-27Bmtp3_benchmark --spec-type draft-mtp --spec-draft-n-max 3
}


# ############################################################################
#                       以下内容无需修改（执行逻辑）
# ############################################################################

SERVER_PID=""
BENCH_PID=""
CSV_MARKER=""
CASE_TOTAL=0
CASE_FAILURES=0

port_available() {
    local listeners
    if ! listeners="$(ss -H -ltn "sport = :$SERVER_PORT")"; then
        printf '[ERROR] Cannot inspect port %s.\n' "$SERVER_PORT" >&2
        return 1
    fi
    if [[ -n "$listeners" ]]; then
        printf '[ERROR] Port %s is already in use.\n' "$SERVER_PORT" >&2
        return 1
    fi
}

server_healthy() {
    local listeners response status_line
    if ! listeners="$(ss -H -ltnp "sport = :$SERVER_PORT")"; then
        printf '[ERROR] Cannot inspect the server socket.\n' >&2
        return 2
    fi
    if [[ -n "$listeners" && "$listeners" != *"pid="* ]]; then
        printf '[ERROR] Cannot identify the listening process; check ss permissions.\n' >&2
        return 2
    fi
    if [[ "$listeners" != *"pid=$SERVER_PID,"* ]]; then
        return 1
    fi
    if ! response="$(wget --no-proxy --server-response --quiet --timeout=2 --tries=1 \
        --max-redirect=0 --output-document=/dev/null \
        "http://$SERVER_HOST:$SERVER_PORT/health" 2>&1)"; then
        return 1
    fi
    status_line="${response%%$'\n'*}"
    [[ "$status_line" =~ ^[[:space:]]*HTTP/[0-9.]+[[:space:]]200([[:space:]]|$) ]]
}

wait_for_server() {
    local tag="$1"
    local start=$SECONDS
    local deadline=$((SECONDS + MAX_WAIT_SEC))
    local remaining health_status

    while (( SECONDS < deadline )); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            printf '[%s] ERROR: llama-server exited during startup.\n' "$tag" >&2
            return 1
        fi
        if server_healthy; then
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                printf '[%s] ERROR: llama-server exited before becoming ready.\n' "$tag" >&2
                return 1
            fi
            printf '[%s] Server ready after %s seconds.\n' "$tag" "$((SECONDS - start))"
            return 0
        else
            health_status=$?
            if (( health_status == 2 )); then
                printf '[%s] ERROR: cannot verify which process owns the port.\n' "$tag" >&2
                return 1
            fi
        fi
        remaining=$((deadline - SECONDS))
        if (( remaining > 2 )); then
            sleep 2
        elif (( remaining > 0 )); then
            sleep "$remaining"
        fi
    done
    printf '[%s] ERROR: server not ready within %s seconds.\n' "$tag" "$MAX_WAIT_SEC" >&2
    return 1
}

stop_owned_process() {
    local pid="$1" description="$2" signaled=0 status=0 i

    if kill -0 "$pid" 2>/dev/null; then
        if kill -TERM "$pid" 2>/dev/null; then
            signaled=1
            for ((i = 0; i < 10; i++)); do
                if ! kill -0 "$pid" 2>/dev/null; then
                    break
                fi
                sleep 1
            done
            if kill -0 "$pid" 2>/dev/null; then
                printf '[WARN] %s (PID %s) did not stop; sending SIGKILL.\n' "$description" "$pid" >&2
                if ! kill -KILL "$pid" 2>/dev/null && kill -0 "$pid" 2>/dev/null; then
                    printf '[ERROR] Cannot stop %s (PID %s).\n' "$description" "$pid" >&2
                    return 1
                fi
            fi
        elif kill -0 "$pid" 2>/dev/null; then
            printf '[ERROR] Cannot stop %s (PID %s).\n' "$description" "$pid" >&2
            return 1
        fi
    fi

    if wait "$pid" 2>/dev/null; then
        status=0
    else
        status=$?
    fi
    if (( signaled == 0 && status != 0 )); then
        printf '[ERROR] %s (PID %s) exited with status %s.\n' "$description" "$pid" "$status" >&2
        return 1
    fi
}

stop_server() {
    if [[ -z "$SERVER_PID" ]]; then
        return 0
    fi
    if stop_owned_process "$SERVER_PID" "llama-server"; then
        SERVER_PID=""
        return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        SERVER_PID=""
    fi
    return 1
}

cleanup() {
    trap '' HUP INT TERM
    if [[ -n "$BENCH_PID" ]]; then
        stop_owned_process "$BENCH_PID" "llm_bench.py" || \
            printf '[ERROR] Failed to stop benchmark process.\n' >&2
        BENCH_PID=""
    fi
    stop_server || printf '[ERROR] Failed to stop llama-server.\n' >&2
    if [[ -n "$CSV_MARKER" ]]; then
        rm -f -- "$CSV_MARKER" || printf '[ERROR] Failed to remove temporary marker: %s\n' "$CSV_MARKER" >&2
        CSV_MARKER=""
    fi
}

cool_down() {
    if (( SLEEP_BETWEEN_GROUPS_SEC > 0 )); then
        printf 'Waiting %s seconds for memory and port release...\n' "$SLEEP_BETWEEN_GROUPS_SEC"
        sleep "$SLEEP_BETWEEN_GROUPS_SEC"
    fi
}

execute_case() {
    if (($# < 2)); then
        printf '[ERROR] Each scenario needs a name and an output prefix.\n' >&2
        return 1
    fi
    local name="$1" prefix="$2" arg previous="" kv="${LLAMA_ARG_CACHE_TYPE_K:-f16}"
    local spec_type="${LLAMA_ARG_SPEC_TYPE:-}" spec_max="${LLAMA_ARG_SPEC_DRAFT_N_MAX:-}"
    local kv_label tag server_log status=0 file
    local -a server_args=("${COMMON_ARGS[@]}") bench_extra=() spec_args=()
    shift 2

    if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]] || [[ ! "$prefix" =~ ^[A-Za-z0-9._-]+$ ]]; then
        printf '[ERROR] Invalid scenario name or output prefix: %s / %s\n' "$name" "$prefix" >&2
        return 1
    fi
    while (($#)); do
        if [[ "$1" == "--" ]]; then
            shift
            bench_extra=("$@")
            break
        fi
        server_args+=("$1")
        shift
    done

    tag="${PLATFORM}_${name}"
    server_log="$LOG_DIR/${tag}_${RUN_ID}_${CASE_TOTAL}_server.log"
    if [[ ! -f "$MODEL" ]]; then
        printf '[%s] ERROR: model not found: %s\n' "$tag" "$MODEL" >&2
        return 1
    fi
    if [[ -n "$SERVER_PID" ]]; then
        printf '[%s] ERROR: previous server has not stopped (PID %s).\n' "$tag" "$SERVER_PID" >&2
        return 1
    fi
    if ! port_available; then
        printf '[%s] ERROR: port is unavailable; existing services will not be stopped.\n' "$tag" >&2
        return 1
    fi

    for arg in "${server_args[@]}"; do
        case "$previous" in
            -ctk|--cache-type-k) kv="$arg" ;;
            --spec-type) spec_type="$arg" ;;
            --spec-draft-n-max) spec_max="$arg" ;;
        esac
        case "$arg" in
            --cache-type-k=*) kv="${arg#*=}" ;;
            --spec-type=*) spec_type="${arg#*=}" ;;
            --spec-draft-n-max=*) spec_max="${arg#*=}" ;;
        esac
        previous="$arg"
    done
    case "$kv" in
        f16) kv_label="fp16" ;;
        q8_0) kv_label="q80" ;;
        q4_0) kv_label="q40" ;;
        *) kv_label="$kv" ;;
    esac
    if [[ -n "$spec_type" && "$spec_type" != "none" ]]; then
        spec_args+=(--spec-type "$spec_type")
        if [[ -n "$spec_max" ]]; then
            spec_args+=(--spec-draft-n-max "$spec_max")
        fi
    fi

    printf '\n============================================================\n'
    printf '[%s] Starting llama-server:\n  ' "$tag"
    printf '%q ' "$SERVER_EXE" -m "$MODEL" "${server_args[@]}" --host "$SERVER_HOST" --port "$SERVER_PORT"
    printf '\n  Log: %s\n============================================================\n' "$server_log"
    "$SERVER_EXE" -m "$MODEL" "${server_args[@]}" --host "$SERVER_HOST" --port "$SERVER_PORT" \
        >"$server_log" 2>&1 &
    SERVER_PID=$!

    if ! wait_for_server "$tag"; then
        printf '[%s] See server log: %s\n' "$tag" "$server_log" >&2
        stop_server || printf '[%s] ERROR: server cleanup failed.\n' "$tag" >&2
        cool_down
        return 1
    fi

    if ! CSV_MARKER="$(mktemp "$LOG_DIR/.${tag}.XXXXXX")"; then
        printf '[%s] ERROR: cannot create CSV marker.\n' "$tag" >&2
        stop_server || printf '[%s] ERROR: server cleanup failed.\n' "$tag" >&2
        cool_down
        return 1
    fi
    printf '[%s] Running llm_bench.py (output prefix: %s).\n' "$tag" "$prefix"
    "$PYTHON_EXE" "$SCRIPT_DIR/llm_bench.py" --url "http://$SERVER_HOST:$SERVER_PORT" \
        "${CORPUS_ARGS[@]}" -r "$BENCH_REPEAT" "${PAIR_ARGS[@]}" "${PROMPT_ARGS[@]}" \
        -o "$prefix" --report-dir "$REPORT_DIR" --same-prompt \
        --version-tag "llama.cpp_${LLAMA_BUILD_TAG}_kvcache_${kv_label}" \
        "${spec_args[@]}" "${bench_extra[@]}" &
    BENCH_PID=$!
    if wait "$BENCH_PID"; then
        status=0
    else
        status=$?
        printf '[%s] ERROR: benchmark exited with status %s.\n' "$tag" "$status" >&2
    fi
    BENCH_PID=""

    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        printf '[%s] ERROR: server exited during benchmarking; see %s.\n' "$tag" "$server_log" >&2
        status=1
    fi
    if ! stop_server; then
        printf '[%s] ERROR: server cleanup failed.\n' "$tag" >&2
        status=1
    fi
    cool_down

    if (( status == 0 )); then
        if ! file="$(find "$REPORT_DIR" -maxdepth 1 -type f -name "${prefix}_*.csv" \
            -newer "$CSV_MARKER" -print -quit)"; then
            printf '[%s] ERROR: cannot inspect benchmark reports.\n' "$tag" >&2
            status=1
        elif [[ -z "$file" ]]; then
            printf '[%s] ERROR: benchmark did not produce a new CSV in %s.\n' "$tag" "$REPORT_DIR" >&2
            status=1
        else
            printf '[%s] Benchmark finished: %s\n' "$tag" "$file"
        fi
    fi
    if ! rm -f -- "$CSV_MARKER"; then
        printf '[%s] ERROR: cannot remove temporary CSV marker: %s\n' "$tag" "$CSV_MARKER" >&2
        status=1
    else
        CSV_MARKER=""
    fi
    (( status == 0 ))
}

run_case() {
    CASE_TOTAL=$((CASE_TOTAL + 1))
    if execute_case "$@"; then
        return 0
    fi
    CASE_FAILURES=$((CASE_FAILURES + 1))
    return 1
}

main() {
    local path report_status=0
    if (($#)); then
        printf 'Usage: %s (edit sections 1-3 to configure tests)\n' "$0" >&2
        return 2
    fi
    if [[ ! "$PLATFORM" =~ ^[A-Za-z0-9_-]+$ ]] ||
       [[ ! "$SERVER_PORT" =~ ^[1-9][0-9]{0,4}$ ]] ||
       (( SERVER_PORT > 65535 )) ||
       [[ ! "$BENCH_REPEAT" =~ ^[1-9][0-9]*$ ]] ||
       [[ ! "$MAX_WAIT_SEC" =~ ^[1-9][0-9]*$ ]] ||
       [[ ! "$SLEEP_BETWEEN_GROUPS_SEC" =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf '[ERROR] Invalid platform, port, repeat, wait, or cooldown setting.\n' >&2
        return 1
    fi
    for path in "$SERVER_EXE" "$PYTHON_EXE"; do
        if [[ ! -x "$path" ]]; then
            printf '[ERROR] Executable not found: %s\n' "$path" >&2
            return 1
        fi
    done
    for path in "$SCRIPT_DIR/llm_bench.py" "$SCRIPT_DIR/bench_report.py"; do
        if [[ ! -f "$path" ]]; then
            printf '[ERROR] File not found: %s\n' "$path" >&2
            return 1
        fi
    done
    if ! cd -- "$SCRIPT_DIR"; then
        printf '[ERROR] Cannot enter script directory: %s\n' "$SCRIPT_DIR" >&2
        return 1
    fi

    CORPUS_ARGS=()
    if [[ -n "$CORPUS" ]]; then
        if [[ ! -f "$CORPUS" ]]; then
            printf '[ERROR] Corpus not found: %s\n' "$CORPUS" >&2
            return 1
        fi
        CORPUS_ARGS=(-c "$CORPUS")
    fi
    PROMPT_ARGS=()
    if [[ -n "$PROMPT_DIR" ]]; then
        PROMPT_ARGS=(-s "$PROMPT_DIR")
    fi
    PAIR_ARGS=()
    if ((${#BENCH_PAIRS[@]})); then
        PAIR_ARGS=(-p "${BENCH_PAIRS[@]}")
    fi

    for path in ss wget; do
        if ! command -v "$path" >/dev/null 2>&1; then
            printf '[ERROR] Required command not found: %s\n' "$path" >&2
            return 1
        fi
    done
    if ! "$PYTHON_EXE" "$SCRIPT_DIR/llm_bench.py" --help >/dev/null; then
        printf '[ERROR] Cannot start llm_bench.py; check Python dependencies.\n' >&2
        return 1
    fi
    if ! port_available; then
        printf '[ERROR] The configured port is unavailable; no existing process was stopped.\n' >&2
        return 1
    fi

    REPORT_DIR="$SCRIPT_DIR/reports/$PLATFORM"
    SUMMARY="$SCRIPT_DIR/reports/${PLATFORM}_summary"
    LOG_DIR="$SCRIPT_DIR/bench_logs"
    RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
    if ! mkdir -p -- "$REPORT_DIR" "$LOG_DIR"; then
        printf '[ERROR] Cannot create report or log directory.\n' >&2
        return 1
    fi
    export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
    trap cleanup EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM

    test_plan
    if (( CASE_TOTAL == 0 )); then
        printf '[ERROR] No test scenarios are enabled.\n' >&2
        return 1
    fi
    if (( CASE_FAILURES < CASE_TOTAL )); then
        printf '\n==================== merging CSVs with bench_report.py ====================\n'
        if ! "$PYTHON_EXE" "$SCRIPT_DIR/bench_report.py" "$REPORT_DIR" \
            -o "${SUMMARY}.html" -t "$PLATFORM llama.cpp $LLAMA_BUILD_TAG" \
            --legacy-llama-os Ubuntu; then
            printf '[ERROR] Could not generate merged report.\n' >&2
            report_status=1
        fi
    else
        printf '[ERROR] All scenarios failed; no merged report was generated.\n' >&2
        report_status=1
    fi

    if (( CASE_FAILURES > 0 || report_status != 0 )); then
        printf '[ERROR] %s of %s scenarios failed.\n' "$CASE_FAILURES" "$CASE_TOTAL" >&2
        return 1
    fi
    printf '\n==================== ALL TESTS DONE ====================\n'
    printf '  per-run CSV/HTML : %s/\n' "$REPORT_DIR"
    printf '  merged report    : %s.xlsx / .html\n' "$SUMMARY"
}

main "$@"
