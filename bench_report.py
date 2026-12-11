"""
把多个基准测试结果（CSV / xlsx）合并成一个 xlsx + 一个交互式 html 报告。
只依赖 Python 标准库；html 图表为内嵌 SVG，离线 / OneDrive 预览均可显示。

用法：
    python bench_report.py [输入 ...] [-o 报告.html] [--xlsx 报告.xlsx] [-t "标题"]
                           [--no-xlsx] [--legacy-llama-os Windows]

  输入               CSV / xlsx 文件或目录（递归查找），默认为本脚本所在目录
  -o                 输出 html，默认 <第一个输入所在目录>/bench_summary.html
  --xlsx             输出 xlsx，默认与 html 同名；--no-xlsx 不生成
  -t                 报告标题
  --legacy-llama-os  旧版 llama.cpp CSV 的 OS，默认 Windows

示例：
    python bench_report.py B60 B70x2 -o 01_B60-B70-summary.html -t "B60 vs B70x2"
    python bench_report.py 01_B60-B70-Qwen3.8-27B-summary.xlsx B70 -o new-summary.html

输入格式（按表头自动识别）：
  - 新版统一 CSV（llm_bench.py / vllm_bench.py / ovms_bench.py）：平台 = CSV 所在文件夹名，
    框架 = "框架标签" 列（测试时 --version-tag 指定）
  - 旧版 llama.cpp CSV：需放在 <平台>/<框架标签>/*.csv，如 B60/llama.cpp_0917_kvcache_q80/
  - 旧版 vLLM CSV：平台 = 所在文件夹名，OS = Ubuntu，框架 = vllm_<镜像版本>
  - xlsx：手动整理的或本脚本生成的均可（本脚本生成的 xlsx 可再作为输入）

说明：模型 / 精度统一为如 "Qwen3.8-27B" + "UD-Q4_K_M"；Linux 统一显示为 Ubuntu；
同一数据点出现多次时，后面的输入覆盖前面的。xlsx 中 TTFT 单位为秒（两位小数）。
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

PERF_KEYS = ("ttft", "tps_req", "tps_agg")
GPU_KEY_RE = re.compile(r"^gpu(\d+)$")


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def to_num(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v else None
    s = str(v).strip()
    try:
        return float(s)
    except ValueError:
        return None


def to_int(v) -> int | None:
    n = to_num(v)
    return int(round(n)) if n is not None else None


def detect_os_text(text: str) -> str | None:
    low = (text or "").lower()
    if "ubuntu" in low or "linux" in low:
        return "Ubuntu"
    if "windows" in low:
        return "Windows"
    return None


def normalize_os(s: str) -> str:
    return detect_os_text(s) or (s or "").strip() or "Unknown"


_MODEL_QUANT_RE = re.compile(
    r"[-_.]((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|F16|BF16|F32|FP16|FP8|INT4|INT8|MXFP4))$",
    re.IGNORECASE,
)
_COMPACT_QUANT_RE = re.compile(r"(I?Q)(\d)(K)?(XXS|XS|NL|S|M|L|0|1)?")
_PLAIN_PRECISION_RE = re.compile(r"(?:F|BF|FP|INT|NF|MXFP)\d+", re.IGNORECASE)


def normalize_quant(p: str) -> str:
    """'Q4KM' / 'q4_k_m' -> 'Q4_K_M', 'Q80' -> 'Q8_0', 'fp8' / 'int4' -> 'FP8' / 'INT4'."""
    m = _COMPACT_QUANT_RE.fullmatch(p.replace("_", "").upper())
    if not m:
        # vllm_bench writes 'fp8', ovms_bench 'INT4': unify case so sources merge into one series.
        return p.upper() if _PLAIN_PRECISION_RE.fullmatch(p) else p
    parts = [m.group(1) + m.group(2)] + [g for g in (m.group(3), m.group(4)) if g]
    return "_".join(parts)


def normalize_model_precision(model: str, precision: str) -> tuple[str, str]:
    """'Qwen3.8-27B-UD-Q4_K_M.gguf' / ('Qwen3.8-27B-UD', 'Q4KM') -> ('Qwen3.8-27B', 'UD-Q4_K_M')."""
    m = re.sub(r"\.gguf$", "", (model or "").strip(), flags=re.IGNORECASE)
    p = (precision or "").strip()
    q = _MODEL_QUANT_RE.search(m)
    if q:
        m = m[:q.start()]
        p = p or q.group(1)
    if re.search(r"[-_]UD$", m, re.IGNORECASE):
        m = m[:-3]
        if p and not p.upper().startswith("UD-"):
            p = "UD-" + p
    if p:
        prefix = "UD-" if p.upper().startswith("UD-") else ""
        p = prefix + normalize_quant(p[len(prefix):])
    return m, p


def normalize_spec(s) -> str:
    """'否' / 'none' -> 'off'; 'draft-mtp (配置Draft数: 3)' / 'mtp_3' -> 'mtp=3'."""
    text = str(s or "").strip()
    low = text.lower()
    if low in ("", "否", "no", "none", "off", "false", "0", "n/a"):
        return "off"
    n = None
    m = re.search(r"draft数[:：]\s*(\d+)", low)
    if m:
        n = m.group(1)
    method = re.split(r"[\s(（]", low, maxsplit=1)[0]
    method = re.sub(r"^draft-", "", method)
    m = re.fullmatch(r"(.*?)[-_=](\d+)", method)
    if m:
        method, n = m.group(1), n or m.group(2)
    if method in ("是", "yes", "on", "true", "方式未指定", ""):
        method = "mtp"
    return f"{method}={n}" if n else method


def spec_key(s: str) -> float:
    if s == "off":
        return -1
    m = re.search(r"=(\d+)", s)
    return int(m.group(1)) if m else 1e9


def fmt_tokens(n: int) -> str:
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


def parse_tok_label(s) -> tuple[int, int] | None:
    """'1k-512' / '1K-512' -> (1024, 512)."""
    parts = str(s or "").strip().split("-")
    if len(parts) != 2:
        return None
    vals = []
    for p in parts:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kK])?\s*", p)
        if not m:
            return None
        num = float(m.group(1))
        vals.append(int(round(num * 1024)) if m.group(2) else int(num))
    return vals[0], vals[1]


def make_record(os_: str, platform: str, model: str, precision: str, fw: str, spec: str,
                conc: int, n_in: int, n_out: int, metrics: dict, source: str,
                gpu: str = "", note: str = "") -> dict | None:
    metrics = {k: round(v, 4) for k, v in metrics.items() if v is not None}
    if not any(k in metrics for k in PERF_KEYS):
        return None
    model, precision = normalize_model_precision(model, precision)
    return {
        "os": normalize_os(os_), "platform": platform, "model": model, "precision": precision,
        "fw": (fw or "").strip() or "unknown", "spec": spec, "conc": conc or 1,
        "tok": f"{fmt_tokens(n_in)}-{fmt_tokens(n_out)}", "tin": n_in, "tout": n_out,
        "m": metrics, "source": source, "gpu": gpu, "note": note,
    }


# ---------------------------------------------------------------------------
# CSV loading (unified + legacy formats)
# ---------------------------------------------------------------------------

GPU_CARD_COL_RE = re.compile(r"^GPU(\d+)显存峰值 ?\(GB\)$")


def read_csv_table(path: Path) -> tuple[list[str], list[dict]]:
    """Header + rows of the FIRST table (stops at the first blank line, unlike DictReader)."""
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, newline="", encoding=enc) as f:
                raw = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue
    else:
        return [], []
    if not raw:
        return [], []
    header = [h.strip() for h in raw[0]]
    rows = []
    for row in raw[1:]:
        if not any(c.strip() for c in row):
            break
        rows.append(dict(zip(header, (c.strip() for c in row))))
    return header, rows


def _row_ok(row: dict) -> bool:
    status = (row.get("状态") or "OK").strip()
    # "OK (1/2 任务失败)": aggregate throughput only counts the surviving requests.
    if status.upper().startswith("OK") and "失败" not in status:
        return True
    if status.upper().startswith("OK"):
        print(f"  skip partially failed row: 并发 {row.get('并发数') or row.get('并发数(Batch Size)')}, "
              f"输入 {row.get('目标输入 tokens')}: {status}")
    return False


def _card_cols(header: list[str]) -> list[tuple[str, str]]:
    cols = [(h, f"gpu{m.group(1)}") for h in header if (m := GPU_CARD_COL_RE.match(h))]
    return cols if len(cols) >= 2 else []


def _draft_from_name(stem: str) -> str | None:
    m = re.search(r"draft[-_]?(\d+)", stem, re.IGNORECASE)
    return f"mtp={m.group(1)}" if m else None


def _legacy_llama_labels(path: Path) -> tuple[str, str]:
    fw = path.parent.name
    if "llama" not in fw.lower():
        fw = f"llama.cpp_{fw}"
    return path.parent.parent.name or path.parent.name, fw


def load_csv(path: Path, legacy_llama_os: str) -> list[dict]:
    header, rows = read_csv_table(path)
    hs = set(header)
    out: list[dict] = []
    src = path.name

    if {"框架标签", "单请求解码 TPS (tok/s)", "并发数"} <= hs:
        cards = _card_cols(header)
        for row in rows:
            if not _row_ok(row):
                continue
            metrics = {
                "ttft": to_num(row.get("平均 TTFT (s)")),
                "tps_req": to_num(row.get("单请求解码 TPS (tok/s)")),
                "tps_agg": to_num(row.get("聚合吞吐 (tok/s)")),
                "sys_mem": to_num(row.get("系统内存峰值 (GB)")),
                "gpu_mem": to_num(row.get("GPU显存峰值合计 (GB)")),
            }
            metrics.update({k: to_num(row.get(col)) for col, k in cards})
            out.append(make_record(
                row.get("OS", ""), path.parent.name, row.get("模型", ""), row.get("精度", ""),
                row.get("框架标签", ""), normalize_spec(row.get("投机解码")),
                to_int(row.get("并发数")) or 1, to_int(row.get("目标输入 tokens")) or 0,
                to_int(row.get("目标输出 tokens")) or 0, metrics, src, row.get("GPU", "")))

    elif {"Spec方法", "并发数(Batch Size)"} <= hs:
        cards = _card_cols(header)
        for row in rows:
            if not _row_ok(row):
                continue
            method = (row.get("Spec方法") or "").strip().lower()
            if method in ("", "none"):
                spec = "off"
            else:
                m = re.search(rf"{re.escape(method)}[-_](\d+)", path.stem, re.IGNORECASE)
                spec = f"{method}={m.group(1)}" if m else method
            image = (row.get("镜像版本") or "").strip()
            fw = f"vllm_{image}" if image and image != "N/A" else f"vllm_{row.get('vLLM版本', '')}".rstrip("_")
            metrics = {
                "ttft": to_num(row.get("平均 TTFT (s)")),
                "tps_req": to_num(row.get("单请求解码 TPS (tok/s)")),
                "tps_agg": to_num(row.get("聚合吞吐 (tok/s)")),
                "sys_mem": to_num(row.get("系统内存峰值 (GB)")),
                "gpu_mem": to_num(row.get("GPU显存峰值合计 (GB)")),
            }
            metrics.update({k: to_num(row.get(col)) for col, k in cards})
            out.append(make_record(
                "Ubuntu", path.parent.name, row.get("模型", ""),
                # vllm_bench.py's --precision default; older CSVs had no 精度 column.
                row.get("精度") or "fp8", fw, spec,
                to_int(row.get("并发数(Batch Size)")) or 1, to_int(row.get("目标输入 tokens")) or 0,
                to_int(row.get("目标输出 tokens")) or 0, metrics, src, row.get("GPU", "")))

    elif {"并发数", "平均每槽服务端解码 TPS (tok/s)", "目标输入 tokens"} <= hs:
        platform, fw = _legacy_llama_labels(path)
        spec = _draft_from_name(path.stem) or "off"
        for row in rows:
            metrics = {
                "ttft": to_num(row.get("平均 TTFT (s)")),
                "tps_req": to_num(row.get("平均每槽服务端解码 TPS (tok/s)")),
                "tps_agg": to_num(row.get("聚合吞吐 (tok/s)")),
                "sys_mem": to_num(row.get("系统内存峰值 (GB)")),
                "gpu_mem": to_num(row.get("GPU显存峰值 (GB)")),
            }
            out.append(make_record(
                legacy_llama_os, platform, row.get("模型", ""), "", fw, spec,
                to_int(row.get("并发数")) or 1, to_int(row.get("目标输入 tokens")) or 0,
                to_int(row.get("目标输出 tokens")) or 0, metrics, src, row.get("GPU", "")))

    elif {"目标输入 tokens", "解码速率 (tok/s)"} <= hs:
        platform, fw = _legacy_llama_labels(path)
        has_draft = any(row.get("Draft Acceptance Rate") for row in rows)
        file_spec = _draft_from_name(path.stem) or ("mtp" if has_draft else "off")
        for row in rows:
            ttft_ms = to_num(row.get("TTFT (ms)"))
            ttft = ttft_ms / 1000 if ttft_ms is not None else to_num(row.get("TTFT (s)"))
            out_tok, total_s = to_num(row.get("实际输出 tokens")), to_num(row.get("总耗时 (s)"))
            metrics = {
                "ttft": ttft,
                "tps_req": to_num(row.get("解码速率 (tok/s)")),
                "tps_agg": out_tok / total_s if out_tok and total_s else None,
                "sys_mem": to_num(row.get("系统内存峰值 (GB)")),
                "gpu_mem": to_num(row.get("GPU显存峰值 (GB)")),
            }
            spec_col = row.get("投机解码方式（Draft数）")
            spec = normalize_spec(spec_col) if spec_col else file_spec
            out.append(make_record(
                legacy_llama_os, platform, row.get("模型", ""), "", fw, spec, 1,
                to_int(row.get("目标输入 tokens")) or 0, to_int(row.get("目标输出 tokens")) or 0,
                metrics, src, row.get("GPU", "")))
    else:
        print(f"skip (unrecognized csv): {path}")
        return []

    return [r for r in out if r]


# ---------------------------------------------------------------------------
# XLSX loading (stdlib zipfile + XML)
# ---------------------------------------------------------------------------

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _cell_ref(ref: str) -> tuple[int, int]:
    m = re.fullmatch(r"([A-Z]+)(\d+)", ref.upper())
    col = 0
    for ch in m.group(1):
        col = col * 26 + ord(ch) - 64
    return int(m.group(2)) - 1, col - 1


def _read_sheet(root: ET.Element, sst: list[str]) -> dict:
    grid: dict[tuple[int, int], object] = {}
    r_idx = -1
    for row_el in root.iter(_NS + "row"):
        r_idx = int(row_el.get("r")) - 1 if row_el.get("r") else r_idx + 1
        col = -1
        for c in row_el.findall(_NS + "c"):
            if c.get("r"):
                r_i, col = _cell_ref(c.get("r"))
            else:
                r_i, col = r_idx, col + 1
            t = c.get("t")
            v = c.find(_NS + "v")
            if t == "s" and v is not None:
                val = sst[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(_NS + "t"))
            elif t in ("str", "e"):
                val = v.text if v is not None and t == "str" else None
            elif v is not None and v.text is not None:
                val = to_num(v.text)
            else:
                val = None
            if val not in (None, ""):
                grid[(r_i, col)] = val
    for mc in root.iter(_NS + "mergeCell"):
        a, _, b = mc.get("ref", "").partition(":")
        if not b:
            continue
        (r0, c0), (r1, c1) = _cell_ref(a), _cell_ref(b)
        v = grid.get((r0, c0))
        if v is None:
            continue
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                grid.setdefault((r, c), v)
    return grid


def read_xlsx(path: Path) -> list[tuple[str, dict]]:
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        sst: list[str] = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_NS + "si"):
                parts = []
                for child in si:
                    if child.tag == _NS + "t":
                        parts.append(child.text or "")
                    elif child.tag == _NS + "r":
                        parts.extend(t.text or "" for t in child.iter(_NS + "t"))
                sst.append("".join(parts))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target", "") for r in rels.iter(_PKG_REL_NS + "Relationship")}
        sheets = []
        for s in wb.iter(_NS + "sheet"):
            target = targets.get(s.get(_REL_NS + "id"), "")
            part = target.lstrip("/") if target.startswith("/") else "xl/" + target
            if part in names:
                sheets.append((s.get("name", ""), _read_sheet(ET.fromstring(z.read(part)), sst)))
    return sheets


_DESC_ALIASES = {
    "model": "model", "模型": "model",
    "model precision": "precision", "precision": "precision", "精度": "precision",
    "投机解码": "spec", "mtp": "spec", "spec": "spec",
    "inference fw": "fw", "inference framework": "fw", "框架标签": "fw",
    "并发数": "conc", "concurrency": "conc", "batch size": "conc",
    "os": "os",
}
_METRIC_ALIASES = {
    "1st(ms)": ("ttft", 0.001), "ttft(ms)": ("ttft", 0.001), "ttft(s)": ("ttft", 1.0),
    "平均ttft(s)": ("ttft", 1.0), "token/sec": ("tokensec", 1.0),
    "单请求解码tps(tok/s)": ("tps_req", 1.0), "聚合吞吐(tok/s)": ("tps_agg", 1.0),
    "系统内存峰值(gb)": ("sys_mem", 1.0), "gpu内存峰值(gb)": ("gpu_mem", 1.0),
    "gpu显存峰值合计(gb)": ("gpu_mem", 1.0),
}


def _metric_alias(h: str) -> tuple[str, float] | None:
    k = re.sub(r"\s+", "", h).lower()
    if k in _METRIC_ALIASES:
        return _METRIC_ALIASES[k]
    m = re.fullmatch(r"gpu(\d+)显存峰值\(gb\)", k)
    if m:
        return f"gpu{m.group(1)}", 1.0
    # e.g. 'GPU共享内存峰值(GB)' in hand-made sheets (iGPU shared memory)
    if re.fullmatch(r"gpu\D*(内存|显存)峰值\D*\(gb\)", k):
        return "gpu_mem", 1.0
    return None


def _desc_alias(h: str) -> str | None:
    hl = h.lower()
    if hl in _DESC_ALIASES:
        return _DESC_ALIASES[hl]
    if "precision" in hl or "presicion" in hl:
        return "precision"
    if hl.startswith("mtp") or "投机" in hl:
        return "spec"
    if "inference" in hl or "framework" in hl:
        return "fw"
    return None


def _clean(v) -> str:
    return " ".join(str(v).split()) if v not in (None, "") else ""


def _is_header_row(grid: dict, r: int, max_c: int) -> bool:
    texts = [_clean(grid.get((r, c))).lower() for c in range(max_c + 1)]
    return any(t in ("model", "模型") for t in texts) and any("token" in t for t in texts)


def parse_config_label(label: str, context: str, default_os: str) -> tuple[str, str, str, str]:
    """-> (os, short platform name, full label for notes, label without OS prefix)."""
    main = label.split(" | ")[0].strip()
    # "<OS> - <platform>" as written by write_xlsx(); the OS may be any distro name
    # (llm_bench/ovms_bench record e.g. 'Debian'), so accept any letters-only prefix.
    m = re.match(r"^([A-Za-z]+)\s+-\s+(.+)$", main)
    if m:
        os_, rest = normalize_os(m.group(1)), m.group(2).strip()
    else:
        rest = main
        os_ = detect_os_text(main) or detect_os_text(context) or normalize_os(default_os)
    short = re.split(r"\s+GPU\s*driver|,", rest, maxsplit=1, flags=re.IGNORECASE)[0].strip() or rest
    note = label if (label != main or rest != short) else ""
    return os_, short, note, rest


def parse_xlsx_sheet(path: Path, sheet: str, grid: dict, default_os: str) -> list[dict]:
    if not grid:
        return []
    max_r = max(r for r, _ in grid)
    max_c = max(c for _, c in grid)
    hr = next((r for r in range(min(10, max_r + 1)) if _is_header_row(grid, r, max_c)), None)
    if hr is None:
        return []

    desc_cols: dict[str, int] = {}
    metric_cols: dict[int, tuple[str, float]] = {}
    for c in range(max_c + 1):
        h = _clean(grid.get((hr, c)))
        if not h:
            continue
        alias = _metric_alias(h)
        desc = _desc_alias(h)
        if alias:
            metric_cols[c] = alias
        elif desc and desc not in desc_cols:
            desc_cols[desc] = c
        elif "token" in h.lower() and "tok" not in desc_cols:
            desc_cols["tok"] = c
    if "model" not in desc_cols or "tok" not in desc_cols or not metric_cols:
        return []

    # A config group starts where the label row (above the header) has a new label,
    # or where a metric repeats inside the current group.
    groups: list[list] = []
    prev_label = ""
    for c in sorted(metric_cols):
        lab = _clean(grid.get((hr - 1, c))) if hr > 0 else ""
        cur_keys = {metric_cols[x][0] for x in groups[-1][1]} if groups else set()
        new_group = (not groups or (lab and (lab != prev_label or c - 1 not in metric_cols))
                     or metric_cols[c][0] in cur_keys)
        if new_group:
            groups.append([lab or prev_label or sheet, [c]])
        else:
            groups[-1][1].append(c)
        prev_label = lab or prev_label

    context = f"{sheet} {_clean(grid.get((0, 0)))}"
    cfgs = [parse_config_label(label, context, default_os) for label, _ in groups]
    # Configs that only differ after the driver version (e.g. RAM size) keep that tail in their name.
    short_count = Counter((os_, short) for os_, short, _, rest in set(cfgs))
    for i, (os_, short, note, rest) in enumerate(cfgs):
        if short_count[(os_, short)] > 1:
            tail = re.search(r"GPU\s*driver\s*\S+\s+(.*)$", rest, re.IGNORECASE)
            cfgs[i] = (os_, f"{short} {tail.group(1)}" if tail else rest, note, rest)
    src = f"{path.name}:{sheet}"
    out = []
    for r in range(hr + 1, max_r + 1):
        def get(k):
            return grid.get((r, desc_cols[k])) if k in desc_cols else None
        model = _clean(get("model"))
        tok = parse_tok_label(get("tok"))
        if not model or not tok:
            continue
        conc = to_int(get("conc")) or 1
        spec = normalize_spec(get("spec"))
        fw = _clean(get("fw"))
        precision = _clean(get("precision"))
        for (_, cols), (os_, plat, note, _) in zip(groups, cfgs):
            if "os" in desc_cols and _clean(get("os")):
                os_ = normalize_os(_clean(get("os")))
            metrics: dict[str, float] = {}
            tokensec = None
            for c in cols:
                key, scale = metric_cols[c]
                v = to_num(grid.get((r, c)))
                if v is None:
                    continue
                if key == "tokensec":
                    tokensec = v
                else:
                    metrics[key] = v * scale
            if tokensec is not None:
                # Old vLLM xlsx: Token/Sec is aggregate when a per-request column exists.
                has_req = any(metric_cols[c][0] == "tps_req" for c in cols)
                metrics.setdefault("tps_agg" if has_req else "tps_req", tokensec)
            rec = make_record(os_, plat, model, precision, fw, spec, conc, tok[0], tok[1],
                              metrics, src, note=note)
            if rec:
                out.append(rec)
    return out


def load_xlsx(path: Path, default_os: str) -> list[dict]:
    out = []
    for sheet, grid in read_xlsx(path):
        out.extend(parse_xlsx_sheet(path, sheet, grid, default_os))
    if not out:
        print(f"skip (no benchmark table found): {path}")
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def discover_inputs(inputs: list[str], exclude: set[Path]) -> list[Path]:
    found: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            cands = sorted(x for x in p.rglob("*") if x.suffix.lower() in (".csv", ".xlsx"))
        elif p.is_file():
            cands = [p]
        else:
            print(f"warning: not found: {p}")
            continue
        for c in cands:
            if c.name.startswith("~$") or c.resolve() in exclude or c in found:
                continue
            found.append(c)
    return found


def record_sort_key(r: dict):
    return (r["model"], r["precision"], r["fw"], spec_key(r["spec"]), r["conc"], r["tin"], r["tout"])


def fw_key(fw: str) -> str:
    """'llama-cpp-0917 kvcache Q80' and 'llama.cpp_0917_kvcache_q80' -> same key."""
    return re.sub(r"[\s._\-]+", " ", fw.lower()).strip()


def unify_fw_labels(records: list[dict]) -> None:
    """Hand-made xlsx and generated CSVs spell the same framework differently; use the most
    common spelling so one framework is one series / one filter entry."""
    spellings: dict[str, Counter] = {}
    for r in records:
        spellings.setdefault(fw_key(r["fw"]), Counter())[r["fw"]] += 1
    canon = {k: c.most_common(1)[0][0] for k, c in spellings.items()}
    for k, c in spellings.items():
        if len(c) > 1:
            print(f"note: framework labels {sorted(c)} merged as '{canon[k]}'")
    for r in records:
        r["fw"] = canon[fw_key(r["fw"])]


def build_dataset(paths: list[Path], legacy_llama_os: str) -> list[dict]:
    loaded: list[dict] = []
    for path in paths:
        try:
            recs = load_xlsx(path, legacy_llama_os) if path.suffix.lower() == ".xlsx" \
                else load_csv(path, legacy_llama_os)
        except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError) as exc:
            print(f"skip (cannot read {path}): {exc}")
            continue
        print(f"read {path}  ({len(recs)} data points)")
        loaded.extend(recs)
    unify_fw_labels(loaded)

    merged: dict[tuple, dict] = {}
    overrides: Counter = Counter()
    for rec in loaded:
        key = (rec["os"], rec["platform"], rec["model"], rec["precision"], rec["fw"],
               rec["spec"], rec["conc"], rec["tok"])
        if key in merged:
            overrides[(merged[key]["source"], rec["source"])] += 1
        merged[key] = rec
    for (old, new), n in overrides.items():
        print(f"warning: {n} data points from {old} overridden by {new}")
    return list(merged.values())


def platform_notes(records: list[dict]) -> dict[tuple[str, str], dict]:
    notes: dict[tuple[str, str], dict] = {}
    for r in records:
        n = notes.setdefault((r["os"], r["platform"]),
                             {"gpus": [], "fws": [], "sources": [], "labels": []})
        for field, val in (("gpus", r["gpu"]), ("fws", r["fw"]), ("sources", r["source"]),
                           ("labels", r["note"])):
            if val and val not in n[field]:
                n[field].append(val)
    return notes


def config_note_text(n: dict, with_sources: bool) -> str:
    parts = []
    if n["labels"]:
        parts.append("说明: " + "; ".join(n["labels"]))
    if n["gpus"]:
        parts.append("GPU: " + ", ".join(n["gpus"]))
    if with_sources:
        parts.append("框架: " + ", ".join(n["fws"]))
        parts.append("来源: " + ", ".join(n["sources"]))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# XLSX writer
# ---------------------------------------------------------------------------

XLSX_DESC_HEADERS = ["model", "model precision", "input-output token", "投机解码", "inference FW", "并发数"]
XLSX_METRICS = [
    ("ttft", "TTFT (s)"), ("tps_req", "单请求解码TPS(tok/s)"), ("tps_agg", "聚合吞吐(tok/s)"),
    ("sys_mem", "系统内存峰值(GB)"), ("gpu_mem", "GPU内存峰值(GB)"),
]
_GROUP_HEADER_FILL = "FFBDD7EE"
_HEADER_FILL = "FFD9E1F2"
# Alternating background per block of rows (one model/precision/framework/spec/concurrency sweep).
_BAND_FILLS = ("FFDDEBF7", "FFE2EFDA")
_NO_BORDER = (None, None, None, None)


def col_letter(n: int) -> str:
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _str_cell(ref: str, text, style: int = 0) -> str:
    s = f' s="{style}"' if style else ""
    return f'<c r="{ref}" t="inlineStr"{s}><is><t xml:space="preserve">{xml_escape(str(text))}</t></is></c>'


def _num_cell(ref: str, value: float, style: int = 0) -> str:
    s = f' s="{style}"' if style else ""
    return f'<c r="{ref}"{s}><v>{value}</v></c>'


def _blank_cell(ref: str, style: int) -> str:
    return f'<c r="{ref}" s="{style}"/>' if style else ""


class _XlsxStyles:
    """Registers cell formats on demand and renders styles.xml."""

    def __init__(self):
        self.fills = ['<fill><patternFill patternType="none"/></fill>',
                      '<fill><patternFill patternType="gray125"/></fill>']
        self.fill_ids: dict[str, int] = {}
        self.borders = ['<border><left/><right/><top/><bottom/><diagonal/></border>']
        self.border_ids: dict[tuple, int] = {_NO_BORDER: 0}
        self.xfs = ['<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>']
        self.xf_ids: dict[tuple, int] = {(False, None, 0, _NO_BORDER, False): 0}

    def _fill(self, rgb: str | None) -> int:
        if rgb is None:
            return 0
        if rgb not in self.fill_ids:
            self.fill_ids[rgb] = len(self.fills)
            self.fills.append(f'<fill><patternFill patternType="solid"><fgColor rgb="{rgb}"/>'
                              f'<bgColor indexed="64"/></patternFill></fill>')
        return self.fill_ids[rgb]

    def _border(self, sides: tuple) -> int:
        if sides not in self.border_ids:
            self.border_ids[sides] = len(self.borders)
            parts = "".join(f'<{name} style="{style}"><color auto="1"/></{name}>' if style else f"<{name}/>"
                            for name, style in zip(("left", "right", "top", "bottom"), sides))
            self.borders.append(f"<border>{parts}<diagonal/></border>")
        return self.border_ids[sides]

    def get(self, bold: bool = False, fill: str | None = None, numfmt: int = 0,
            border: tuple = _NO_BORDER, wrap: bool = False) -> int:
        key = (bold, fill, numfmt, border, wrap)
        if key not in self.xf_ids:
            fill_id, border_id = self._fill(fill), self._border(border)
            attrs = [f'numFmtId="{numfmt}"', f'fontId="{1 if bold else 0}"', f'fillId="{fill_id}"',
                     f'borderId="{border_id}"', 'xfId="0"']
            for flag, name in ((bold, "applyFont"), (fill_id, "applyFill"), (border_id, "applyBorder"),
                               (numfmt, "applyNumberFormat"), (wrap, "applyAlignment")):
                if flag:
                    attrs.append(f'{name}="1"')
            align = '<alignment wrapText="1" vertical="center"/>' if wrap else ""
            self.xf_ids[key] = len(self.xfs)
            self.xfs.append(f'<xf {" ".join(attrs)}>{align}</xf>')
        return self.xf_ids[key]

    def xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
            f'<fills count="{len(self.fills)}">{"".join(self.fills)}</fills>'
            f'<borders count="{len(self.borders)}">{"".join(self.borders)}</borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            f'<cellXfs count="{len(self.xfs)}">{"".join(self.xfs)}</cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
            '</styleSheet>'
        )


def gpu_card_keys(records: list[dict]) -> list[str]:
    keys = {k for r in records for k in r["m"] if GPU_KEY_RE.match(k)}
    return sorted(keys, key=lambda k: int(k[3:])) if len(keys) >= 2 else []


def _sheet_xml(records: list[dict], title: str, styles: _XlsxStyles) -> str:
    configs: list[tuple[str, str]] = []
    for r in records:
        if (r["os"], r["platform"]) not in configs:
            configs.append((r["os"], r["platform"]))
    notes = platform_notes(records)
    metrics = XLSX_METRICS + [(k, f"GPU{k[3:]}显存峰值(GB)") for k in gpu_card_keys(records)]
    n_desc, n_met = len(XLSX_DESC_HEADERS), len(metrics)

    rows: dict[tuple, dict] = {}
    for r in sorted(records, key=record_sort_key):
        key = (r["model"], r["precision"], r["tok"], r["spec"], r["fw"], r["conc"])
        rows.setdefault(key, {})[(r["os"], r["platform"])] = r["m"]
    last_row = 2 + len(rows)

    # Column groups (first col, last col, top row): the description block, then one per platform.
    groups = [(1, n_desc, 2)] + [(n_desc + 1 + i * n_met, n_desc + (i + 1) * n_met, 1)
                                 for i in range(len(configs))]
    group_of = {c: g for g in groups for c in range(g[0], g[1] + 1)}
    last_col = groups[-1][1]

    def border(r: int, c: int) -> tuple:
        start, end, top = group_of[c]
        return ("medium" if c == start else "thin", "medium" if c == end else "thin",
                "medium" if r == top else "thin", "medium" if r == last_row else "thin")

    out_rows = []
    merges = []
    cells = [_str_cell("A1", title, styles.get(bold=True))]
    for i, (os_, plat) in enumerate(configs):
        start, end, _ = groups[i + 1]
        label = f"{os_} - {plat}"
        note = config_note_text(notes[(os_, plat)], with_sources=False)
        for c in range(start, end + 1):
            style = styles.get(bold=True, fill=_GROUP_HEADER_FILL, border=border(1, c), wrap=True)
            ref = f"{col_letter(c)}1"
            cells.append(_str_cell(ref, f"{label} | {note}" if note else label, style) if c == start
                         else _blank_cell(ref, style))
        if end > start:
            merges.append(f"{col_letter(start)}1:{col_letter(end)}1")
    out_rows.append(f'<row r="1" ht="48" customHeight="1">{"".join(cells)}</row>')

    headers = XLSX_DESC_HEADERS + [h for _cfg in configs for _key, h in metrics]
    cells = [_str_cell(f"{col_letter(c)}2", h, styles.get(bold=True, fill=_HEADER_FILL, border=border(2, c), wrap=True))
             for c, h in enumerate(headers, start=1)]
    out_rows.append(f'<row r="2" ht="32" customHeight="1">{"".join(cells)}</row>')

    band, prev_block = -1, None
    for idx, (key, per_cfg) in enumerate(rows.items()):
        rn = 3 + idx
        model, precision, tok, spec, fw, conc = key
        block = (model, precision, spec, fw, conc)
        if block != prev_block:
            band, prev_block = band + 1, block
        fill = _BAND_FILLS[band % 2]
        cells = [_str_cell(f"{col_letter(c)}{rn}", v, styles.get(fill=fill, border=border(rn, c)))
                 for c, v in enumerate((model, precision, tok, spec, fw), start=1)]
        cells.append(_num_cell(f"F{rn}", conc, styles.get(fill=fill, border=border(rn, 6))))
        for ci, cfg in enumerate(configs):
            m = per_cfg.get(cfg) or {}
            base = n_desc + 1 + ci * n_met
            for mi, (mk, _) in enumerate(metrics):
                c = base + mi
                ref = f"{col_letter(c)}{rn}"
                style = styles.get(fill=fill, numfmt=2 if mk == "ttft" else 0, border=border(rn, c))
                if mk not in m:
                    cells.append(_blank_cell(ref, style))
                else:
                    cells.append(_num_cell(ref, round(m[mk], 2) if mk == "ttft" else m[mk], style))
        out_rows.append(f'<row r="{rn}">{"".join(cells)}</row>')

    # Single-stream-only data: keep 并发数 / 聚合吞吐 columns but hide them.
    hidden_cols = set()
    if all(r["conc"] == 1 for r in records):
        agg_idx = next(i for i, (k, _) in enumerate(metrics) if k == "tps_agg")
        hidden_cols = {6} | {n_desc + 1 + ci * n_met + agg_idx for ci in range(len(configs))}
    widths = [22, 14, 16, 12, 32, 8] + [14] * (n_met * len(configs))
    hidden_attr = ' hidden="1"'
    cols_xml = "".join(
        f'<col min="{c}" max="{c}" width="{w}" customWidth="1"{hidden_attr if c in hidden_cols else ""}/>'
        for c, w in enumerate(widths, start=1))
    merge_xml = (f'<mergeCells count="{len(merges)}">'
                 + "".join(f'<mergeCell ref="{m}"/>' for m in merges) + "</mergeCells>") if merges else ""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<dimension ref="A1:{col_letter(last_col)}{last_row}"/>'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane xSplit="6" ySplit="2" topLeftCell="G3" activePane="bottomRight" state="frozen"/>'
        '</sheetView></sheetViews>'
        f'<cols>{cols_xml}</cols>'
        f'<sheetData>{"".join(out_rows)}</sheetData>'
        f'{merge_xml}'
        '</worksheet>'
    )


_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
    '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
    '</Types>'
)
_ROOT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
    '</Relationships>'
)
_WORKBOOK_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    '</Relationships>'
)


def write_xlsx(records: list[dict], out_path: Path, title: str) -> None:
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Summary" sheetId="1" r:id="rId1"/></sheets>'
        '</workbook>'
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    styles = _XlsxStyles()
    sheet = _sheet_xml(records, title, styles)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES)
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", _WORKBOOK_RELS)
        z.writestr("xl/styles.xml", styles.xml())
        z.writestr("xl/worksheets/sheet1.xml", sheet)


# ---------------------------------------------------------------------------
# HTML writer (inline SVG charts, no external scripts)
# ---------------------------------------------------------------------------

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__TITLE__</title>
<style>
  :root { --blue:#0054AE; --soft:#e8f0fb; --section:#f9f9f9; --border:#e5e7eb; --text:#262626; --muted:#6b7280; --label:#8a8a8a; }
  * { box-sizing: border-box; }
  body { font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", Roboto, Arial, sans-serif; margin:0; color:var(--text); font-size:14px; background:#fff; }
  .page { max-width:1400px; margin:0 auto; padding:24px 32px 48px; }
  h1 { margin:0 0 4px; font-size:28px; font-weight:400; border-bottom:1px solid var(--border); padding-bottom:12px; }
  .subhead { color:var(--muted); margin:6px 0 24px; font-size:13px; }
  .configure { background:var(--section); border:1px solid var(--border); border-radius:6px; padding:18px 20px; margin-bottom:24px; }
  .configure h3 { margin:0 0 14px; font-size:18px; font-weight:500; color:var(--blue); border-bottom:1px solid var(--border); padding-bottom:10px; }
  .filters { display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:18px; }
  fieldset { border:none; padding:0; margin:0; }
  fieldset.hidden { display:none; }
  legend { font-size:11px; font-weight:600; color:var(--label); text-transform:uppercase; letter-spacing:.6px; padding:0; margin-bottom:6px; }
  .check-list { border:1px solid var(--border); background:#fff; border-radius:4px; padding:6px 10px; max-height:180px; overflow-y:auto; }
  .check-list label { display:flex; align-items:center; gap:8px; padding:3px 0; font-size:13px; cursor:pointer; }
  .check-list label:hover { color:var(--blue); }
  input[type=checkbox] { accent-color:var(--blue); margin:0; }
  .actions { margin-top:6px; display:flex; gap:12px; font-size:12px; }
  .actions a { color:var(--blue); cursor:pointer; }
  .actions a:hover { text-decoration:underline; }
  .options { margin-top:16px; padding-top:14px; border-top:1px solid var(--border); display:flex; flex-wrap:wrap; gap:22px; align-items:center; }
  .options label { display:inline-flex; align-items:center; gap:8px; font-size:13px; }
  .options select { padding:5px 10px; border:1px solid #d1d5db; border-radius:3px; background:#fff; font-size:13px; min-width:110px; }
  .chart-card { background:#fff; border:1px solid var(--border); border-radius:6px; margin-bottom:18px; overflow:hidden; }
  .chart-wrap { display:grid; grid-template-columns:minmax(200px, 1fr) 4fr; border-top:4px solid var(--blue); }
  .chart-side { padding:22px 20px; background:var(--section); border-right:1px solid var(--border); }
  .chart-side .icon { width:36px; height:36px; border-radius:50%; background:var(--soft); display:inline-flex; align-items:center; justify-content:center; color:var(--blue); font-size:18px; font-weight:600; margin-bottom:10px; }
  .chart-side .title { font-size:18px; font-weight:500; color:var(--blue); margin:0 0 6px; }
  .chart-side .subtitle { font-size:12px; color:var(--muted); }
  .chart-side dl { margin:12px 0 0; font-size:12px; }
  .chart-side dt { font-weight:600; color:var(--label); text-transform:uppercase; margin-top:8px; }
  .chart-side dd { margin:2px 0 0; }
  .chart-body { padding:14px 16px 18px; min-width:0; position:relative; }
  .dl-btn { position:absolute; top:10px; right:14px; background:var(--blue); color:#fff; border:none; border-radius:3px; padding:5px 12px; font-size:12px; cursor:pointer; opacity:0; transition:opacity .15s; }
  .chart-body:hover .dl-btn { opacity:1; }
  .chart svg { display:block; }
  .legend-item { cursor:pointer; }
  .empty { color:var(--muted); padding:60px 20px; text-align:center; }
  .data-table { border-collapse:collapse; width:100%; font-size:12px; margin-top:14px; }
  .data-table th, .data-table td { border:1px solid var(--border); padding:4px 8px; text-align:center; }
  .data-table th { background:#f3f4f6; color:var(--blue); font-weight:600; }
  .data-table tr:nth-child(even) td { background:#f9fafb; }
  #tip { position:fixed; pointer-events:none; background:rgba(30,30,30,.9); color:#fff; padding:6px 9px; border-radius:4px; font-size:12px; white-space:pre; display:none; z-index:10; }
  details { margin-top:20px; background:var(--section); padding:12px 18px; border:1px solid var(--border); border-radius:6px; }
  details summary { cursor:pointer; font-weight:500; color:var(--blue); }
  .notes { display:grid; grid-template-columns:220px 1fr; gap:6px 16px; margin:12px 0 0; font-size:12px; }
  .notes dt { font-weight:600; color:var(--label); }
  .notes dd { margin:0; word-break:break-word; }
</style>
</head>
<body>
<div class="page">
<h1>Performance Reference</h1>
<div class="subhead">__TITLE__</div>
<div class="configure">
  <h3>Configure Graphs</h3>
  <div class="filters" id="filters"></div>
  <div class="options">
    <label>Data mode:
      <select id="mode"><option value="perf">性能数据</option><option value="mem">内存数据</option></select>
    </label>
    <label>Chart type:
      <select id="ctype"><option value="bar">Bar chart</option><option value="line">Line chart</option></select>
    </label>
    <label id="orientWrap">Bar orientation:
      <select id="orient"><option value="h">Horizontal</option><option value="v">Vertical</option></select>
    </label>
    <label>Y axis:
      <select id="yscale"><option value="linear">Linear</option><option value="log">Log</option></select>
    </label>
    <label><input type="checkbox" id="showLabels" checked> Show data labels</label>
    <label><input type="checkbox" id="showTable"> 显示表格数据</label>
  </div>
</div>
<div id="charts"></div>
<details open>
  <summary>Configuration notes</summary>
  <dl id="notes" class="notes"></dl>
</details>
</div>
<div id="tip"></div>
<script id="data-json" type="application/json">__DATA_JSON__</script>
<script>
(function () {
const DATA = JSON.parse(document.getElementById('data-json').textContent);
const R = DATA.records;
const SVGNS = 'http://www.w3.org/2000/svg';
const FONT = '"Segoe UI","Microsoft YaHei","PingFang SC",Arial,sans-serif';
const $ = id => document.getElementById(id);
const uniq = a => [...new Set(a)];
// Same scheme as the old plotly template: hues spread evenly around the wheel,
// saturation/lightness alternate so neighbouring series stay distinguishable.
function seriesColor(i, n) {
  const hue = (i * 360 / Math.max(n, 1)) % 360;
  return 'hsl(' + hue.toFixed(1) + ', ' + (75 + (i % 3) * 5) + '%, ' + (45 + (i % 3) * 5) + '%)';
}

function tokPart(p) {
  const s = String(p || '').trim().toUpperCase();
  const n = parseFloat(s);
  return isNaN(n) ? Infinity : (s.endsWith('K') ? n * 1024 : n);
}
const tokIn = t => tokPart(String(t).split('-')[0]);
const tokOut = t => tokPart(String(t).split('-')[1]);
const tokSort = (a, b) => tokIn(a) - tokIn(b) || tokOut(a) - tokOut(b);
function specKey(s) {
  if (s === 'off') return -1;
  const m = String(s).match(/=(\d+)/);
  return m ? Number(m[1]) : 1e9;
}
const platKey = r => r.os + '|' + r.platform;
const modelKey = r => r.model + '|' + r.precision;

const platOses = {};
R.forEach(r => { (platOses[r.platform] = platOses[r.platform] || new Set()).add(r.os); });
const platInfo = {};
R.forEach(r => { platInfo[platKey(r)] = { os: r.os, platform: r.platform }; });
function platLabel(k) {
  const p = platInfo[k];
  return platOses[p.platform].size > 1 ? p.platform + ' (' + p.os + ')' : p.platform;
}

const byText = (a, b) => String(a).localeCompare(String(b));
const DIMS = [
  { id: 'os', title: 'OS', key: r => r.os, label: k => k, sort: byText },
  { id: 'plat', title: 'Platform', key: platKey, label: platLabel },
  { id: 'model', title: 'Model', key: modelKey, label: k => k.split('|').join(' ').trim(), sort: byText },
  { id: 'fw', title: 'Inference Framework', key: r => r.fw, label: k => k, sort: byText },
  { id: 'spec', title: '投机解码', key: r => r.spec, label: k => k, sort: (a, b) => specKey(a) - specKey(b) || byText(a, b) },
  { id: 'tok', title: 'Input / Output Tokens', key: r => r.tok, label: k => k, sort: tokSort,
    def: k => tokIn(k) >= 1024 && tokIn(k) <= 65536 },
  { id: 'conc', title: '并发数 (Batch Size)', key: r => String(r.conc), label: k => k, sort: (a, b) => a - b },
];
const DIM = {};
const sel = {};
DIMS.forEach(d => {
  DIM[d.id] = d;
  d.values = uniq(R.map(d.key));
  if (d.sort) d.values.sort(d.sort);
  sel[d.id] = new Set(d.values.filter(v => !d.def || d.def(v)));
  if (!sel[d.id].size) sel[d.id] = new Set(d.values);
});
DIM.spec.hidden = DIM.spec.values.every(v => v === 'off');
DIM.conc.hidden = DIM.conc.values.every(v => v === '1');
const hidden = new Set();

function items(d) {
  return d.id === 'plat' ? d.values.filter(k => sel.os.has(platInfo[k].os)) : d.values;
}

function fillList(d) {
  const list = $('f_' + d.id);
  list.innerHTML = '';
  items(d).forEach(k => {
    const lab = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.checked = sel[d.id].has(k);
    cb.addEventListener('change', () => {
      cb.checked ? sel[d.id].add(k) : sel[d.id].delete(k);
      if (d.id === 'os') fillList(DIM.plat);
      render();
    });
    const span = document.createElement('span');
    span.textContent = d.label(k);
    lab.append(cb, span);
    list.appendChild(lab);
  });
}

function buildFilters() {
  const box = $('filters');
  DIMS.forEach(d => {
    const fs = document.createElement('fieldset');
    if (d.hidden) fs.className = 'hidden';
    const lg = document.createElement('legend');
    lg.textContent = d.title;
    const list = document.createElement('div');
    list.className = 'check-list';
    list.id = 'f_' + d.id;
    const act = document.createElement('div');
    act.className = 'actions';
    [['全选', true], ['清空', false]].forEach(([txt, on]) => {
      const a = document.createElement('a');
      a.textContent = txt;
      a.addEventListener('click', () => {
        items(d).forEach(k => on ? sel[d.id].add(k) : sel[d.id].delete(k));
        fillList(d);
        if (d.id === 'os') fillList(DIM.plat);
        render();
      });
      act.appendChild(a);
    });
    fs.append(lg, list, act);
    box.appendChild(fs);
    fillList(d);
  });
}

// ---------- metric specs ----------
const hasConc = R.some(r => r.conc > 1);
const gpuKeys = uniq(R.flatMap(r => Object.keys(r.m).filter(k => /^gpu\d+$/.test(k))))
  .sort((a, b) => Number(a.slice(3)) - Number(b.slice(3)));
function metricSpecs(mode) {
  if (mode === 'mem') {
    const s = [
      { k: 'sys_mem', title: 'System Memory Peak', sub: '系统内存峰值 · lower is better', unit: 'GB', icon: 'M' },
      { k: 'gpu_mem', title: 'GPU Memory Peak', sub: 'GPU 显存峰值(合计) · lower is better', unit: 'GB', icon: 'G' },
    ];
    if (gpuKeys.length >= 2) gpuKeys.forEach(k => s.push({ k, title: k.toUpperCase() + ' Memory Peak',
      sub: k.toUpperCase() + ' 显存峰值 · lower is better', unit: 'GB', icon: 'G' }));
    return s;
  }
  const s = [
    { k: 'ttft', title: 'First-token Latency', sub: 'TTFT · lower is better', unit: 's', icon: 'L' },
    { k: 'tps_req', title: 'Per-request Decode Speed', sub: '单请求解码 TPS · higher is better', unit: 'tokens/s', icon: 'T' },
  ];
  if (hasConc) s.push({ k: 'tps_agg', title: 'Aggregate Throughput',
    sub: '聚合吞吐 (全部并发请求输出 tokens / 墙钟时间) · higher is better', unit: 'tokens/s', icon: 'A' });
  return s;
}

// ---------- SVG helpers ----------
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function text(parent, x, y, s, attrs) {
  const t = el('text', Object.assign({ x, y }, attrs || {}), parent);
  t.textContent = s;
  return t;
}
const mctx = document.createElement('canvas').getContext('2d');
function tw(s, size) { mctx.font = (size || 12) + 'px ' + FONT; return mctx.measureText(String(s)).width; }
function fmt(v) { const a = Math.abs(v); return a >= 1000 ? v.toFixed(0) : a >= 100 ? v.toFixed(1) : v.toFixed(2); }
function fmtTick(v) { return Math.abs(v) >= 1000 ? String(Math.round(v)) : String(Number(v.toPrecision(4))); }
function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}
function makeScale(vals, log, len) {
  if (log) {
    const pos = vals.filter(v => v > 0);
    let lo = Math.floor(Math.log10(Math.min(...pos))), hi = Math.ceil(Math.log10(Math.max(...pos)));
    if (hi === lo) hi = lo + 1;
    const ticks = [];
    for (let e = lo; e <= hi; e++) ticks.push(Math.pow(10, e));
    return { f: v => v > 0 ? (Math.log10(v) - lo) / (hi - lo) * len : 0, ticks };
  }
  const mx = Math.max(...vals, 0) || 1;
  const step = niceStep(mx / 5);
  let top = Math.ceil(mx / step) * step;
  if ((top - mx) / top < 0.12) top += step;  // headroom for data labels
  const ticks = [];
  for (let t = 0; t <= top + step / 2; t += step) ticks.push(t);
  return { f: v => v / top * len, ticks };
}

function legendLayout(series, width) {
  const rows = [[]];
  let x = 0;
  series.forEach(s => {
    const w = 18 + tw(s.name) + 18;
    if (x + w > width && rows[rows.length - 1].length) { rows.push([]); x = 0; }
    rows[rows.length - 1].push({ s, x, w });
    x += w;
  });
  return rows;
}

function drawChart(holder, spec, series, cats, opts) {
  const visible = series.filter(s => !hidden.has(s.key));
  const W = Math.max(holder.clientWidth || 900, 480);
  const svg = el('svg', { xmlns: SVGNS, width: W, style: 'font-family:' + FONT });
  el('rect', { x: 0, y: 0, width: W, height: '100%', fill: '#fff' }, svg);
  text(svg, 8, 20, spec.title + ' (' + spec.unit + ')', { 'font-size': 14, 'font-weight': 600, fill: '#0054AE' });

  const vals = visible.flatMap(s => s.vals).filter(v => v !== null && (!opts.log || v > 0));
  const horizontal = opts.type === 'bar' && opts.orient === 'h';
  const legendRows = legendLayout(series, W - 24);
  legendRows.forEach((row, ri) => row.forEach(({ s, x }) => {
    const g = el('g', { class: 'legend-item', opacity: hidden.has(s.key) ? 0.3 : 1 }, svg);
    const y = 32 + ri * 20;
    el('rect', { x: 12 + x, y, width: 12, height: 12, rx: 2, fill: s.color }, g);
    text(g, 12 + x + 18, y + 10, s.name, { 'font-size': 12 });
    g.addEventListener('click', () => { hidden.has(s.key) ? hidden.delete(s.key) : hidden.add(s.key); render(); });
  }));
  const top = 32 + legendRows.length * 20 + 16;
  let plotBottom;

  if (!vals.length) {
    text(svg, W / 2, top + 40, '无数据', { 'text-anchor': 'middle', fill: '#6b7280' });
    plotBottom = top + 70;
  } else if (horizontal) {
    const nv = visible.length;
    const barH = nv > 8 ? 10 : 14;
    const band = nv * barH + 14;
    const plotH = cats.length * band;
    const left = Math.max(...cats.map(c => tw(c))) + 20;
    const right = opts.labels ? 56 : 16;
    const plotW = W - left - right;
    const sc = makeScale(vals, opts.log, plotW);
    sc.ticks.forEach(t => {
      const x = left + sc.f(t);
      el('line', { x1: x, x2: x, y1: top, y2: top + plotH, stroke: '#e5e7eb' }, svg);
      text(svg, x, top + plotH + 16, fmtTick(t), { 'text-anchor': 'middle', 'font-size': 11, fill: '#6b7280' });
    });
    text(svg, left + plotW / 2, top + plotH + 34, spec.unit, { 'text-anchor': 'middle', 'font-size': 12, fill: '#6b7280' });
    cats.forEach((c, ci) => {
      const y0 = top + ci * band;
      text(svg, left - 8, y0 + band / 2 + 4, c, { 'text-anchor': 'end', 'font-size': 12 });
      visible.forEach((s, si) => {
        const v = s.vals[ci];
        if (v === null || (opts.log && v <= 0)) return;
        const y = y0 + 7 + si * barH;
        const w = Math.max(sc.f(v), 1);
        el('rect', { x: left, y, width: w, height: barH - 2, fill: s.color,
          'data-tip': s.name + '\n' + c + ': ' + fmt(v) + ' ' + spec.unit }, svg);
        if (opts.labels) text(svg, left + w + 4, y + barH / 2 + 2, fmt(v), { 'font-size': 10, fill: '#374151' });
      });
    });
    el('line', { x1: left, x2: left, y1: top, y2: top + plotH, stroke: '#9ca3af' }, svg);
    plotBottom = top + plotH + 46;
  } else {
    const plotH = 360;
    const sc = makeScale(vals, opts.log, plotH);
    const left = Math.max(...sc.ticks.map(t => tw(fmtTick(t), 11))) + 36;
    const plotW = W - left - 16;
    const band = plotW / cats.length;
    const rotate = Math.max(...cats.map(c => tw(c))) > band - 6;
    sc.ticks.forEach(t => {
      const y = top + plotH - sc.f(t);
      el('line', { x1: left, x2: left + plotW, y1: y, y2: y, stroke: '#e5e7eb' }, svg);
      text(svg, left - 6, y + 4, fmtTick(t), { 'text-anchor': 'end', 'font-size': 11, fill: '#6b7280' });
    });
    const yMid = top + plotH / 2;
    text(svg, 12, yMid, spec.unit, { 'text-anchor': 'middle', 'font-size': 12, fill: '#6b7280',
      transform: 'rotate(-90 12 ' + yMid + ')' });
    cats.forEach((c, ci) => {
      const cx = left + ci * band + band / 2;
      const y = top + plotH + 16;
      if (rotate) text(svg, cx, y, c, { 'text-anchor': 'end', 'font-size': 12, transform: 'rotate(-35 ' + cx + ' ' + y + ')' });
      else text(svg, cx, y, c, { 'text-anchor': 'middle', 'font-size': 12 });
    });
    const yOf = v => top + plotH - sc.f(v);
    if (opts.type === 'bar') {
      const bw = band * 0.8 / Math.max(visible.length, 1);
      visible.forEach((s, si) => s.vals.forEach((v, ci) => {
        if (v === null || (opts.log && v <= 0)) return;
        const x = left + ci * band + band * 0.1 + si * bw;
        const y = yOf(v);
        el('rect', { x, y, width: Math.max(bw - 1, 1), height: top + plotH - y, fill: s.color,
          'data-tip': s.name + '\n' + cats[ci] + ': ' + fmt(v) + ' ' + spec.unit }, svg);
        if (!opts.labels) return;
        const lx = x + bw / 2;
        if (bw >= 26) text(svg, lx, y - 4, fmt(v), { 'text-anchor': 'middle', 'font-size': 10, fill: '#374151' });
        else text(svg, lx + 3, y - 4, fmt(v), { 'font-size': 10, fill: '#374151', transform: 'rotate(-90 ' + (lx + 3) + ' ' + (y - 4) + ')' });
      }));
    } else {
      visible.forEach(s => {
        let d = '', pen = false;
        s.vals.forEach((v, ci) => {
          if (v === null || (opts.log && v <= 0)) { pen = false; return; }
          d += (pen ? 'L' : 'M') + (left + ci * band + band / 2) + ' ' + yOf(v);
          pen = true;
        });
        el('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2 }, svg);
        s.vals.forEach((v, ci) => {
          if (v === null || (opts.log && v <= 0)) return;
          const cx = left + ci * band + band / 2, cy = yOf(v);
          el('circle', { cx, cy, r: 4, fill: s.color, 'data-tip': s.name + '\n' + cats[ci] + ': ' + fmt(v) + ' ' + spec.unit }, svg);
          if (opts.labels) text(svg, cx, cy - 8, fmt(v), { 'text-anchor': 'middle', 'font-size': 10, fill: '#374151' });
        });
      });
    }
    el('line', { x1: left, x2: left + plotW, y1: top + plotH, y2: top + plotH, stroke: '#9ca3af' }, svg);
    plotBottom = top + plotH + (rotate ? Math.max(...cats.map(x => tw(x))) * 0.6 + 26 : 30);
  }

  const H = plotBottom + 12;
  svg.setAttribute('height', H);
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  holder.appendChild(svg);
  return svg;
}

function downloadPng(svg, name) {
  const w = Number(svg.getAttribute('width')), h = Number(svg.getAttribute('height'));
  const src = new XMLSerializer().serializeToString(svg);
  const img = new Image();
  img.onload = () => {
    const cv = document.createElement('canvas');
    cv.width = w * 2; cv.height = h * 2;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.scale(2, 2);
    ctx.drawImage(img, 0, 0);
    const a = document.createElement('a');
    a.download = name + '.png';
    a.href = cv.toDataURL('image/png');
    document.body.appendChild(a);
    a.click();
    a.remove();
  };
  img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(src);
}

function buildTable(series, cats, spec) {
  const tbl = document.createElement('table');
  tbl.className = 'data-table';
  const head = tbl.insertRow();
  [spec.title + ' (' + spec.unit + ')'].concat(cats).forEach(h => {
    const th = document.createElement('th');
    th.textContent = h;
    head.appendChild(th);
  });
  series.filter(s => !hidden.has(s.key)).forEach(s => {
    const tr = tbl.insertRow();
    tr.insertCell().textContent = s.name;
    s.vals.forEach(v => { tr.insertCell().textContent = v === null ? '-' : fmt(v); });
  });
  return tbl;
}

function chartCard(spec) {
  const card = document.createElement('div');
  card.className = 'chart-card';
  card.innerHTML = '<div class="chart-wrap"><div class="chart-side"><div class="icon"></div><div class="title"></div>' +
    '<div class="subtitle"></div><dl><dt>Unit</dt><dd class="unit"></dd><dt>X Axis</dt><dd>input-output tokens</dd></dl></div>' +
    '<div class="chart-body"><button class="dl-btn">Download PNG</button><div class="chart"></div><div class="tbl"></div></div></div>';
  card.querySelector('.icon').textContent = spec.icon;
  card.querySelector('.title').textContent = spec.title;
  card.querySelector('.subtitle').textContent = spec.sub;
  card.querySelector('.unit').textContent = spec.unit;
  return card;
}

// ---------- render ----------
const SERIES_DIMS = ['plat', 'model', 'fw', 'spec', 'conc'];
function render() {
  const box = $('charts');
  box.innerHTML = '';
  $('orientWrap').style.display = $('ctype').value === 'bar' ? '' : 'none';
  const missing = DIMS.filter(d => !d.hidden && !items(d).some(k => sel[d.id].has(k)));
  if (missing.length) {
    box.innerHTML = '<div class="empty"></div>';
    box.firstChild.textContent = '请至少在以下筛选组中选择一项：' + missing.map(d => d.title).join('、');
    return;
  }
  const filtered = R.filter(r => DIMS.every(d => sel[d.id].has(d.key(r))));
  if (!filtered.length) {
    box.innerHTML = '<div class="empty">当前筛选条件下没有数据</div>';
    return;
  }
  const groups = new Map();
  filtered.forEach(r => {
    const key = SERIES_DIMS.map(id => DIM[id].key(r)).join('\u00a7');
    if (!groups.has(key)) groups.set(key, { key, r, recs: new Map() });
    groups.get(key).recs.set(r.tok, r);
  });
  const platOrder = DIM.plat.values;
  const series = [...groups.values()].sort((a, b) =>
    platOrder.indexOf(platKey(a.r)) - platOrder.indexOf(platKey(b.r)) ||
    byText(modelKey(a.r), modelKey(b.r)) || byText(a.r.fw, b.r.fw) ||
    specKey(a.r.spec) - specKey(b.r.spec) || a.r.conc - b.r.conc);
  // Full names so a downloaded PNG still tells platform / model / framework apart.
  series.forEach((s, i) => {
    s.color = seriesColor(i, series.length);
    const parts = [s.r.os + ' - ' + s.r.platform, DIM.model.label(modelKey(s.r)), s.r.fw, 'Spec:' + s.r.spec];
    if (hasConc) parts.push('Conc=' + s.r.conc);
    s.name = parts.join(' | ');
  });
  const cats = uniq(filtered.map(r => r.tok)).sort(tokSort);
  const opts = { type: $('ctype').value, orient: $('orient').value, log: $('yscale').value === 'log',
                 labels: $('showLabels').checked };

  metricSpecs($('mode').value).forEach(spec => {
    const data = series.map(s => Object.assign({}, s, { vals: cats.map(c => {
      const r = s.recs.get(c);
      const v = r ? r.m[spec.k] : undefined;
      return v === undefined || v === null ? null : v;
    }) }));
    if (data.every(s => s.vals.every(v => v === null))) return;
    const card = chartCard(spec);
    box.appendChild(card);
    const svg = drawChart(card.querySelector('.chart'), spec, data, cats, opts);
    card.querySelector('.dl-btn').addEventListener('click', () => downloadPng(svg, spec.title.replace(/\s+/g, '-').toLowerCase()));
    if ($('showTable').checked) card.querySelector('.tbl').appendChild(buildTable(data, cats, spec));
  });
  if (!box.children.length) box.innerHTML = '<div class="empty">当前筛选条件下没有该类数据</div>';
}

const tip = $('tip');
document.addEventListener('mousemove', e => {
  const t = e.target.closest ? e.target.closest('[data-tip]') : null;
  if (!t) { tip.style.display = 'none'; return; }
  tip.textContent = t.getAttribute('data-tip');
  tip.style.display = 'block';
  tip.style.left = (e.clientX + 14) + 'px';
  tip.style.top = (e.clientY + 14) + 'px';
});

const notes = $('notes');
(DATA.notes || []).forEach(n => {
  const dt = document.createElement('dt');
  dt.textContent = n.label;
  const dd = document.createElement('dd');
  dd.textContent = n.value;
  notes.append(dt, dd);
});

buildFilters();
['mode', 'ctype', 'orient', 'yscale', 'showLabels', 'showTable'].forEach(id => $(id).addEventListener('change', render));
let resizeTimer = null;
window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 200); });
render();
})();
</script>
</body>
</html>
"""


def build_html(records: list[dict], title: str) -> str:
    keep = ("os", "platform", "model", "precision", "fw", "spec", "conc", "tok", "m")
    data = {
        "records": [{k: r[k] for k in keep} for r in sorted(records, key=record_sort_key)],
        "notes": [{"label": f"{os_} - {plat}", "value": config_note_text(n, with_sources=True)}
                  for (os_, plat), n in platform_notes(records).items()],
    }
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (HTML_TEMPLATE
            .replace("__TITLE__", html.escape(title))
            .replace("__DATA_JSON__", data_json))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="*", help="CSV/xlsx files and/or directories (default: this script's directory)")
    parser.add_argument("-o", "--output", default=None, help="Output HTML (default: bench_summary.html in the first input's folder)")
    parser.add_argument("--xlsx", dest="xlsx_output", default=None, help="Output xlsx (default: HTML path with .xlsx)")
    parser.add_argument("--no-xlsx", action="store_true", help="Do not write the xlsx")
    parser.add_argument("-t", "--title", default="Benchmark Summary", help="Report title")
    parser.add_argument("--legacy-llama-os", default="Windows",
                        help="OS for legacy llama.cpp CSVs / xlsx configs without an OS hint (default: Windows)")
    args = parser.parse_args()

    inputs = args.inputs or [str(Path(__file__).resolve().parent)]
    first = Path(inputs[0])
    out_dir = first if first.is_dir() else first.parent
    html_path = Path(args.output) if args.output else out_dir / "bench_summary.html"
    xlsx_path = None if args.no_xlsx else (Path(args.xlsx_output) if args.xlsx_output
                                           else html_path.with_suffix(".xlsx"))

    exclude = {p.resolve() for p in (html_path, xlsx_path) if p}
    paths = discover_inputs(inputs, exclude)
    if not paths:
        print("No CSV/xlsx inputs found.")
        sys.exit(1)

    records = build_dataset(paths, args.legacy_llama_os)
    if not records:
        print("No valid benchmark data parsed from the inputs.")
        sys.exit(1)

    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(build_html(records, args.title), encoding="utf-8")
    configs = {(r["os"], r["platform"]) for r in records}
    print(f"Wrote {html_path}  (inputs: {len(paths)}, platforms: {len(configs)}, data points: {len(records)})")
    if xlsx_path:
        write_xlsx(records, xlsx_path, args.title)
        print(f"Wrote {xlsx_path}")


if __name__ == "__main__":
    main()
