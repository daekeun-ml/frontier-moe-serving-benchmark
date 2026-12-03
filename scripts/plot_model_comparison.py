"""Plot throughput and single-request latency from saved benchmarks.

From the repository root: python3 -m scripts.plot_model_comparison --font-dir DIR
Install Pretendard 1.3.9 or point DIR at the Regular and SemiBold static TTFs:
https://github.com/orioncactus/pretendard/releases/tag/v1.3.9
To run nature-figure layout QA, add its scripts directory to PYTHONPATH and
pass --audit-dir DIR. Rendering does not start a server or benchmark.
"""

import argparse
import math
from itertools import chain
from pathlib import Path
from statistics import quantiles

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

from runner import bench, current, models, results


MODEL_NAMES = {
    "ergo-mxfp4": "Amazon Ergo",
    "deepseek-v4.1-flash-1017": "DeepSeek-V4.1-Flash-1017",
    "inkling-2-small-mxfp8": "Inkling-2-Small-MXFP8",
    "glm-5.2-fp8": "GLM-5.2-FP8",
    "deepseek-v4-pro-fp8": "DeepSeek-V4-Pro-FP8",
    "mimo-2.5-pro-fp8": "MiMo-V2.5-Pro-FP8",
    "ring-2.6-1t-fp8": "Ring-2.6-1T-FP8",
    "inkling-nvfp4": "Inkling-NVFP4",
    "nemotron-3-ultra-bf16": "Nemotron-3-Ultra-BF16",
    "ax-k2-fp8": "A.X-K2-FP8",
    "k-exaone-2.0-fp8": "K-EXAONE-2.0-FP8",
    "k-exaone-2.0-nvfp4": "K-EXAONE-2.0-NVFP4",
}
MODES = {"off": "off", "mtp": "MTP", "dspark": "DSpark"}
# The same five workloads retain their colours and top-to-bottom positions in every model group.
WORKLOADS = {
    "s1-single": ("S1 Single request", "#79838F"),
    "s2-chat": ("S2 Chat", "#84B5C5"),
    "s3-highload": ("S3 High load", "#285A78"),
    "s4-summarize": ("S4 Long input", "#CC9C59"),
    "s5-codegen": ("S5 Long output", "#638C77"),
}
PERCENTILES = {50: "#9DADB5", 95: "#508895", 99: "#254B68"}
LATENCY_METRICS = {
    "ttft": ("Time to first token", "ttfts"),
    "itl": ("Inter-token latency", "itls"),
    "e2el": ("End-to-end latency", "latencies"),
}


def single_request_latency(run):
    data = run.data
    n = bench.BY_KEY["s1-single"].num_prompts
    if (data["max_concurrency"] != 1 or run.meta["warmup"] is not True
            or data["output_lens"] != [bench.BY_KEY["s1-single"].output_len] * n):
        raise ValueError(f"Unexpected single-request conditions for {run.meta['model_key']}")
    values = {}
    for metric, (_, field) in LATENCY_METRICS.items():
        samples = data[field]
        if len(samples) != n:
            raise ValueError(f"Missing {field} for {run.meta['model_key']}")
        if metric == "itl":
            # The streaming client records one interval per successive content chunk.
            samples = list(chain.from_iterable(samples))
        percentiles = quantiles(samples, n=100, method="inclusive")
        values[metric] = {}
        for p in PERCENTILES:
            ms = run.get(f"p{p}_{metric}_ms")
            if ms is None or ms <= 0 or not math.isclose(ms, percentiles[p - 1] * 1000):
                raise ValueError(f"P{p} {metric} disagrees with the samples for {run.meta['model_key']}")
            values[metric][p] = ms
    return values


def load_measurements():
    throughput, latency = {}, {}
    for model in models.all_models():
        throughput[model.key], latency[model.key] = {}, {}
        for method in ("off", *model.decoding_methods()):
            folder = current.saved_result_dir(model, method)
            runs = {r.scenario: r for r in results.load(folder)}
            values = {}
            for scenario in bench.SCENARIOS:
                run = runs[scenario.key]
                value = run.get("output_throughput")
                if (run.meta["model_key"] != model.key or run.meta["mode"] != "current"
                        or results.decoding_method(run.meta) != method
                        or run.data["completed"] != scenario.num_prompts or run.data["failed"]
                        or value is None or not math.isfinite(value) or value <= 0):
                    raise ValueError(f"Invalid measurement in {folder}/{scenario.key}.json")
                values[scenario.key] = value
            throughput[model.key][method] = values
            latency[model.key][method] = single_request_latency(runs["s1-single"])
    return throughput, latency


def set_typography(font_dir):
    if font_dir:
        for weight in ("Regular", "SemiBold"):
            font_manager.fontManager.addfont(font_dir / f"Pretendard-{weight}.ttf")
    for weight, expected in (("normal", 400), ("semibold", 600)):
        properties = font_manager.FontProperties(family="Pretendard", weight=weight)
        path = font_manager.findfont(properties, fallback_to_default=False)
        entry = font_manager.ttfFontProperty(font_manager.get_font(path))
        if entry.name != "Pretendard" or entry.weight != expected:
            raise ValueError("Specify the Pretendard Regular and SemiBold TTFs with --font-dir")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Pretendard"],
        "font.size": 7.2, "text.color": "#19272C", "axes.labelcolor": "#19272C",
        "axes.linewidth": 0.55, "axes.edgecolor": "#65737A",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#435159", "ytick.color": "#435159",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    })


def throughput_figure(data):
    """Compare all three decoding modes on one page with a common scale."""
    fig, axes = plt.subplots(1, len(MODES), sharey=True, figsize=(183 / 25.4, 130 / 25.4))
    fig.subplots_adjust(left=0.217, right=0.982, bottom=0.106, top=0.873, wspace=0.13)
    order = sorted(data, key=lambda m: data[m]["off"]["s3-highload"], reverse=True)
    overall_peak = max(value for profiles in data.values() for values in profiles.values()
                       for value in values.values())
    ceiling = math.ceil(overall_peak / 500) * 500
    offsets = [-0.30, -0.15, 0.0, 0.15, 0.30]
    for ax, method in zip(axes, MODES, strict=True):
        ax.set_xlim(0, ceiling)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_yticks(range(len(order)), [MODEL_NAMES[m] for m in order], fontsize=7.2)
        ax.tick_params(axis="y", pad=4, length=0)
        ax.tick_params(axis="x", length=2.5, width=0.55, pad=3, labelsize=7.1)
        ax.set_xticks(range(0, ceiling + 1, 2000))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D8DFE1", linewidth=0.45)
        for row, model in enumerate(order):
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, facecolor="#F4F6F6", linewidth=0, zorder=0)
            profile = data[model].get(method)
            if profile is None:
                ax.text(75, row, "n/a", va="center", color="#6C777D", fontsize=7.1)
                continue
            for offset, (key, (_, color)) in zip(offsets, WORKLOADS.items(), strict=True):
                ax.barh(row + offset, profile[key], height=0.13, color=color, linewidth=0, zorder=2)
        letter = {"off": "a", "mtp": "b", "dspark": "c"}[method]
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 4),
                    textcoords="offset points", va="bottom", weight="semibold", fontsize=9.5)
        ax.annotate("Decoding off" if method == "off" else MODES[method], (0, 1),
                    xycoords="axes fraction", xytext=(10, 4), textcoords="offset points",
                    va="bottom", fontsize=8.6)
    handles = [Patch(label=label, facecolor=color, linewidth=0) for label, color in WORKLOADS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.989), ncol=5,
               fontsize=7.4, handlelength=1.05, handleheight=0.8, handletextpad=0.4, columnspacing=1.25)
    fig.supxlabel("Server-wide output throughput (tok/s)", x=0.58, y=0.015, fontsize=8.3)
    return fig


def latency_figure(data, method):
    """Each panel has its own millisecond scale, fixed across decoding options."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(183 / 25.4, 119 / 25.4))
    fig.subplots_adjust(left=0.218, right=0.982, bottom=0.114, top=0.843, wspace=0.18)
    order = sorted(data, key=lambda m: data[m]["off"]["e2el"][50])
    for col, ((metric, (title, _)), ax) in enumerate(zip(LATENCY_METRICS.items(), axes, strict=True)):
        peak = max(profile[metric][99] for modes in data.values() for profile in modes.values())
        # Use 1, 2, 5 or 10 times a power of ten for readable ticks on narrow panels.
        magnitude = 10 ** math.floor(math.log10(peak / 3))
        step = next(n * magnitude for n in (1, 2, 5, 10) if n * magnitude >= peak / 3)
        ceiling = math.ceil(peak / step) * step
        ax.set_xlim(0, ceiling)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xticks([i * step for i in range(round(ceiling / step) + 1)])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.tick_params(axis="x", length=2.5, width=0.55, pad=3, labelsize=7.1)
        ax.set_yticks(range(len(order)), [MODEL_NAMES[m] for m in order], fontsize=7.2)
        ax.tick_params(axis="y", pad=4, length=0)
        ax.spines["left"].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D8DFE1", linewidth=0.45)
        for row, model in enumerate(order):
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, facecolor="#F4F6F6", linewidth=0, zorder=0)
            values = data[model].get(method)
            if values is None:
                ax.text(0.022 * ceiling, row, "n/a", va="center", color="#6C777D", fontsize=7.1)
                continue
            for offset, (p, color) in zip((-0.22, 0, 0.22), PERCENTILES.items(), strict=True):
                ax.barh(row + offset, values[metric][p], height=0.18, color=color, linewidth=0)
        ax.annotate("abc"[col], (0, 1), xycoords="axes fraction", xytext=(0, 5),
                    textcoords="offset points", va="bottom", weight="semibold", fontsize=9.5)
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(10, 5),
                    textcoords="offset points", va="bottom", fontsize=8.3)
    fig.text(0.022, 0.967, f"Speculative decoding {MODES[method]}", va="top", weight="semibold", fontsize=9)
    handles = [Patch(label=f"P{p}", facecolor=color) for p, color in PERCENTILES.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.989, 0.983), ncol=3,
               fontsize=7.8, handlelength=1, handletextpad=0.4, columnspacing=1.25)
    fig.supxlabel("Latency (ms, lower is better)", x=0.60, y=0.016, fontsize=8.3)
    return fig


def update_latency_tables(data):
    sources = {
        (model.key, method): (current.saved_result_dir(model, method) / "s1-single.json")
        .relative_to(models.REPO_ROOT).as_posix()
        for model in models.all_models() for method in ("off", *model.decoding_methods())
    }
    begin, end = "<!-- latency tables -->", "<!-- end latency tables -->"
    for filename, model_header, titles in (
        ("README.md", "Model", ("Time to first token (TTFT)", "Inter-token latency (ITL)", "End-to-end latency (E2EL)")),
        ("README_ko.md", "모델", ("첫 토큰 지연 (TTFT)", "스트리밍 청크 간격 (ITL)", "전체 응답 시간 (E2EL)")),
    ):
        blocks = []
        for metric, title in zip(LATENCY_METRICS, titles, strict=True):
            lines = [f"### {title}", "", f"| {model_header} | P50 (ms) | P95 (ms) | P99 (ms) |",
                     "|---|---:|---:|---:|"]
            for model, label in MODEL_NAMES.items():
                cells = []
                for p in PERCENTILES:
                    values = []
                    for method in MODES:
                        if method not in data[model]:
                            values.append("-")
                            continue
                        ms = data[model][method][metric][p]
                        text = f"{ms:,.2f}" if metric == "itl" else f"{ms:,.1f}"
                        if metric == "ttft" and p == 50:
                            text = f"[{text}]({sources[model, method]})"
                        values.append(text)
                    cells.append(" / ".join(values))
                lines.append("| " + " | ".join([label, *cells]) + " |")
            blocks.append("\n".join(lines))
        path = models.REPO_ROOT / filename
        before, section = path.read_text(encoding="utf-8").split(begin)
        _, after = section.split(end)
        path.write_text(before + begin + "\n\n" + "\n\n".join(blocks) + "\n\n" + end + after, encoding="utf-8")


def audit(fig, prefix):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    prefix.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(fig, json_out=prefix.with_suffix(".json"),
                                       require_panel_labels=True, strict=True)
    fig.savefig(prefix.with_suffix(".svg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path, help="Directory with the two Pretendard static TTFs")
    parser.add_argument("--audit-dir", type=Path, help="Optional nature-figure geometry reports")
    args = parser.parse_args()
    set_typography(args.font_dir)
    throughput, latency = load_measurements()
    update_latency_tables(latency)
    images = models.REPO_ROOT / "images"
    out = images / "throughput"
    out.mkdir(exist_ok=True)
    fig = throughput_figure(throughput)
    if args.audit_dir:
        audit(fig, args.audit_dir / "throughput")
    fig.savefig(out / "throughput.pdf", metadata={"CreationDate": None, "Title": "MoE serving throughput"})
    fig.savefig(out / "throughput.png", dpi=600)
    plt.close(fig)

    out = images / "latency"
    out.mkdir(exist_ok=True)
    with PdfPages(out / "latency.pdf", metadata={"CreationDate": None, "Title": "Single-request latency"}) as pdf:
        for method in MODES:
            fig = latency_figure(latency, method)
            if args.audit_dir:
                audit(fig, args.audit_dir / f"latency-{method}")
            fig.savefig(out / f"{method}.png", dpi=600)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
