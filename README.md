# model-budget-ci

[![CI](https://github.com/rishii-hub/model-budget-ci/actions/workflows/ci.yml/badge.svg)](https://github.com/rishii-hub/model-budget-ci/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/rishii-hub/model-budget-ci)](https://github.com/rishii-hub/model-budget-ci/releases)
[![License](https://img.shields.io/github/license/rishii-hub/model-budget-ci)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

**Ship ONNX model changes with the same confidence as code changes.** `model-budget-ci` turns file size, CPU latency, peak memory, and output drift into explicit CI gates, blocking bloated, slower, or behavior-changing models before they merge.

## Why model-budget-ci?

- **Four quality dimensions in one gate:** absolute limits and baseline-relative regressions for model size, p50/p95 latency, and peak RSS.
- **Behavioral regression checks:** compare candidate and baseline outputs with cosine similarity, L2 distance, and KL divergence.
- **Repeatable benchmarks:** warmups, seeded inputs, configurable thread counts, and an isolated ONNX Runtime process for every benchmark.
- **Reusable baselines:** compare against a baseline ONNX model or a checked-in JSON metrics snapshot.
- **CI-native output:** machine-readable JSON, a Markdown scorecard, a GitHub Job Summary, and meaningful exit codes.
- **Cross-platform memory metrics:** Linux/macOS `resource.getrusage` and Windows `psutil` peak working-set measurements.

## Installation

Python 3.12 or newer is required.

```bash
python -m pip install .
```

This installs the `model-budget-ci` command and its runtime dependencies. For development or to run the ONNX demo generator, install the optional dependencies too:

```bash
python -m pip install ".[dev]"
```

## Local quickstart

### 1. Create a budget

```bash
model-budget-ci init
```

The command writes a commented `budget.toml`. It refuses to overwrite an existing file unless you pass `--force`; use `--out PATH` to choose another destination.

### 2. Save a reusable baseline

```bash
model-budget-ci baseline \
  --model models/baseline.onnx \
  --config budget.toml \
  --out baseline.json
```

The JSON snapshot contains benchmark metrics and environment metadata, but deliberately excludes model outputs. It supports size, latency, and memory regressions; output-drift checks are skipped because drift requires both models' outputs.

### 3. Check a candidate

```bash
model-budget-ci check \
  --candidate models/candidate.onnx \
  --config budget.toml \
  --baseline-json baseline.json \
  --json-out model-budget-report.json \
  --markdown-out model-budget-report.md
```

To enable every check, including output drift, replace `--baseline-json baseline.json` with `--baseline models/baseline.onnx`. The two baseline options are mutually exclusive. When a baseline ONNX model is used, both inference runs receive the same seeded or user-provided inputs.

By default, the runner creates deterministic inputs from the ONNX input signature. For realistic inputs, supply named arrays whose names and shapes match the model:

```bash
model-budget-ci check \
  --candidate models/candidate.onnx \
  --config budget.toml \
  --baseline models/baseline.onnx \
  --input-npz fixtures/model_inputs.npz
```

### 4. Run the self-contained demo

Install `.[dev]` as shown above, then generate three valid ONNX models:

```bash
python examples/generate_demo_models.py --out-dir demo-models

model-budget-ci check \
  --candidate demo-models/candidate_pass.onnx \
  --config examples/budget.toml \
  --baseline demo-models/baseline.onnx

model-budget-ci check \
  --candidate demo-models/candidate_fail.onnx \
  --config examples/budget.toml \
  --baseline demo-models/baseline.onnx
```

The passing candidate has a tiny weight perturbation and exits `0`. The failing candidate has heavily changed weights plus 1 MiB of additional tensor data, so it violates size and drift budgets and exits `1`. The demo's generous latency limits keep its result independent of CI-host speed.

### 5. Real-world quantization demo (MobileNetV2 FP32 vs. INT8)

To test `model-budget-ci` on a production vision architecture, download ImageNet-trained MobileNetV2 (`mobilenetv2-12.onnx`, SHA-256 verified), apply ONNX Runtime static per-channel INT8 QDQ quantization, and gate the INT8 candidate against the FP32 baseline:

```bash
python examples/prepare_mobilenet_int8_demo.py --out-dir mobilenet-demo

model-budget-ci check \
  --candidate mobilenet-demo/mobilenetv2_int8.onnx \
  --baseline mobilenet-demo/mobilenetv2_fp32.onnx \
  --input-npz mobilenet-demo/sample_input.npz \
  --config examples/mobilenet_budget.toml \
  --markdown-out mobilenet-demo/report.md
```

Sample scorecard measured on Windows 11 (Python 3.12, `onnxruntime==1.32.0`, 1 intra-op thread):

| Metric | FP32 Baseline | INT8 Candidate | Delta | Budget | Status |
| --- | ---: | ---: | ---: | --- | :---: |
| File size (MiB) | 13.3177 | 3.65567 | -72.550% | ≤ 5 MiB | PASS |
| p50 latency (ms) | 7.18285 | 4.9633 | -30.901% | ≤ 50 ms | PASS |
| p95 latency (ms) | 7.60439 | 5.69726 | -25.079% | ≤ 100 ms | PASS |
| Peak RSS (MiB) | 83.5938 | 69.3516 | -17.037% | — | — |
| Output 0 cosine similarity | — | 0.972516 | — | ≥ 0.9 | PASS |
| Output 0 kl divergence | — | 0.149436 | — | ≤ 0.5 | PASS |

## GitHub Action

The repository root contains a composite `action.yml`. It sets up Python, installs this package, runs the gate, appends the Markdown scorecard to the GitHub Job Summary, publishes outputs, and then returns the CLI's original exit code.

Copy this workflow to `.github/workflows/model-budget.yml` in a repository containing the action and your model artifacts:

```yaml
name: Model budget

on:
  push:
    branches: [main]
  pull_request:

permissions:
  contents: read

jobs:
  model-budget:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Enforce ONNX model budgets
        id: budget
        uses: ./
        with:
          candidate: models/candidate.onnx
          config: budget.toml
          baseline: models/baseline.onnx
          # Use this instead of baseline when comparing with a saved snapshot:
          # baseline-json: baseline.json
          # input-npz: fixtures/model_inputs.npz
          python-version: "3.12"
          json-out: model-budget-report.json
          markdown-out: model-budget-report.md

      - name: Show gate artifacts
        if: always()
        shell: bash
        run: |
          echo "Passed: ${{ steps.budget.outputs.passed }}"
          echo "JSON: ${{ steps.budget.outputs['json-report'] }}"
          echo "Markdown: ${{ steps.budget.outputs['markdown-report'] }}"
```

The local `uses: ./` form is intended for this repository or a vendored copy of the action. From another repository, pin a published release tag such as `uses: rishii-hub/model-budget-ci@v0.1.2`.

### Action inputs

| Input | Required | Default | Purpose |
| --- | :---: | --- | --- |
| `candidate` | Yes | — | Candidate `.onnx` model path. |
| `config` | No | `budget.toml` | Budget configuration path. |
| `baseline` | No | Empty | Baseline `.onnx` model for regressions and drift. |
| `baseline-json` | No | Empty | Baseline JSON snapshot for metric regressions. |
| `input-npz` | No | Empty | NPZ archive containing named input arrays. |
| `python-version` | No | `"3.12"` | Version passed to `actions/setup-python@v5`. |
| `json-out` | No | `model-budget-report.json` | JSON report destination. |
| `markdown-out` | No | `model-budget-report.md` | Markdown report destination. |

Empty optional values are omitted from the CLI invocation. `baseline` and `baseline-json` must not both be set.

### Action outputs

| Output | Value |
| --- | --- |
| `passed` | String `"true"` only when the gate exits `0`; otherwise `"false"`. |
| `json-report` | Path supplied through `json-out`. |
| `markdown-report` | Path supplied through `markdown-out`. |

A budget failure still produces reports, outputs, and a Job Summary before the action exits `1`. An operational error exits `2`; depending on where that error occurs, report files may not exist.

## Screenshots

### GitHub Actions Job Summary

![GitHub Actions Job Summary](docs/assets/github-summary.png)

*Passing candidate (`candidate_pass.onnx`) rendered in the GitHub Actions Job Summary.*

### Local CLI Gate Output

![Local CLI Gate Output](docs/assets/cli-output.png)

*Blocked failing candidate (`candidate_fail.onnx`) caught by size and output-drift gates in the local CLI.*

## Example Markdown scorecard

`render_markdown` emits the following format. Values are rendered with up to six significant digits; deltas have three decimal places, multiple budgets are separated by `<br>`, and unavailable values use an em dash.

```markdown
# Model Budget Gate: PASS

| Metric | Baseline | Candidate | Delta | Budget | Status |
| --- | ---: | ---: | ---: | --- | :---: |
| File size (MiB) | 10 | 10.4 | +4.000% | ≤ 20 MiB<br>regression ≤ 5% | PASS |
| p50 latency (ms) | 10 | 10.8 | +8.000% | regression ≤ 10% | PASS |
| p95 latency (ms) | 15 | 16 | +6.667% | ≤ 35 ms | PASS |
| Peak RSS (MiB) | 200 | 205 | +2.500% | ≤ 512 MiB<br>regression ≤ 10% | PASS |
| Output 0 cosine similarity | — | 0.997 | — | ≥ 0.99 | PASS |
| Output 0 l2 distance | — | 0.03 | — | ≤ 0.1 | PASS |
| Output 0 kl divergence | — | 0.002 | — | ≤ 0.01 | PASS |

---
**Metadata:** `os=Linux` · `python_version=3.12.3` · `onnxruntime_version=1.20.1` · `intra_op_num_threads=1` · `candidate sha256=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef`
```

If latency variance exceeds `max_latency_iqr_ratio`, a `## Warnings` section appears before the metadata separator. Variance warnings are non-blocking. The JSON report additionally includes every individual check, warning, drift entry, candidate metric, baseline metric, and the overall `passed` Boolean.

## `budget.toml` reference

All keys are optional. Absolute limits apply to the candidate alone. Regression limits compare `(candidate - baseline) / baseline * 100` with the configured maximum percentage and are skipped when no baseline is available. Drift limits require `--baseline` with an ONNX model and are skipped in baseline-JSON mode.

| Key | Default | Constraint / unit | Description |
| --- | ---: | --- | --- |
| `warmup_runs` | `5` | Integer ≥ 0 | Untimed inference runs before measurement. |
| `timed_runs` | `30` | Integer > 0 | Timed inference runs used for latency percentiles. |
| `intra_op_num_threads` | `1` | Integer > 0 | ONNX Runtime intra-op thread count. |
| `seed` | `42` | Integer | Seed for deterministic generated inputs. |
| `max_file_size_mb` | None | Number ≥ 0; MiB | Maximum candidate file size. |
| `max_p50_ms` | None | Number ≥ 0; ms | Maximum median inference latency. |
| `max_p95_ms` | None | Number ≥ 0; ms | Maximum 95th-percentile inference latency. |
| `max_peak_rss_mb` | None | Number ≥ 0; MiB | Maximum benchmark-process peak RSS. |
| `max_size_regression_pct` | None | Number ≥ 0; % | Maximum file-size increase over baseline. |
| `max_p50_regression_pct` | None | Number ≥ 0; % | Maximum p50 latency increase over baseline. |
| `max_p95_regression_pct` | None | Number ≥ 0; % | Maximum p95 latency increase over baseline. |
| `max_rss_regression_pct` | None | Number ≥ 0; % | Maximum peak-RSS increase over baseline. |
| `min_cosine_similarity` | None | Number in [-1, 1] | Minimum output cosine similarity; higher is better. |
| `max_l2_distance` | None | Number ≥ 0 | Maximum output L2 distance. |
| `max_kl_divergence` | None | Number ≥ 0 | Maximum mean output KL divergence after softmax. |
| `max_latency_iqr_ratio` | `0.25` | Number ≥ 0; ratio | Warn when latency IQR / p50 exceeds this value. |
| `timeout_seconds` | `300.0` | Number > 0; seconds | Maximum time to wait for the benchmark worker process. |

Unknown keys and invalid values are rejected with exit code `2`. See [`examples/budget.toml`](examples/budget.toml) for a complete, runnable configuration.

### Interpreting measurements

- Latency is wall-clock time around ONNX Runtime inference after warmups; p50, p95, and IQR come from the timed samples.
- Peak RSS is the benchmark child process's lifetime high-water mark. It includes the Python and ONNX Runtime process, not only tensor allocations.
- Shared CI hosts can be noisy. Use enough timed runs, compare like-for-like runners, and avoid unrealistically tight latency-regression limits.
- Skipped checks do not fail the gate. With no baseline, relative and drift checks are skipped; with no thresholds configured, there are no checks to fail.

## Exit codes

| Code | Meaning | Typical CI interpretation |
| :---: | --- | --- |
| `0` | Every configured check passed or was skipped. | Allow the job to continue. |
| `1` | At least one configured budget check failed. | Block the model change. |
| `2` | Usage, configuration, input, model-loading, inference, or report-writing error. | Fix the CI setup or inputs. |

The composite action preserves these exact codes after writing available reports and outputs.

## Scope & limitations

- **CPU-only benchmarking** — The runner uses `CPUExecutionProvider` exclusively. GPU, NPU, or other execution providers are not supported.
- **Single-file `.onnx` artifacts** — External-data sidecars (`.onnx.data`) are not hashed or included in `file_size_mb`. Only the primary `.onnx` file is measured.
- **Dynamic/symbolic input dimensions** — When generating synthetic inputs, any dynamic or symbolic dimension (e.g., `"batch_size"`, `-1`) is replaced with `1`. For realistic variable shapes, pass `--input-npz` with concrete arrays matching your runtime inputs.
- **`max_kl_divergence` applies softmax on the last axis** — This metric is intended for classification logits. Omit it for embeddings, regression models, or other output types where KL divergence after softmax is not meaningful.

## Development and CI

```bash
ruff check .
pytest -v
```

The Ubuntu workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the full test suite on Python 3.12, including Linux peak-RSS measurement. A dependent `action-smoke` job generates the demo models, validates the composite action's passing result and Job Summary, and confirms that the failing candidate exits exactly `1`.

## License

Apache-2.0. See [LICENSE](LICENSE).
