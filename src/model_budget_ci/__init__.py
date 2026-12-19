"""model-budget-ci: Automated CI check for ONNX AI models."""

from model_budget_ci.runner_onnx import ModelRunnerError, run_onnx_benchmark

__all__ = ["ModelRunnerError", "run_onnx_benchmark"]
__version__ = "0.1.1"
