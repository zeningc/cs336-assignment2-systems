"""
Benchmarking script for Transformer model performance.

This script provides functionality to benchmark forward and backward passes
of Transformer models with various configurations.
"""

import argparse
import timeit
from typing import Literal

import pandas as pd
import torch
from cs336_basics.model import BasicsTransformerLM


# Model configurations as specified in the assignment
MODEL_CONFIGS = {
    "small": {"d_model": 768, "d_ff": 3072, "num_layers": 12, "num_heads": 12},
    "medium": {"d_model": 1024, "d_ff": 4096, "num_layers": 24, "num_heads": 16},
    "large": {"d_model": 1280, "d_ff": 5120, "num_layers": 36, "num_heads": 20},
    "xl": {"d_model": 1600, "d_ff": 6400, "num_layers": 48, "num_heads": 25},
    "2.7B": {"d_model": 2560, "d_ff": 10240, "num_layers": 32, "num_heads": 32},
}


def benchmark_model(
    model_size: str,
    vocab_size: int = 10000,
    batch_size: int = 4,
    context_length: int = 512,
    warmup_steps: int = 5,
    measurement_steps: int = 10,
    mode: Literal["forward", "forward+backward"] = "forward+backward",
    device: str = "cuda",
    rope_theta: float = 10000.0,
) -> dict:
    """
    Benchmark a Transformer model's forward and/or backward pass.

    Args:
        model_size: Name of the model configuration (e.g., "small", "medium").
        vocab_size: Size of the vocabulary.
        batch_size: Batch size for input data.
        context_length: Maximum sequence length.
        warmup_steps: Number of warmup steps before timing.
        measurement_steps: Number of steps to measure and average.
        mode: Whether to benchmark "forward" only or "forward+backward".
        device: Device to run on ("cuda" or "cpu").
        rope_theta: Theta parameter for rotary positional encoding.

    Returns:
        Dictionary containing benchmark results.
    """
    # Get model configuration
    if model_size not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model size: {model_size}. Choose from {list(MODEL_CONFIGS.keys())}")

    config = MODEL_CONFIGS[model_size]

    # Initialize model
    model = BasicsTransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=rope_theta,
    )

    model = model.to(device)
    model.train() if mode == "forward+backward" else model.eval()

    # Generate random batch of data
    input_ids = torch.randint(0, vocab_size, (batch_size, context_length), device=device)

    # Define the step function
    def step():
        if mode == "forward":
            with torch.no_grad():
                _ = model(input_ids)
        else:  # forward+backward
            logits = model(input_ids)
            # Create a random target and compute loss for backward pass
            target = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, vocab_size), target.view(-1)
            )
            loss.backward()
            # Clear gradients for next iteration
            model.zero_grad()

        # Synchronize to ensure GPU operations complete
        if device == "cuda":
            torch.cuda.synchronize()

    # Warmup steps
    for _ in range(warmup_steps):
        step()

    # Measurement steps
    timings = []
    for _ in range(measurement_steps):
        start_time = timeit.default_timer()
        step()
        end_time = timeit.default_timer()
        timings.append(end_time - start_time)

    # Calculate statistics
    import statistics

    mean_time = statistics.mean(timings)
    std_time = statistics.stdev(timings) if len(timings) > 1 else 0.0

    result = {
        "model_size": model_size,
        "vocab_size": vocab_size,
        "batch_size": batch_size,
        "context_length": context_length,
        "warmup_steps": warmup_steps,
        "measurement_steps": measurement_steps,
        "mode": mode,
        "mean_time_s": mean_time,
        "std_time_s": std_time,
        "num_params": model.get_num_params(),
    }

    # Clean up to free memory
    del model
    del input_ids
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


def run_benchmark_suite(
    model_sizes: list[str] | None = None,
    context_length: int = 512,
    warmup_steps: int = 5,
    measurement_steps: int = 10,
    device: str = "cuda",
) -> pd.DataFrame:
    """
    Run benchmarks for multiple model sizes and configurations.

    Args:
        model_sizes: List of model sizes to benchmark. If None, benchmarks all.
        context_length: Maximum sequence length.
        warmup_steps: Number of warmup steps before timing.
        measurement_steps: Number of steps to measure and average.
        device: Device to run on ("cuda" or "cpu").

    Returns:
        DataFrame containing all benchmark results.
    """
    if model_sizes is None:
        model_sizes = list(MODEL_CONFIGS.keys())

    results = []

    for model_size in model_sizes:
        print(f"\nBenchmarking {model_size} model...")

        # Forward only
        print(f"  Running forward pass...")
        result_forward = benchmark_model(
            model_size=model_size,
            context_length=context_length,
            warmup_steps=warmup_steps,
            measurement_steps=measurement_steps,
            mode="forward",
            device=device,
        )
        results.append(result_forward)

        # Forward + Backward
        print(f"  Running forward+backward pass...")
        result_backward = benchmark_model(
            model_size=model_size,
            context_length=context_length,
            warmup_steps=warmup_steps,
            measurement_steps=measurement_steps,
            mode="forward+backward",
            device=device,
        )
        results.append(result_backward)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Transformer model performance")
    parser.add_argument(
        "--model-size",
        type=str,
        choices=list(MODEL_CONFIGS.keys()) + ["all"],
        default="all",
        help="Model size to benchmark",
    )
    parser.add_argument("--vocab-size", type=int, default=10000, help="Vocabulary size")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--context-length", type=int, default=512, help="Context length")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Number of warmup steps")
    parser.add_argument("--measurement-steps", type=int, default=10, help="Number of measurement steps")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["forward", "forward+backward", "both"],
        default="both",
        help="Benchmark mode",
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use"
    )
    parser.add_argument("--output", type=str, help="Output file for results (CSV)")

    args = parser.parse_args()

    # Determine model sizes to benchmark
    if args.model_size == "all":
        model_sizes = list(MODEL_CONFIGS.keys())
    else:
        model_sizes = [args.model_size]

    # Run benchmarks
    if args.mode == "both":
        df = run_benchmark_suite(
            model_sizes=model_sizes,
            context_length=args.context_length,
            warmup_steps=args.warmup_steps,
            measurement_steps=args.measurement_steps,
            device=args.device,
        )
    else:
        results = []
        for model_size in model_sizes:
            print(f"\nBenchmarking {model_size} model ({args.mode})...")
            result = benchmark_model(
                model_size=model_size,
                vocab_size=args.vocab_size,
                batch_size=args.batch_size,
                context_length=args.context_length,
                warmup_steps=args.warmup_steps,
                measurement_steps=args.measurement_steps,
                mode=args.mode,
                device=args.device,
            )
            results.append(result)
        df = pd.DataFrame(results)

    # Print results
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    print(df.to_string(index=False))
    print("\n")

    # Print markdown table if tabulate is available
    try:
        print("Markdown format:")
        print(df.to_markdown(index=False))
    except ImportError:
        print("Markdown format: (install 'tabulate' package for markdown output)")

    # Save to file if requested
    if args.output:
        df.to_csv(args.output, index=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
