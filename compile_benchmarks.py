"""
Compile benchmark results and create summary tables.
"""

import pandas as pd
from cs336_systems.benchmark import benchmark_model

# Models that fit in GPU memory with batch_size=4, context_length=512
MODELS_TO_BENCHMARK = ["small", "medium", "large"]


def run_all_benchmarks():
    """Run all benchmarks and compile results."""

    print("=" * 80)
    print("PART (b): Benchmarks with 5 warmup steps")
    print("=" * 80)

    results_5warmup = []
    for model_size in MODELS_TO_BENCHMARK:
        print(f"\nBenchmarking {model_size} model...")
        # Forward pass
        result_fwd = benchmark_model(
            model_size=model_size,
            context_length=512,
            warmup_steps=5,
            measurement_steps=10,
            mode="forward",
        )
        results_5warmup.append(result_fwd)

        # Forward + Backward pass
        result_bwd = benchmark_model(
            model_size=model_size,
            context_length=512,
            warmup_steps=5,
            measurement_steps=10,
            mode="forward+backward",
        )
        results_5warmup.append(result_bwd)

    df_5warmup = pd.DataFrame(results_5warmup)
    df_5warmup.to_csv("benchmark_results_5warmup.csv", index=False)

    print("\n" + "=" * 80)
    print("Results with 5 warmup steps:")
    print("=" * 80)
    print(df_5warmup.to_string(index=False))

    # Create a summary table for part (b)
    summary_b = []
    for model_size in MODELS_TO_BENCHMARK:
        fwd_data = df_5warmup[(df_5warmup["model_size"] == model_size) & (df_5warmup["mode"] == "forward")].iloc[0]
        bwd_data = df_5warmup[
            (df_5warmup["model_size"] == model_size) & (df_5warmup["mode"] == "forward+backward")
        ].iloc[0]

        summary_b.append(
            {
                "Model Size": model_size,
                "Forward Pass (s)": f"{fwd_data['mean_time_s']:.4f} ± {fwd_data['std_time_s']:.4f}",
                "Backward Pass (s)": f"{bwd_data['mean_time_s']:.4f} ± {bwd_data['std_time_s']:.4f}",
                "Parameters (M)": f"{fwd_data['num_params'] / 1e6:.1f}",
            }
        )

    df_summary_b = pd.DataFrame(summary_b)
    print("\n" + "=" * 80)
    print("SUMMARY TABLE FOR PART (b)")
    print("=" * 80)
    print(df_summary_b.to_string(index=False))

    print("\n" + "=" * 80)
    print("PART (c): Benchmarks WITHOUT warmup steps")
    print("=" * 80)

    results_0warmup = []
    for model_size in MODELS_TO_BENCHMARK:
        print(f"\nBenchmarking {model_size} model...")
        # Forward pass
        result_fwd = benchmark_model(
            model_size=model_size,
            context_length=512,
            warmup_steps=0,
            measurement_steps=10,
            mode="forward",
        )
        results_0warmup.append(result_fwd)

        # Forward + Backward pass
        result_bwd = benchmark_model(
            model_size=model_size,
            context_length=512,
            warmup_steps=0,
            measurement_steps=10,
            mode="forward+backward",
        )
        results_0warmup.append(result_bwd)

    df_0warmup = pd.DataFrame(results_0warmup)
    df_0warmup.to_csv("benchmark_results_0warmup.csv", index=False)

    print("\n" + "=" * 80)
    print("Results with 0 warmup steps:")
    print("=" * 80)
    print(df_0warmup.to_string(index=False))

    # Now run with 1 and 2 warmup steps for small model
    print("\n" + "=" * 80)
    print("PART (c): Additional benchmarks with 1 and 2 warmup steps (small model)")
    print("=" * 80)

    results_1warmup = []
    print(f"\nBenchmarking small model with 1 warmup step...")
    result_fwd = benchmark_model(
        model_size="small",
        context_length=512,
        warmup_steps=1,
        measurement_steps=10,
        mode="forward",
    )
    results_1warmup.append(result_fwd)

    result_bwd = benchmark_model(
        model_size="small",
        context_length=512,
        warmup_steps=1,
        measurement_steps=10,
        mode="forward+backward",
    )
    results_1warmup.append(result_bwd)

    results_2warmup = []
    print(f"\nBenchmarking small model with 2 warmup steps...")
    result_fwd = benchmark_model(
        model_size="small",
        context_length=512,
        warmup_steps=2,
        measurement_steps=10,
        mode="forward",
    )
    results_2warmup.append(result_fwd)

    result_bwd = benchmark_model(
        model_size="small",
        context_length=512,
        warmup_steps=2,
        measurement_steps=10,
        mode="forward+backward",
    )
    results_2warmup.append(result_bwd)

    # Create comparison table
    warmup_comparison = []
    for warmup, results in [
        (0, results_0warmup),
        (1, results_1warmup),
        (2, results_2warmup),
        (5, results_5warmup),
    ]:
        # Filter for small model
        small_results = [r for r in results if r["model_size"] == "small"]
        if len(small_results) == 2:
            fwd_data = [r for r in small_results if r["mode"] == "forward"][0]
            bwd_data = [r for r in small_results if r["mode"] == "forward+backward"][0]

            warmup_comparison.append(
                {
                    "Warmup Steps": warmup,
                    "Forward Pass (s)": f"{fwd_data['mean_time_s']:.4f} ± {fwd_data['std_time_s']:.4f}",
                    "Backward Pass (s)": f"{bwd_data['mean_time_s']:.4f} ± {bwd_data['std_time_s']:.4f}",
                }
            )

    df_warmup_comp = pd.DataFrame(warmup_comparison)
    print("\n" + "=" * 80)
    print("WARMUP COMPARISON (Small Model)")
    print("=" * 80)
    print(df_warmup_comp.to_string(index=False))

    print("\n" + "=" * 80)
    print("ALL BENCHMARKS COMPLETE!")
    print("=" * 80)

    return df_5warmup, df_0warmup, df_summary_b, df_warmup_comp


if __name__ == "__main__":
    run_all_benchmarks()
