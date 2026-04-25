from src.pipeline import run_pipeline


if __name__ == "__main__":
    result = run_pipeline()
    print("Processed shape:", result.processed_df.shape)
    print("Ensemble R2:", round(result.artifacts.metrics["ensemble"]["r2"], 4))
    print("Improvement vs linear:", round(result.artifacts.metrics["ensemble_improvement_vs_linear_r2"], 4))
    print("Artifacts:")
    for name, path in result.saved_paths.items():
        print(f"  - {name}: {path}")
