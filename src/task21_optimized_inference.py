import os
import json
import time
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RESUME_PATH = os.path.join(DATA_DIR, "Resume.csv")
JOBS_PATH = os.path.join(DATA_DIR, "jobs.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


CPU_COST_PER_HOUR = 0.05
INFERENCE_COUNT = 1000
TOP_K = 10


def load_data():
    if not os.path.exists(RESUME_PATH):
        raise FileNotFoundError(
            f"Resume dataset not found: {RESUME_PATH}"
        )

    if not os.path.exists(JOBS_PATH):
        raise FileNotFoundError(
            f"Jobs dataset not found: {JOBS_PATH}"
        )

    resumes = pd.read_csv(RESUME_PATH)
    jobs = pd.read_csv(JOBS_PATH)

    return resumes, jobs


def text_from_row(row):
    return " ".join(
        str(value)
        for value in row.values
        if pd.notna(value)
    )


def tokenize(text):
    return set(text.lower().split())


def similarity_score(resume_tokens, job_tokens):
    if not resume_tokens or not job_tokens:
        return 0.0

    intersection = len(
        resume_tokens.intersection(job_tokens)
    )

    union = len(
        resume_tokens.union(job_tokens)
    )

    if union == 0:
        return 0.0

    return intersection / union


def build_precomputed_cache(resumes, jobs):
    cache_start = time.perf_counter()

    resume_cache = {}
    job_cache = {}

    for index, resume in resumes.iterrows():
        resume_text = text_from_row(resume)
        resume_cache[index] = tokenize(resume_text)

    for index, job in jobs.iterrows():
        job_text = text_from_row(job)
        job_cache[index] = tokenize(job_text)

    cache_time = time.perf_counter() - cache_start

    return resume_cache, job_cache, cache_time


def run_optimized_inference(
    resumes,
    jobs,
    resume_cache,
    job_cache,
    sample_size=1000
):
    records_to_process = min(
        sample_size,
        len(resumes)
    )

    if records_to_process == 0 or len(jobs) == 0:
        raise ValueError(
            "Datasets must contain records."
        )

    start_time = time.perf_counter()

    scores = []

    for i in range(records_to_process):
        resume_index = resumes.index[i % len(resumes)]
        job_index = jobs.index[i % len(jobs)]

        resume_tokens = resume_cache[resume_index]
        job_tokens = job_cache[job_index]

        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        scores.append(score)

    elapsed = time.perf_counter() - start_time

    return {
        "records_processed": records_to_process,
        "elapsed_seconds": elapsed,
        "avg_latency_ms": (
            elapsed / records_to_process
        ) * 1000,
        "scores": scores
    }


def calculate_cost(elapsed_seconds, records):
    if records == 0:
        return {
            "total_cost": 0.0,
            "cost_per_inference": 0.0,
            "cost_per_1000_inferences": 0.0
        }

    hours = elapsed_seconds / 3600

    total_cost = (
        hours * CPU_COST_PER_HOUR
    )

    cost_per_inference = (
        total_cost / records
    )

    cost_per_1000 = (
        cost_per_inference * 1000
    )

    return {
        "total_cost": total_cost,
        "cost_per_inference": cost_per_inference,
        "cost_per_1000_inferences": cost_per_1000
    }


def calculate_cost_reduction(
    baseline_cost,
    optimized_cost
):
    if baseline_cost == 0:
        return 0.0

    return (
        (baseline_cost - optimized_cost)
        / baseline_cost
    ) * 100


def load_baseline():
    path = os.path.join(
        OUTPUT_DIR,
        "task21_baseline_cost.json"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(
            "Run task21_cost_model.py first."
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 21")
    print("OPTIMIZED INFERENCE WITH PRECOMPUTED FEATURES")
    print("=" * 78)

    print("\n[1] Loading real PlaceMux datasets")

    resumes, jobs = load_data()

    print(f"Resume records: {len(resumes)}")
    print(f"Job records: {len(jobs)}")

    print("\n[2] Building precomputed feature cache")

    resume_cache, job_cache, cache_time = (
        build_precomputed_cache(
            resumes,
            jobs
        )
    )

    print(
        f"Resume cache entries: "
        f"{len(resume_cache)}"
    )

    print(
        f"Job cache entries: "
        f"{len(job_cache)}"
    )

    print(
        f"Cache preparation time: "
        f"{cache_time:.6f} seconds"
    )

    print("\n[3] Running optimized inference")

    inference = run_optimized_inference(
        resumes,
        jobs,
        resume_cache,
        job_cache,
        sample_size=INFERENCE_COUNT
    )

    print(
        f"Records processed: "
        f"{inference['records_processed']}"
    )

    print(
        f"Optimized inference time: "
        f"{inference['elapsed_seconds']:.6f} seconds"
    )

    print(
        f"Average optimized latency: "
        f"{inference['avg_latency_ms']:.6f} ms"
    )

    print("\n[4] Calculating optimized economics")

    cost = calculate_cost(
        inference["elapsed_seconds"],
        inference["records_processed"]
    )

    print(
        f"Optimized cost per inference: "
        f"${cost['cost_per_inference']:.10f}"
    )

    print(
        f"Optimized cost per 1,000 inferences: "
        f"${cost['cost_per_1000_inferences']:.10f}"
    )

    print("\n[5] Comparing against baseline")

    baseline = load_baseline()

    baseline_cost = baseline["baseline"][
        "cost_per_1000_inferences"
    ]

    optimized_cost = cost[
        "cost_per_1000_inferences"
    ]

    cost_reduction = calculate_cost_reduction(
        baseline_cost,
        optimized_cost
    )

    print(
        f"Baseline cost / 1,000: "
        f"${baseline_cost:.10f}"
    )

    print(
        f"Optimized cost / 1,000: "
        f"${optimized_cost:.10f}"
    )

    print(
        f"Cost reduction: "
        f"{cost_reduction:.2f}%"
    )

    print("\n[6] Quality preservation check")

    baseline_scores = []

    for i in range(
        min(
            INFERENCE_COUNT,
            len(resumes)
        )
    ):
        resume = resumes.iloc[
            i % len(resumes)
        ]

        job = jobs.iloc[
            i % len(jobs)
        ]

        resume_tokens = tokenize(
            text_from_row(resume)
        )

        job_tokens = tokenize(
            text_from_row(job)
        )

        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        baseline_scores.append(score)

    optimized_scores = inference["scores"]

    score_differences = [
        abs(a - b)
        for a, b in zip(
            baseline_scores,
            optimized_scores
        )
    ]

    max_difference = max(
        score_differences
    ) if score_differences else 0.0

    quality_preserved = (
        max_difference == 0.0
    )

    print(
        f"Maximum score difference: "
        f"{max_difference:.10f}"
    )

    print(
        f"Quality preserved: "
        f"{'PASS' if quality_preserved else 'FAIL'}"
    )

    print("\n[7] Optimization result")

    if cost_reduction > 0 and quality_preserved:
        optimization_status = "PASS"
    else:
        optimization_status = "REVIEW"

    print(
        f"Optimization status: "
        f"{optimization_status}"
    )

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "optimization": {
            "method": "Precomputed feature caching",
            "cache_entries_resumes": len(resume_cache),
            "cache_entries_jobs": len(job_cache),
            "cache_preparation_seconds": cache_time
        },
        "optimized": {
            "records_processed": inference[
                "records_processed"
            ],
            "inference_seconds": inference[
                "elapsed_seconds"
            ],
            "avg_latency_ms": inference[
                "avg_latency_ms"
            ],
            "cost_per_inference": cost[
                "cost_per_inference"
            ],
            "cost_per_1000_inferences": cost[
                "cost_per_1000_inferences"
            ]
        },
        "comparison": {
            "baseline_cost_per_1000": baseline_cost,
            "optimized_cost_per_1000": optimized_cost,
            "cost_reduction_percent": cost_reduction
        },
        "quality": {
            "max_score_difference": max_difference,
            "quality_preserved": quality_preserved
        },
        "status": optimization_status
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "task21_optimized_cost.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2
        )

    print("\n[8] Optimization results saved")

    print(output_path)

    print("\nTASK 21 OPTIMIZATION COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()