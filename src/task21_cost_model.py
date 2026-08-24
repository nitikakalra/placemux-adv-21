import os
import json
import time
import math
import pandas as pd
import numpy as np


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RESUME_PATH = os.path.join(DATA_DIR, "Resume.csv")
JOBS_PATH = os.path.join(DATA_DIR, "jobs.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    if not os.path.exists(RESUME_PATH):
        raise FileNotFoundError(f"Resume dataset not found: {RESUME_PATH}")

    if not os.path.exists(JOBS_PATH):
        raise FileNotFoundError(f"Jobs dataset not found: {JOBS_PATH}")

    resumes = pd.read_csv(RESUME_PATH)
    jobs = pd.read_csv(JOBS_PATH)

    return resumes, jobs


def estimate_training_cost(training_seconds, cpu_cost_per_hour=0.05):
    training_hours = training_seconds / 3600
    return training_hours * cpu_cost_per_hour


def estimate_inference_cost(
    inference_seconds,
    cpu_cost_per_hour=0.05
):
    inference_hours = inference_seconds / 3600
    return inference_hours * cpu_cost_per_hour


def measure_inference_time(resumes, jobs, sample_size=1000):
    total_records = min(sample_size, len(resumes))

    if total_records == 0 or len(jobs) == 0:
        raise ValueError("Datasets must contain at least one record.")

    start_time = time.perf_counter()

    operations = 0

    for i in range(total_records):
        resume = resumes.iloc[i % len(resumes)]
        job = jobs.iloc[i % len(jobs)]

        resume_text = " ".join(
            str(value)
            for value in resume.values
            if pd.notna(value)
        )

        job_text = " ".join(
            str(value)
            for value in job.values
            if pd.notna(value)
        )

        resume_tokens = set(resume_text.lower().split())
        job_tokens = set(job_text.lower().split())

        if resume_tokens and job_tokens:
            intersection = len(resume_tokens.intersection(job_tokens))
            union = len(resume_tokens.union(job_tokens))

            similarity = intersection / union if union else 0.0
        else:
            similarity = 0.0

        operations += 1

    elapsed_seconds = time.perf_counter() - start_time

    return {
        "records_processed": operations,
        "elapsed_seconds": elapsed_seconds,
        "avg_latency_ms": (elapsed_seconds / operations) * 1000,
        "total_similarity_operations": operations
    }


def calculate_cost_metrics(inference_result):
    elapsed_seconds = inference_result["elapsed_seconds"]
    records_processed = inference_result["records_processed"]

    cost_per_hour = 0.05

    total_cost = estimate_inference_cost(
        elapsed_seconds,
        cost_per_hour
    )

    if records_processed > 0:
        cost_per_inference = total_cost / records_processed
    else:
        cost_per_inference = 0.0

    cost_per_1000 = cost_per_inference * 1000

    return {
        "inference_cost": total_cost,
        "cost_per_inference": cost_per_inference,
        "cost_per_1000_inferences": cost_per_1000
    }


def estimate_training_cost_model():
    start_time = time.perf_counter()

    resumes, jobs = load_data()

    feature_operations = 0

    for _, resume in resumes.iterrows():
        resume_text = " ".join(
            str(value)
            for value in resume.values
            if pd.notna(value)
        )

        feature_operations += len(resume_text.split())

    for _, job in jobs.iterrows():
        job_text = " ".join(
            str(value)
            for value in job.values
            if pd.notna(value)
        )

        feature_operations += len(job_text.split())

    elapsed_seconds = time.perf_counter() - start_time

    training_cost = estimate_training_cost(elapsed_seconds)

    return {
        "training_seconds": elapsed_seconds,
        "training_cost": training_cost,
        "feature_operations": feature_operations
    }


def build_cost_model():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 21 COST MODEL")
    print("COST OPTIMIZATION & FINOPS")
    print("=" * 78)

    print("\n[1] Loading real PlaceMux datasets")

    resumes, jobs = load_data()

    print(f"Resume records: {len(resumes)}")
    print(f"Job records: {len(jobs)}")

    print("\n[2] Measuring baseline inference")

    inference_result = measure_inference_time(
        resumes,
        jobs,
        sample_size=1000
    )

    print(f"Records processed: {inference_result['records_processed']}")
    print(
        f"Total inference time: "
        f"{inference_result['elapsed_seconds']:.6f} seconds"
    )
    print(
        f"Average inference latency: "
        f"{inference_result['avg_latency_ms']:.4f} ms"
    )

    print("\n[3] Calculating inference economics")

    inference_cost = calculate_cost_metrics(
        inference_result
    )

    print(
        f"Cost per inference: "
        f"${inference_cost['cost_per_inference']:.10f}"
    )

    print(
        f"Cost per 1,000 inferences: "
        f"${inference_cost['cost_per_1000_inferences']:.6f}"
    )

    print("\n[4] Estimating training economics")

    training_result = estimate_training_cost_model()

    print(
        f"Training time: "
        f"{training_result['training_seconds']:.6f} seconds"
    )

    print(
        f"Estimated training cost: "
        f"${training_result['training_cost']:.8f}"
    )

    total_cost = (
        training_result["training_cost"]
        + inference_cost["inference_cost"]
    )

    print("\n[5] Total intelligence-layer baseline cost")

    print(
        f"Training cost: "
        f"${training_result['training_cost']:.8f}"
    )

    print(
        f"Inference cost: "
        f"${inference_cost['inference_cost']:.8f}"
    )

    print(
        f"Measured total cost: "
        f"${total_cost:.8f}"
    )

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "dataset": {
            "resume_records": len(resumes),
            "job_records": len(jobs)
        },
        "baseline": {
            "records_processed": inference_result["records_processed"],
            "inference_seconds": inference_result["elapsed_seconds"],
            "avg_latency_ms": inference_result["avg_latency_ms"],
            "cost_per_inference": inference_cost["cost_per_inference"],
            "cost_per_1000_inferences": inference_cost[
                "cost_per_1000_inferences"
            ],
            "inference_cost": inference_cost["inference_cost"],
            "training_seconds": training_result["training_seconds"],
            "training_cost": training_result["training_cost"],
            "total_measured_cost": total_cost
        },
        "cost_assumptions": {
            "cpu_cost_per_hour_usd": 0.05,
            "measurement_method": "Local CPU wall-clock runtime"
        }
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "task21_baseline_cost.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("\n[6] Baseline cost model saved")

    print(output_path)

    print("\nTASK 21 BASELINE COST MODEL COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    build_cost_model()