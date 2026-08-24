import os
import json
import time
import heapq
import pandas as pd


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RESUME_PATH = os.path.join(DATA_DIR, "Resume.csv")
JOBS_PATH = os.path.join(DATA_DIR, "jobs.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

TOP_K = 10
TEST_CANDIDATES = 10
CPU_COST_PER_HOUR = 0.05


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


def similarity_score(
    resume_tokens,
    job_tokens
):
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


def build_cache(resumes, jobs):
    resume_cache = {}
    job_cache = {}

    for index, resume in resumes.iterrows():
        resume_cache[index] = tokenize(
            text_from_row(resume)
        )

    for index, job in jobs.iterrows():
        job_cache[index] = tokenize(
            text_from_row(job)
        )

    return resume_cache, job_cache


def optimized_path(
    resume_tokens,
    job_cache
):
    ranked_jobs = []

    for job_index, job_tokens in job_cache.items():
        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        ranked_jobs.append(
            (score, job_index)
        )

    return heapq.nlargest(
        TOP_K,
        ranked_jobs,
        key=lambda item: item[0]
    )


def fallback_path(
    resume,
    jobs
):
    resume_tokens = tokenize(
        text_from_row(resume)
    )

    ranked_jobs = []

    for job_index, job in jobs.iterrows():
        job_tokens = tokenize(
            text_from_row(job)
        )

        score = similarity_score(
            resume_tokens,
            job_tokens
        )

        ranked_jobs.append(
            (score, job_index)
        )

    return heapq.nlargest(
        TOP_K,
        ranked_jobs,
        key=lambda item: item[0]
    )


def safe_generate_shortlist(
    resume,
    jobs,
    resume_cache=None,
    job_cache=None
):
    cache_available = (
        resume_cache is not None
        and job_cache is not None
    )

    if cache_available:
        resume_index = resume.name

        if resume_index in resume_cache:
            shortlist = optimized_path(
                resume_cache[resume_index],
                job_cache
            )

            return {
                "shortlist": shortlist,
                "path": "optimized"
            }

    start = time.perf_counter()

    shortlist = fallback_path(
        resume,
        jobs
    )

    elapsed = (
        time.perf_counter() - start
    )

    return {
        "shortlist": shortlist,
        "path": "fallback",
        "fallback_seconds": elapsed
    }


def rankings_identical(
    first,
    second
):
    first_ids = [
        item[1]
        for item in first
    ]

    second_ids = [
        item[1]
        for item in second
    ]

    return first_ids == second_ids


def main():
    print("=" * 78)
    print("PLACEMUX PHASE 3 - TASK 21")
    print("FAILURE INJECTION & SAFE FALLBACK TEST")
    print("=" * 78)

    print("\n[1] Loading real PlaceMux datasets")

    resumes, jobs = load_data()

    print(
        f"Resume records: {len(resumes)}"
    )

    print(
        f"Job records: {len(jobs)}"
    )

    print(
        f"Failure test candidates: "
        f"{TEST_CANDIDATES}"
    )

    print("\n[2] Building normal optimized cache")

    resume_cache, job_cache = build_cache(
        resumes,
        jobs
    )

    print(
        f"Resume cache entries: "
        f"{len(resume_cache)}"
    )

    print(
        f"Job cache entries: "
        f"{len(job_cache)}"
    )

    print("\n[3] Running normal optimized path")

    normal_results = []

    for i in range(TEST_CANDIDATES):
        resume = resumes.iloc[i]

        result = safe_generate_shortlist(
            resume,
            jobs,
            resume_cache,
            job_cache
        )

        normal_results.append(
            result
        )

    optimized_count = sum(
        1
        for result in normal_results
        if result["path"] == "optimized"
    )

    print(
        f"Optimized requests: "
        f"{optimized_count}/{TEST_CANDIDATES}"
    )

    print("\n[4] Injecting cache failure")

    print(
        "Simulated failure: "
        "precomputed feature cache unavailable"
    )

    failed_resume_cache = None
    failed_job_cache = None

    print(
        "Cache state: UNAVAILABLE"
    )

    print("\n[5] Executing fallback path")

    fallback_results = []

    fallback_start = time.perf_counter()

    for i in range(TEST_CANDIDATES):
        resume = resumes.iloc[i]

        result = safe_generate_shortlist(
            resume,
            jobs,
            failed_resume_cache,
            failed_job_cache
        )

        fallback_results.append(
            result
        )

    fallback_total_seconds = (
        time.perf_counter() -
        fallback_start
    )

    fallback_count = sum(
        1
        for result in fallback_results
        if result["path"] == "fallback"
    )

    print(
        f"Fallback requests: "
        f"{fallback_count}/{TEST_CANDIDATES}"
    )

    print(
        f"Fallback total time: "
        f"{fallback_total_seconds:.6f} seconds"
    )

    print("\n[6] Validating fallback output")

    valid_outputs = all(
        len(result["shortlist"]) == TOP_K
        for result in fallback_results
    )

    ranking_matches = 0

    for normal, fallback in zip(
        normal_results,
        fallback_results
    ):
        if rankings_identical(
            normal["shortlist"],
            fallback["shortlist"]
        ):
            ranking_matches += 1

    ranking_match_rate = (
        ranking_matches /
        TEST_CANDIDATES
    )

    print(
        f"Valid Top-K fallback outputs: "
        f"{'PASS' if valid_outputs else 'FAIL'}"
    )

    print(
        f"Fallback ranking matches: "
        f"{ranking_matches}/{TEST_CANDIDATES}"
    )

    print(
        f"Fallback ranking match rate: "
        f"{ranking_match_rate * 100:.2f}%"
    )

    safe_degradation = (
        fallback_count == TEST_CANDIDATES
        and valid_outputs
        and ranking_match_rate == 1.0
    )

    print("\n[7] Failure handling result")

    print(
        f"Safe degradation: "
        f"{'PASS' if safe_degradation else 'FAIL'}"
    )

    if safe_degradation:
        print(
            "System continued serving valid "
            "Top-K recommendations using fallback."
        )
    else:
        print(
            "Fallback validation requires review."
        )

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "failure_scenario": {
            "component": "Precomputed feature cache",
            "failure": "Cache unavailable"
        },
        "normal_path": {
            "requests": TEST_CANDIDATES,
            "optimized_requests": optimized_count
        },
        "fallback": {
            "requests": TEST_CANDIDATES,
            "fallback_requests": fallback_count,
            "total_seconds": fallback_total_seconds,
            "valid_top_k_outputs": valid_outputs,
            "ranking_match_rate": ranking_match_rate
        },
        "safe_degradation": safe_degradation,
        "status": (
            "PASS"
            if safe_degradation
            else "FAIL"
        )
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "task21_failure_test.json"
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

    print("\n[8] Failure test report saved")

    print(output_path)

    print("\nTASK 21 FAILURE TEST COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    main()