import os
import json
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

RESUME_PATH = os.path.join(DATA_DIR, "Resume.csv")
JOBS_PATH = os.path.join(DATA_DIR, "jobs.csv")

BASELINE_PATH = os.path.join(
    OUTPUT_DIR,
    "task21_baseline_cost.json"
)

OPTIMIZED_PATH = os.path.join(
    OUTPUT_DIR,
    "task21_optimized_cost.json"
)

SHORTLIST_PATH = os.path.join(
    OUTPUT_DIR,
    "task21_shortlist_cost.json"
)

BEFORE_AFTER_PATH = os.path.join(
    OUTPUT_DIR,
    "task21_before_after.json"
)

FAILURE_PATH = os.path.join(
    OUTPUT_DIR,
    "task21_failure_test.json"
)


passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed

    if condition:
        print(f"[PASS] {name}")
        if detail:
            print(f"       {detail}")
        passed += 1
    else:
        print(f"[FAIL] {name}")
        if detail:
            print(f"       {detail}")
        failed += 1


def load_json(path):
    if not os.path.exists(path):
        return None

    try:
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)
    except Exception:
        return None


def main():
    print("=" * 82)
    print("PLACEMUX PHASE 3 - TASK 21")
    print("FINAL COST OPTIMIZATION & FINOPS VERIFICATION")
    print("=" * 82)

    print("\n[1] Checking project structure")

    required_paths = [
        DATA_DIR,
        OUTPUT_DIR,
        os.path.join(BASE_DIR, "src"),
        os.path.join(BASE_DIR, "README.md"),
        os.path.join(BASE_DIR, "requirements.txt"),
        os.path.join(BASE_DIR, ".gitignore")
    ]

    for path in required_paths:
        check(
            f"Required path exists: {os.path.basename(path)}",
            os.path.exists(path)
        )

    print("\n[2] Checking real datasets")

    resumes_exist = os.path.exists(RESUME_PATH)
    jobs_exist = os.path.exists(JOBS_PATH)

    check(
        "Resume.csv exists",
        resumes_exist
    )

    check(
        "jobs.csv exists",
        jobs_exist
    )

    resumes = None
    jobs = None

    if resumes_exist:
        try:
            resumes = pd.read_csv(RESUME_PATH)

            check(
                "Resume dataset contains real records",
                len(resumes) > 0,
                f"Records: {len(resumes)}"
            )
        except Exception as error:
            check(
                "Resume dataset readable",
                False,
                str(error)
            )

    if jobs_exist:
        try:
            jobs = pd.read_csv(JOBS_PATH)

            check(
                "Jobs dataset contains real records",
                len(jobs) > 0,
                f"Records: {len(jobs)}"
            )
        except Exception as error:
            check(
                "Jobs dataset readable",
                False,
                str(error)
            )

    print("\n[3] Checking baseline cost model")

    baseline = load_json(BASELINE_PATH)

    check(
        "Baseline cost report exists",
        baseline is not None
    )

    baseline_cost = 0.0
    baseline_training_cost = 0.0

    if baseline:
        baseline_section = baseline.get(
            "baseline",
            {}
        )

        baseline_cost = baseline_section.get(
            "cost_per_1000_inferences",
            0.0
        )

        baseline_training_cost = baseline_section.get(
            "training_cost",
            0.0
        )

        check(
            "Baseline inference cost recorded",
            baseline_cost > 0,
            f"Cost / 1,000: ${baseline_cost:.10f}"
        )

        check(
            "Training cost recorded",
            baseline_training_cost >= 0,
            f"Training cost: ${baseline_training_cost:.10f}"
        )

        check(
            "Baseline latency recorded",
            baseline_section.get(
                "avg_latency_ms",
                0
            ) > 0,
            f"Latency: {baseline_section.get('avg_latency_ms', 0):.6f} ms"
        )

    print("\n[4] Checking optimized inference")

    optimized = load_json(OPTIMIZED_PATH)

    check(
        "Optimized cost report exists",
        optimized is not None
    )

    optimized_cost = 0.0
    cost_reduction = 0.0

    if optimized:
        optimized_section = optimized.get(
            "optimized",
            {}
        )

        optimized_cost = optimized_section.get(
            "cost_per_1000_inferences",
            0.0
        )

        cost_reduction = optimized.get(
            "comparison",
            {}
        ).get(
            "cost_reduction_percent",
            0.0
        )

        quality = optimized.get(
            "quality",
            {}
        )

        check(
            "Optimized inference cost recorded",
            optimized_cost > 0,
            f"Cost / 1,000: ${optimized_cost:.10f}"
        )

        check(
            "Inference cost reduced",
            optimized_cost < baseline_cost,
            f"Reduction: {cost_reduction:.2f}%"
        )

        check(
            "Optimized quality preserved",
            quality.get(
                "quality_preserved",
                False
            ) is True,
            "Maximum score difference: "
            f"{quality.get('max_score_difference', -1):.10f}"
        )

    print("\n[5] Checking shortlist economics")

    shortlist = load_json(SHORTLIST_PATH)

    check(
        "Shortlist cost report exists",
        shortlist is not None
    )

    if shortlist:
        shortlist_section = shortlist.get(
            "shortlist",
            {}
        )

        validation = shortlist.get(
            "validation",
            {}
        )

        shortlist_count = shortlist_section.get(
            "shortlists_generated",
            0
        )

        top_k = shortlist_section.get(
            "top_k",
            0
        )

        shortlist_cost = shortlist_section.get(
            "cost_per_shortlist",
            0.0
        )

        check(
            "Shortlists generated",
            shortlist_count > 0,
            f"Shortlists: {shortlist_count}"
        )

        check(
            "Top-K shortlist validation",
            top_k == 10
            and validation.get(
                "top_k_valid",
                False
            ) is True,
            f"Top-K: {top_k}"
        )

        check(
            "Cost per shortlist recorded",
            shortlist_cost > 0,
            f"Cost / shortlist: ${shortlist_cost:.10f}"
        )

    print("\n[6] Checking before/after economics")

    before_after = load_json(BEFORE_AFTER_PATH)

    check(
        "Before/after report exists",
        before_after is not None
    )

    if before_after:
        baseline_section = before_after.get(
            "baseline",
            {}
        )

        optimized_section = before_after.get(
            "optimized",
            {}
        )

        comparison = before_after.get(
            "comparison",
            {}
        )

        quality = before_after.get(
            "quality",
            {}
        )

        baseline_shortlist_cost = (
            baseline_section.get(
                "cost_per_1000_shortlists",
                0.0
            )
        )

        optimized_shortlist_cost = (
            optimized_section.get(
                "cost_per_1000_shortlists",
                0.0
            )
        )

        direct_reduction = comparison.get(
            "shortlist_cost_reduction_percent",
            0.0
        )

        net_reduction = comparison.get(
            "net_cost_reduction_including_cache_percent",
            0.0
        )

        ranking_match_rate = quality.get(
            "ranking_match_rate",
            0.0
        )

        maximum_score_difference = quality.get(
            "maximum_score_difference",
            -1
        )

        quality_preserved = quality.get(
            "quality_preserved",
            False
        )

        check(
            "Before shortlist cost recorded",
            baseline_shortlist_cost > 0,
            f"${baseline_shortlist_cost:.10f} / 1,000"
        )

        check(
            "After shortlist cost recorded",
            optimized_shortlist_cost > 0,
            f"${optimized_shortlist_cost:.10f} / 1,000"
        )

        check(
            "Shortlist cost reduced",
            optimized_shortlist_cost <
            baseline_shortlist_cost,
            f"Serving reduction: {direct_reduction:.2f}%"
        )

        check(
            "Net cost reduction remains positive",
            net_reduction > 0,
            f"Including cache: {net_reduction:.2f}%"
        )

        check(
            "Top-K ranking unchanged",
            ranking_match_rate == 1.0,
            f"Ranking match: {ranking_match_rate * 100:.2f}%"
        )

        check(
            "Maximum score difference is zero",
            maximum_score_difference == 0.0,
            f"Difference: {maximum_score_difference:.10f}"
        )

        check(
            "Quality held constant",
            quality_preserved is True
        )

    print("\n[7] Checking failure handling")

    failure = load_json(FAILURE_PATH)

    check(
        "Failure test report exists",
        failure is not None
    )

    if failure:
        fallback = failure.get(
            "fallback",
            {}
        )

        safe_degradation = failure.get(
            "safe_degradation",
            False
        )

        fallback_requests = fallback.get(
            "fallback_requests",
            0
        )

        valid_outputs = fallback.get(
            "valid_top_k_outputs",
            False
        )

        ranking_match_rate = fallback.get(
            "ranking_match_rate",
            0.0
        )

        check(
            "Cache failure was tested",
            failure.get(
                "failure_scenario",
                {}
            ).get(
                "failure"
            ) == "Cache unavailable"
        )

        check(
            "Fallback path executed",
            fallback_requests > 0,
            f"Fallback requests: {fallback_requests}"
        )

        check(
            "Fallback produced valid Top-K output",
            valid_outputs is True
        )

        check(
            "Fallback ranking preserved",
            ranking_match_rate == 1.0,
            f"Fallback ranking match: "
            f"{ranking_match_rate * 100:.2f}%"
        )

        check(
            "Safe degradation confirmed",
            safe_degradation is True
        )

    print("\n[8] Checking Task 21 output artifacts")

    required_outputs = [
        BASELINE_PATH,
        OPTIMIZED_PATH,
        SHORTLIST_PATH,
        BEFORE_AFTER_PATH,
        FAILURE_PATH
    ]

    for path in required_outputs:
        check(
            f"Output artifact exists: {os.path.basename(path)}",
            os.path.exists(path)
        )

    print("\n[9] Final Task 21 assessment")

    print(
        f"Total checks passed: {passed}"
    )

    print(
        f"Total checks failed: {failed}"
    )

    if failed == 0:
        print("\nTASK 21 FINAL VERIFICATION: PASS")
        print(
            "Cost optimization demonstrated with "
            "quality held constant and failure fallback verified."
        )
        final_status = "PASS"
    else:
        print("\nTASK 21 FINAL VERIFICATION: FAIL")
        print(
            "One or more Task 21 requirements require review."
        )
        final_status = "FAIL"

    result = {
        "task": "Task 21 - Cost Optimization & FinOps",
        "verification": {
            "passed": passed,
            "failed": failed,
            "status": final_status
        }
    }

    verification_path = os.path.join(
        OUTPUT_DIR,
        "task21_final_verification.json"
    )

    with open(
        verification_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2
        )

    print(
        f"\nVerification report saved: "
        f"{verification_path}"
    )

    print("=" * 82)


if __name__ == "__main__":
    main()