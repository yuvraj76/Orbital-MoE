#!/usr/bin/env python3
"""Verify the study source, fixed design and reference data without simulation."""
import study_common as common
from reference_catalog import load_catalog


def main():
    common.verify_release()
    plan = common.read_plan()
    catalog = load_catalog()
    for name, expected in common.read(common.DESIGN / "INPUT_FILES_SHA256.json").items():
        common.require(common.sha(common.DESIGN / name) == expected, "Study input changed: " + name)
    reference_count = sum(cohort["expected_tasks"] for cohort in catalog["cohorts"].values())
    print(f"Verified {len(plan['tasks'])} study tasks, {plan['input_count']} input sets and {reference_count} reference cells.")


if __name__ == "__main__":
    main()
