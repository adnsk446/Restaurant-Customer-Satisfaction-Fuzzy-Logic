"""
tests.py
--------
Quick command-line sanity check for the fuzzy inference engine.
Run with:  python tests.py

This exercises the 5 scenarios described in the project brief and prints
the resulting satisfaction score / category for each one, plus a short
sensitivity check to confirm waiting time behaves correctly.
"""

import fuzzy_system as fs

SCENARIOS = {
    "Test 1 - Excellent Restaurant": dict(
        food_quality=9, service_quality=9, ambience=9, cleanliness=9,
        price_value=8, waiting_time=2, staff_friendliness=9,
    ),
    "Test 2 - Poor Restaurant": dict(
        food_quality=2, service_quality=2, ambience=2, cleanliness=1,
        price_value=2, waiting_time=8, staff_friendliness=1,
    ),
    "Test 3 - Excellent Food, Poor Service": dict(
        food_quality=9, service_quality=3, ambience=7, cleanliness=8,
        price_value=7, waiting_time=8, staff_friendliness=4,
    ),
    "Test 4 - Good Restaurant, Long Wait": dict(
        food_quality=9, service_quality=8, ambience=8, cleanliness=8,
        price_value=7, waiting_time=9, staff_friendliness=8,
    ),
    "Test 4b - Good Restaurant, Short Wait (for comparison)": dict(
        food_quality=9, service_quality=8, ambience=8, cleanliness=8,
        price_value=7, waiting_time=1, staff_friendliness=8,
    ),
    "Test 5 - Average Restaurant": dict(
        food_quality=5, service_quality=6, ambience=5, cleanliness=5,
        price_value=5, waiting_time=5, staff_friendliness=5,
    ),
}


def main():
    print("=" * 70)
    print("RESTAURANT CUSTOMER SATISFACTION - FUZZY LOGIC TEST SUITE")
    print("=" * 70)
    for name, inputs in SCENARIOS.items():
        result = fs.run_inference(inputs)
        print(f"\n{name}")
        print("-" * len(name))
        for k, v in inputs.items():
            print(f"   {fs.INPUT_VARIABLES[k]['label']:<28s}: {v}/10")
        print(f"   -> Satisfaction Score : {result.score:.2f} / 100")
        print(f"   -> Category           : {result.category}")

    print("\n" + "=" * 70)
    print("SENSITIVITY CHECK: increasing Waiting Time should reduce satisfaction")
    print("=" * 70)
    base = dict(food_quality=7, service_quality=7, ambience=7, cleanliness=7,
                price_value=7, waiting_time=5, staff_friendliness=7)
    x_vals, y_vals = fs.sensitivity_curve(base, "waiting_time", steps=11)
    for x, y in zip(x_vals, y_vals):
        print(f"   Waiting Time = {x:4.1f}  ->  Satisfaction = {y:6.2f}")

    assert y_vals[0] > y_vals[-1], "Waiting time sensitivity check FAILED"
    print("\nWaiting time sensitivity check PASSED (satisfaction decreases as wait increases).")


if __name__ == "__main__":
    main()
