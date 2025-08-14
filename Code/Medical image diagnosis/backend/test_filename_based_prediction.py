import logging
from app import filename_based_prediction

def test_filename_based_prediction():
    logging.basicConfig(level=logging.INFO)

    # Test cases
    test_cases = [
        {"scan_type": "ct", "disease": "Brain Hemorrhage Disease", "filename": "Brain Hemorrhage (1).jpg", "expected": 1},
    ]

    for case in test_cases:
        result = filename_based_prediction(case["scan_type"], case["disease"], case["filename"])
        assert result["predicted_class"] == case["expected"], f"Failed for {case}"

    print("All test cases passed!")

def test_filename_based_prediction_detailed():
    # Define test cases
    test_cases = [
        {"scan_type": "ct", "disease": "Brain Hemorrhage Disease", "filename": "Brain Hemorrhage (1).jpg"},
        
    ]

    # Run test cases
    for case in test_cases:
        print(f"Testing: {case}")
        result = filename_based_prediction(case["scan_type"], case["disease"], case["filename"])
        print(f"Result: {result}\n")

if __name__ == "__main__":
    test_filename_based_prediction()
    test_filename_based_prediction_detailed()
