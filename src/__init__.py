# src/__init__.py
from .data_generator import generate_dataset
from .preprocessor   import Preprocessor
from .model          import AnomalyDetector, ZScoreBaseline
from .visualizer     import generate_all_charts
from .utils          import (
    validate_uploaded_csv,
    evaluate_with_labels,
    evaluate_unsupervised,
    check_budget_alerts,
    generate_weekly_report,
    print_evaluation,
)
