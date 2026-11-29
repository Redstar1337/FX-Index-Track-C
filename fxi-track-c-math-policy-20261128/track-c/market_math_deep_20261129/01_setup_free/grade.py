"""Grade a frozen model on separate rehearsal and development phase slices."""
import numpy as np

import study_data as d
import study_models as m


def run():
    import study_score

    d.verified("EVALUATION_LOCK.json")
    d.stage("SCORING_RUNTIME.json", ["grade.py", "EVALUATION_LOCK.json"], repair={
        "cause": "The estimator refused prediction for the empty other-year branch of a phase-sliced batch.",
        "action": "Use an empty prediction vector for a batch with zero rows.",
        "opened_forward_cell_before_retry": "EURUSD_5",
        "prior_attempt_published_score_files": 0,
        "fitted_models_features_thresholds_unchanged": True,
    })
    frozen_predict = m.score_rows

    def predict_with_empty_batches(model, rows, cols):
        return frozen_predict(model, rows, cols) if len(rows) else np.empty(0, np.float64)

    m.score_rows = predict_with_empty_batches
    try:
        study_score.run()
    finally:
        m.score_rows = frozen_predict


if __name__ == "__main__":
    run()
