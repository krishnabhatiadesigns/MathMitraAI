import numpy as np

from ml.training.evaluate_competition_grouped_cv import grouped_cv_splits


def test_grouped_cv_keeps_questions_together_and_evaluates_each_row_once() -> None:
    groups = np.asarray(
        [
            "q1", "q1", "q2", "q2", "q3", "q4", "q5", "q6", "q7", "q8",
            "q9", "q10", "q11", "q12", "q13",
        ]
    )

    splits = grouped_cv_splits(groups, n_splits=5)
    test_indices = []
    for train_indices, fold_test_indices in splits:
        assert not set(groups[train_indices]) & set(groups[fold_test_indices])
        test_indices.extend(fold_test_indices.tolist())

    assert sorted(test_indices) == list(range(len(groups)))
