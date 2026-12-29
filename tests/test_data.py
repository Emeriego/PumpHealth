import pytest

from pumphealth.config import TARGET
from pumphealth.data import InvalidDataError, check_columns, load_training_data


def test_missing_columns_are_named(pumps):
    with pytest.raises(InvalidDataError, match="basin, lga"):
        check_columns(pumps.drop(columns=["basin", "lga"]))


def test_empty_table_is_rejected(pumps):
    with pytest.raises(InvalidDataError, match="no rows"):
        check_columns(pumps.head(0))


def test_loading_drops_repeated_pumps(labelled, tmp_path):
    labelled.loc[1] = labelled.loc[0]
    labelled.loc[1, "id"] = 9999
    unique = len(labelled.drop(columns="id").drop_duplicates())
    labelled.drop(columns=TARGET).to_csv(tmp_path / "x_train.csv", index=False)
    labelled[["id", TARGET]].to_csv(tmp_path / "y_train.csv", index=False)
    assert len(load_training_data(tmp_path)) == unique


def test_missing_file_points_to_the_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_training_data(tmp_path)
