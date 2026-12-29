import numpy as np
import pytest

from pumphealth.features import build_features


def test_zero_means_unknown(pumps):
    pumps.loc[0, ["construction_year", "gps_height", "population", "longitude"]] = 0
    row = build_features(pumps).loc[0]
    assert row[["pump_age", "gps_height", "population_log", "longitude", "latitude"]].isna().all()


def test_known_coordinates_are_kept(pumps):
    # The first version of the project replaced every pump's position with its district's middle point.
    features = build_features(pumps)
    np.testing.assert_allclose(features["longitude"], pumps["longitude"])
    np.testing.assert_allclose(features["latitude"], pumps["latitude"])


def test_pump_age_uses_the_survey_date(pumps):
    pumps.loc[0, ["date_recorded", "construction_year"]] = ["2013-02-01", 1998]
    pumps.loc[1, ["date_recorded", "construction_year"]] = ["2011-02-01", 2012]
    assert build_features(pumps)["pump_age"].iloc[:2].tolist() == [15, 0]


@pytest.mark.parametrize("value", [None, "", "0", "Unknown", " NONE "])
def test_placeholders_become_missing(pumps, value):
    pumps["funder"] = pumps["funder"].astype(object)
    pumps.loc[0, "funder"] = value
    assert build_features(pumps).loc[0, "funder"] == "missing"


def test_true_and_false_read_the_same_as_text_or_boolean(pumps):
    as_text = pumps.assign(permit="True")
    as_boolean = pumps.assign(permit=True)
    assert build_features(as_text)["permit"].equals(build_features(as_boolean)["permit"])


def test_input_is_not_changed(pumps):
    before = pumps.copy()
    build_features(pumps)
    assert pumps.equals(before)
