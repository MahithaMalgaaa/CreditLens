import numpy as np


def clean_employment(data):
    data = data.copy()

    data["DAYS_EMPLOYED_ANOMALY"] = (
        data["DAYS_EMPLOYED"] == 365243
    ).astype(int)

    data["DAYS_EMPLOYED"] = data["DAYS_EMPLOYED"].replace(
        365243, np.nan
    )

    data["YEARS_EMPLOYED"] = -data["DAYS_EMPLOYED"] / 365.25

    data = data.drop(columns=["DAYS_EMPLOYED"])

    return data


def transform_age(data):
    data = data.copy()

    data["AGE_YEARS"] = -data["DAYS_BIRTH"] / 365.25

    data = data.drop(columns=["DAYS_BIRTH"])

    return data


def clean_data(data):
    data = clean_employment(data)
    data = transform_age(data)

    return data