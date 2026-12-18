import numpy as np


def create_financial_features(data):
    data = data.copy()

    data["CREDIT_INCOME_RATIO"] = (
        data["AMT_CREDIT"] /
        data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    data["ANNUITY_INCOME_RATIO"] = (
        data["AMT_ANNUITY"] /
        data["AMT_INCOME_TOTAL"].replace(0, np.nan)
    )

    data["CREDIT_ANNUITY_RATIO"] = (
        data["AMT_CREDIT"] /
        data["AMT_ANNUITY"].replace(0, np.nan)
    )

    data["INCOME_PER_PERSON"] = (
        data["AMT_INCOME_TOTAL"] /
        data["CNT_FAM_MEMBERS"].replace(0, np.nan)
    )

    data["CREDIT_GOODS_RATIO"] = (
        data["AMT_CREDIT"] /
        data["AMT_GOODS_PRICE"].replace(0, np.nan)
    )

    return data


def create_demographic_features(data):
    data = data.copy()

    data["EMPLOYMENT_AGE_RATIO"] = (
        data["YEARS_EMPLOYED"] /
        data["AGE_YEARS"].replace(0, np.nan)
    )

    data["CHILDREN_FAMILY_RATIO"] = (
        data["CNT_CHILDREN"] /
        data["CNT_FAM_MEMBERS"].replace(0, np.nan)
    )

    return data


def create_external_score_features(data):
    data = data.copy()

    external_columns = [
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3"
    ]

    scores = data[external_columns]

    data["EXT_SOURCE_MEAN"] = scores.mean(axis=1)
    data["EXT_SOURCE_STD"] = scores.std(axis=1)
    data["EXT_SOURCE_MIN"] = scores.min(axis=1)
    data["EXT_SOURCE_MAX"] = scores.max(axis=1)
    data["EXT_SOURCE_COUNT"] = scores.count(axis=1)

    return data


def engineer_features(data):
    data = create_financial_features(data)
    data = create_demographic_features(data)
    data = create_external_score_features(data)

    return data