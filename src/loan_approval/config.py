"""Configuration constants and schemas for loan approval prediction."""

from __future__ import annotations

TARGET_COLUMN = "Loan_Approved"
ID_COLUMN = "Applicant_ID"
RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_MAPPING = {"No": 0, "Yes": 1}

NUMERIC_FEATURES = (
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
)

ORDINAL_EDUCATION_COLUMN = "Education_Level"
EDUCATION_ORDER = ("Not Graduate", "Graduate")

NOMINAL_FEATURES = (
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
)

REQUIRED_COLUMNS = (
    ID_COLUMN,
    *NUMERIC_FEATURES,
    ORDINAL_EDUCATION_COLUMN,
    *NOMINAL_FEATURES,
    TARGET_COLUMN,
)
