from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Count = Annotated[StrictInt, Field(ge=0)]


class CreditFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    RevolvingUtilizationOfUnsecuredLines: Nonnegative
    age: Count
    NumberOfTime30_59DaysPastDueNotWorse: Count = Field(alias="NumberOfTime30-59DaysPastDueNotWorse")
    DebtRatio: Nonnegative
    MonthlyIncome: Nonnegative | None
    NumberOfOpenCreditLinesAndLoans: Count
    NumberOfTimes90DaysLate: Count
    NumberRealEstateLoansOrLines: Count
    NumberOfTime60_89DaysPastDueNotWorse: Count = Field(alias="NumberOfTime60-89DaysPastDueNotWorse")
    NumberOfDependents: Count | None


FEATURES = [field.alias or name for name, field in CreditFeatures.model_fields.items()]


class Prediction(BaseModel):
    probability: Annotated[float, Field(ge=0, le=1)]
    risk_class: Literal[0, 1] = Field(alias="class")
    model_version: str
