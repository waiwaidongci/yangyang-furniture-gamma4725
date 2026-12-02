"""Request contracts for shared cup reconciliation."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


_ID_PATTERN = r"^[A-Za-z0-9._:-]+$"


class CupSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    cup_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    volume_ml: float = Field(ge=0, le=1_000_000)


class CupUsageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    cup_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    chair_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    edge_id: str | None = Field(default=None, min_length=1, max_length=96, pattern=_ID_PATTERN)


class ChairEstimateInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    chair_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    expected_fluid_ml: float = Field(ge=0, le=1_000_000)


class ChairMeasurementInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    chair_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    measured_ml: float = Field(ge=0, le=1_000_000)


class CupReconciliationRegisterInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    station_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    shift_key: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    registration_key: str | None = Field(default=None, min_length=1, max_length=96, pattern=_ID_PATTERN)
    run_id: UUID | None = None
    cups: list[CupSpec] = Field(min_length=1, max_length=500)
    usages: list[CupUsageInput] = Field(min_length=1, max_length=5000)
    estimates: list[ChairEstimateInput] | None = Field(default=None, max_length=5000)
    measurements: list[ChairMeasurementInput] = Field(default_factory=list, max_length=5000)

    @model_validator(mode="after")
    def require_estimate_source(self):
        if self.run_id is None and not self.estimates:
            raise ValueError("Provide run_id for an approved Gamma release or explicit estimates.")
        if self.run_id is not None and self.estimates is not None:
            raise ValueError("Use either run_id or estimates; approved run estimates are authoritative.")
        return self


class CupReweighInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)

    record_key: str = Field(min_length=1, max_length=128, pattern=_ID_PATTERN)
    chair_id: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    measured_ml: float = Field(ge=0, le=1_000_000)
    current_shift_key: str = Field(min_length=1, max_length=96, pattern=_ID_PATTERN)
    current_station_id: str | None = Field(default=None, min_length=1, max_length=96, pattern=_ID_PATTERN)


class CupShiftCloseInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128, pattern=_ID_PATTERN)
