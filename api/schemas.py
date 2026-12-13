from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MachineReading(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    machine_id: str | None = Field(default=None, min_length=1, pattern=r"^[^/\\]+$")
    product_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0)
    process_temperature_k: float = Field(gt=0)
    rotational_speed_rpm: int = Field(ge=0)
    torque_nm: float = Field(ge=0)
    tool_wear_min: int = Field(ge=0)

    @field_validator("machine_id")
    @classmethod
    def validate_id(cls, value):
        if value in {".", ".."}:
            raise ValueError("Enter a machine identifier.")
        return value
