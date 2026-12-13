import numpy as np


def add_machine_features(readings):
    data = readings.copy()
    data["Temperature difference [K]"] = (
        data["Process temperature [K]"] - data["Air temperature [K]"]
    )
    data["Torque x wear [Nm min]"] = data["Torque [Nm]"] * data["Tool wear [min]"]
    data["Power [W]"] = data["Torque [Nm]"] * data["Rotational speed [rpm]"] * (2 * np.pi / 60)
    return data
