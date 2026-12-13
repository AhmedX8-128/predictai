import pandas as pd


def predict_reading(saved_model, reading):
    model_input = pd.DataFrame([{
        "Type": reading.product_type,
        "Air temperature [K]": reading.air_temperature_k,
        "Process temperature [K]": reading.process_temperature_k,
        "Rotational speed [rpm]": reading.rotational_speed_rpm,
        "Torque [Nm]": reading.torque_nm,
        "Tool wear [min]": reading.tool_wear_min,
    }])
    probability = float(saved_model["pipeline"].predict_proba(model_input)[0, 1])
    threshold = float(saved_model["alert_threshold"])
    return {
        "failure_probability": probability,
        "alert_threshold": threshold,
        "alert": probability > threshold,
    }
