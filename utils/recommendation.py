def generate_recommendation(diagnosis, severity_score):
    """
    Generate recommendations based on prediction + severity.
    """

    if diagnosis is None:
        return "No diagnosis available."

    if "Pneumonia" in diagnosis:
        if severity_score >= 4:
            return "Severe pneumonia detected. Immediate medical attention recommended."
        elif severity_score == 3:
            return "Moderate pneumonia. Follow-up with doctor soon."
        else:
            return "Mild pneumonia. Monitor symptoms and rest."

    return "No significant abnormalities detected."

