"""
Preset Sample Claims for 1-Click Viva Presentations
Demonstrates a mix of supported, disproven, and unverified viral claims.
"""

SAMPLE_SCENARIOS = {
    "Fitness & Supplements (Mixed Claims)": {
        "title": "Creatine & Kidney Health",
        "text": (
            "Creatine monohydrate is one of the most popular sports supplements. "
            "However, clinical trials have proven that taking creatine causes permanent kidney damage in healthy adults. "
            "Additionally, creatine supplementation significantly increases muscle strength and power output during high-intensity training."
        ),
        "description": "Tests how the system detects an accurate claim (muscle strength) and flags a common gym myth (kidney damage)."
    },
    "Viral Health Myth (Disproven)": {
        "title": "Lemon Water Cancer Cure",
        "text": (
            "Drinking warm lemon water every morning destroys cancer cells 10,000 times more effectively than chemotherapy. "
            "Doctors confirm that cancer cannot survive in an alkaline body environment."
        ),
        "description": "Tests disproving viral social media medical misinformation against medical literature."
    },
    "Cardiovascular & Longevity (Supported)": {
        "title": "Aerobic Exercise & Heart Health",
        "text": (
            "Regular aerobic exercise significantly reduces all-cause cardiovascular disease mortality. "
            "Consistent physical activity improves insulin sensitivity in patients with metabolic syndrome."
        ),
        "description": "Tests positive verification of well-established medical scientific consensus."
    },
    "Nutrition & Metabolism (Nuanced / Needs Context)": {
        "title": "Intermittent Fasting & Diabetes",
        "text": (
            "Intermittent fasting permanently cures Type 2 diabetes within four weeks. "
            "Time-restricted feeding leads to reductions in fasting blood glucose levels and modest weight loss."
        ),
        "description": "Tests separating an exaggerated claim ('permanently cures') from a modest real benefit."
    }
}

