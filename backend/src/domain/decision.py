"""Handoff criterion for 二手布面家具清洁耗量配给."""


RULE = {"metric": 'holdout_gamma_deviance', "operator": '<=', "threshold": 0.065,
        "success_action": 'portion_upholstery_workbench_fluid', "fallback_action": 'review_upholstery_trial_application'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value <= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
