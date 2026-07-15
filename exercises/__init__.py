# registry of all available exercises
# to add a new one:
#   1) make a new file in this folder 
#   2) define an Exercise instance in it
#   3) import it here and add it to _EXERCISES below

from typing import Dict, List

from exercises.base import Exercise, FormRule, DIFFICULTIES
from exercises.squat import squat
from exercises.pushup import pushup


_EXERCISES: Dict[str, Exercise] = {
    squat.name:  squat,
    pushup.name: pushup,
    # add more here:
    # situp.name:  situp,
    # bicep_curl.name: bicep_curl,
}


def list_exercises() -> List[Exercise]:
    # for the dropdown in the UI
    return list(_EXERCISES.values())


def list_exercise_names() -> List[str]:
    return [ex.name for ex in list_exercises()]


def list_display_names() -> List[str]:
    return [ex.display_name for ex in list_exercises()]


def get_exercise(name: str) -> Exercise:
    if name not in _EXERCISES:
        raise KeyError(
            f"Unknown exercise '{name}'. Available: {list(_EXERCISES)}"
        )
    return _EXERCISES[name]


def get_exercise_by_display_name(display_name: str) -> Exercise:
    # UI passes the display name, we look up the actual exercise
    for ex in list_exercises():
        if ex.display_name == display_name:
            return ex
    raise KeyError(f"No exercise with display name '{display_name}'")


__all__ = [
    "Exercise",
    "FormRule",
    "DIFFICULTIES",
    "list_exercises",
    "list_exercise_names",
    "list_display_names",
    "get_exercise",
    "get_exercise_by_display_name",
]
