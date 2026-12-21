"""Released RSIAT with only a numerically identical CPU-memory wrapper."""

from models.rsiat import Learner as ReleasedLearner
from utils.memory import bounded_displacement


class Learner(ReleasedLearner):
    displacement = bounded_displacement
