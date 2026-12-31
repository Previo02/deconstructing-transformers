import numpy as np
from enum import Enum

class Normalization(Enum):
    RAW = "raw"
    MIN_MAX = "min_max"
    STANDARD = "standard"
    LOG = "log"
    LOG_MIN_MAX = "log_min_max"

    def initialize_values(self, max_val: float = 0, min_val: float = 0, std_val: float = 0, mean_val: float = 0):
        self._max_val: float = max_val
        self._min_val: float = min_val
        self._std_val: float = std_val
        self._mean_val: float = mean_val

    def normalize(self, series: np.ndarray) -> np.ndarray:
        if self == Normalization.RAW:
            return series
        elif self == Normalization.MIN_MAX:
            self.initialize_values(max_val=series.max(), min_val=series.min())
            return (series - self._min_val) / (self._max_val - self._min_val)
        elif self == Normalization.STANDARD:
            self.initialize_values(mean_val=series.mean(), std_val=series.std())
            return (series - self._mean_val) / self._std_val
        elif self == Normalization.LOG:
            return np.log(series + 1)
        elif self == Normalization.LOG_MIN_MAX:
            log_series = np.log(series + 1)
            self.initialize_values(max_val=log_series.max(), min_val=log_series.min())
            return (log_series - self._min_val) / (self._max_val - self._min_val)
        else:
            raise ValueError("Unknown normalization method")

    def convert(self, value: float) -> float:
        if self == Normalization.RAW:
            return value
        elif self == Normalization.MIN_MAX:
            return value * (self._max_val - self._min_val) + self._min_val
        elif self == Normalization.STANDARD:
            return value * self._std_val + self._mean_val
        elif self == Normalization.LOG:
            return np.exp(value) - 1
        elif self == Normalization.LOG_MIN_MAX:
            return (np.exp(value) - 1) * (self._max_val - self._min_val) + self._min_val
        else:
            raise ValueError("Unknown normalization method")