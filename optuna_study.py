import optuna
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Subset, TensorDataset
import seaborn as sns

from restaurant.restaurant import RistorantiDataset
from src.model import TransformerLikeModel
from src.train import train_transformer_model

from typing import Tuple
from enum import Enum

SEQUENCE_LENGTH = 7
PREDICTION_LENGTH = 7
ENCODER_SIZE = 1
DECODER_SIZE = 1
EMBED_SIZE = 4

# Hyperparameter search-space definitions
NUM_HEADS_CHOICES = [1, 2, 4]
BATCH_SIZES = [2, 4, 8, 16, 32]
EPOCHS = 300
DROPOUT_RANGE = (0.0, 0.30)
LR_RANGE = (1e-4, 1e-1)
DECAY_RANGE = (1e-6, 1e-1)
SCHEDULER_STEP_SIZE = [50, 200, 25]
SCHEDULER_GAMMA = [0.3, 1.0]
TEACHER_FORCING = [0.5, 1.0, 0.1]
FF_MULTIPLICATOR = [1, 2, 4]
TRAIN_PERCENTAGE = 0.75
SEED = 42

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

def get_airline_passenger_data() -> np.ndarray:
    """Load and preprocess the airline passenger dataset."""
    flights = sns.load_dataset('flights')
    series = flights.pivot(index='year', columns='month', values='passengers')
    series = series.values.flatten()
    return series

def create_airline_datasets(sequence_length: int = 12, prediction_length: int = 4, normalization: Normalization = Normalization.MIN_MAX) -> Tuple[TensorDataset, np.ndarray]:
    """
        Create training and testing datasets from the airline passenger data.

        :param sequence_length: Length of the input sequences
        :param prediction_length: Length of the prediction sequences
        :param normalization: Normalization method to apply

        :return: A tuple containing the training/testing datasets and the original series
    """
    original_series = get_airline_passenger_data()
    original_series = normalization.normalize(original_series)

    datasets = []
    for i in range(0, len(original_series) - sequence_length - prediction_length + 1):
        seq = original_series[i:i + sequence_length].reshape(-1, 1)
        target = original_series[i + sequence_length:i + sequence_length + prediction_length].reshape(-1, 1)
        datasets.append((torch.tensor(seq, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)))

    datasets = TensorDataset(
        torch.stack([item[0] for item in datasets]),
        torch.stack([item[1] for item in datasets])
    )

    return datasets, original_series

def objective(trial: optuna.trial.Trial):

    # Hyperparameters
    num_heads = trial.suggest_categorical("num_head_enc", NUM_HEADS_CHOICES)
    dropout = trial.suggest_float("dropout", DROPOUT_RANGE[0], DROPOUT_RANGE[1])
    learning_rate = trial.suggest_float("lr", LR_RANGE[0], LR_RANGE[1])
    batch_size = trial.suggest_categorical("batch_size", BATCH_SIZES)
    weight_decay_range = trial.suggest_float("weight_decay_range", DECAY_RANGE[0], DECAY_RANGE[1])
    scheduler_step_size = trial.suggest_int(
        "scheduler_step_size",
        low=SCHEDULER_STEP_SIZE[0],
        high=SCHEDULER_STEP_SIZE[1],
        step=SCHEDULER_STEP_SIZE[2]
    )
    scheduler_gamma = trial.suggest_float("scheduler_gamma", SCHEDULER_GAMMA[0], SCHEDULER_GAMMA[1])
    teacher_forcing = trial.suggest_float(
        "teacher_forcing",
        low=TEACHER_FORCING[0],
        high=TEACHER_FORCING[1],
        step=TEACHER_FORCING[2]
    )
    ff_multiplicator = trial.suggest_categorical("ff_multiplicator", FF_MULTIPLICATOR)

    # Dataset
    """df = pd.read_csv('restaurant/ristorantiGTrend.csv')
    series = df.iloc[:, 1].values.astype(np.float32)
    series = series[:35]
    min_val = np.min(series) # type: ignore
    max_val = np.max(series) # type: ignore
    series = (series - min_val) / (max_val - min_val)
    dataset = RistorantiDataset(series, SEQUENCE_LENGTH, PREDICTION_LENGTH)"""

    dataset, original_series = create_airline_datasets(
            sequence_length=SEQUENCE_LENGTH,
            prediction_length=PREDICTION_LENGTH,
            normalization=Normalization.MIN_MAX
        )
    
    """
    years = np.arange(1949, 1961, 1/12)[:len(original_series)]
        axes[0].plot(years, original_series, 'b-', linewidth=2)
        axes[0].set_title('Original Data (1949-1960)')
        axes[0].set_ylabel('Passengers')
        axes[0].grid(True, alpha=0.3)
    """

    torch.manual_seed(SEED)
    output_len = PREDICTION_LENGTH
    epochs = EPOCHS 
    train_size = int(TRAIN_PERCENTAGE * len(dataset))
    print(f"Train size: {train_size}, Test size: {len(dataset) - train_size}")
    
    split_idx = int(TRAIN_PERCENTAGE * len(dataset))
    train_set = Subset(dataset, range(split_idx))
    test_set = Subset(dataset, range(split_idx, len(dataset)))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    model = TransformerLikeModel(
        embed_size=EMBED_SIZE,
        encoder_size=ENCODER_SIZE,
        decoder_size=DECODER_SIZE,
        input_size=1,
        num_head_enc=num_heads,
        num_head_dec_1=num_heads,
        num_head_dec_2=num_heads,
        dropout=dropout,
        output_len=output_len,
        positional_embedding_method="learnable",
        #originale max seq lenght = 120
        max_seq_length=12,
        #AGGIUNTO ANCHE AL MODEL.PY
        ff_multiplicator=ff_multiplicator
    )

    train_loss, val_loss = train_transformer_model(
        model,
        epochs=epochs,
        train_data_loader=train_loader,
        test_data_loader=test_loader,
        verbose=False,
        check_losses=False,
        early_stopping=False,
        learning_rate=learning_rate,
        #AGGIUNTI QUESTI ANCHE AL TRAIN.PY
        teacher_forcing_ratio=teacher_forcing,
        weight_decay=weight_decay_range,
        step_size=scheduler_step_size,
        gamma=scheduler_gamma
    )

    return val_loss ** 0.5

if __name__ == "__main__":
    study = optuna.create_study(direction="minimize", study_name="transformer_timeseries")
    study.optimize(objective, n_trials=300, n_jobs=1)
    optuna.importance.get_param_importances(study)

    #print top 20 trial
    df = study.trials_dataframe().sort_values("value").head(20)
    print(df[["value"] + [c for c in df.columns if c.startswith("params_")]])

    print("Best trial:")
    trial_value = study.best_trial
    print(f"  Value: {trial_value.value}")
    print("  Params: ")
    for k, v in trial_value.params.items():
        print(f"    {k}: {v}")