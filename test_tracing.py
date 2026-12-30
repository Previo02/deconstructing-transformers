import torch
import numpy as np
import seaborn as sns

from torch.utils.data import DataLoader, TensorDataset, Subset
from typing import Tuple
from enum import Enum
from tracer import Tracer
from src.model import TransformerLikeModel
from src.train import train_transformer_model
from src.plot_utils import (
    reconstruct_from_deltas,
    flatten_prediction_windows,
)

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

def create_datasets(normalization: Normalization, series: np.ndarray, sequence_length: int = 12, prediction_length: int = 4) -> Tuple[TensorDataset, np.ndarray]:
    """
        Create training and testing datasets from the custom datasets or airline passengers datasets.

        :param sequence_length: Length of the input sequences
        :param prediction_length: Length of the prediction sequences
        :param normalization: Normalization method to apply

        :return: A tuple containing the training/testing datasets and the original series
    """
    original_series = normalization.normalize(series)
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

def run(input_series: np.ndarray, run_identifier: str):
    NUM_HEADS = 1
    EMBED_SIZE = 12
    ENCODER_SIZE = 1
    DECODER_SIZE = 1
    SEQUENCE_LENGTH = 12
    PREDICTION_LENGTH = 2
    EPOCHS = 100
    BATCH_SIZE = 12
    DROPOUT = 0.00
    TRAIN_PERCENTAGE = 0.916
    DELTA = False
    torch.manual_seed(42)

    """
    series added for testing purposes, can be replaced with get_airline_passenger_data() or other datasets, in this case series is passed as an argument to the run function.
    the main loop decides which type of series to generate and use (Linear, Sinusoidal, etc.).
    """
    datasets, original_series = create_datasets(
        normalization=Normalization.RAW,
        series=input_series,
        sequence_length=SEQUENCE_LENGTH,
        prediction_length=PREDICTION_LENGTH
    )
    
    train_size = int(TRAIN_PERCENTAGE * len(datasets))
    train_dataset = Subset(datasets, range(0, train_size))
    test_dataset = Subset(datasets, range(train_size, len(datasets)))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train size: {train_size}, Test size: {len(datasets) - train_size}")

    model = TransformerLikeModel(
        embed_size=EMBED_SIZE,
        encoder_size=ENCODER_SIZE,
        decoder_size=DECODER_SIZE,
        output_len=PREDICTION_LENGTH,
        num_head_enc=NUM_HEADS,
        num_head_dec_1=NUM_HEADS,
        num_head_dec_2=NUM_HEADS,
        dropout=DROPOUT,
        max_seq_length=SEQUENCE_LENGTH,
        ff_multiplicator=1
    )

    print("Number of trainable parameters: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
    X, _ = datasets[:1]
    tracer = Tracer(X, run_identifier, epoca_iniziale = 0, epoca_finale=EPOCHS)
    
    train_loss, test_loss = train_transformer_model(
        model=model, 
        epochs=EPOCHS, 
        teacher_forcing_ratio=0.9, 
        verbose=True,
        train_data_loader=train_loader, 
        test_data_loader=test_loader,
        pretrain_seca=True,
        delta=DELTA,
        on_epoch_end=tracer,
    )

    model.eval()
    with torch.no_grad():
        predictions = []
        for i in range(0, len(original_series) - SEQUENCE_LENGTH, PREDICTION_LENGTH):
            input_seq = torch.tensor(original_series[i:i + SEQUENCE_LENGTH].reshape(-1, 1), dtype=torch.float32).unsqueeze(0)
            pred = model(input_seq).squeeze().cpu().numpy()
            predictions.append(pred)

        if DELTA:
            prediction_series = reconstruct_from_deltas(predictions, original_series, SEQUENCE_LENGTH, PREDICTION_LENGTH)
        else:
            flat_preds = flatten_prediction_windows(predictions)
            prediction_series = np.full(len(original_series), np.nan)
            if flat_preds.size > 0:
                prediction_series[SEQUENCE_LENGTH:SEQUENCE_LENGTH+len(flat_preds)] = flat_preds

    print(f"Train Loss = {train_loss:.6f}, Test Loss = {test_loss:.6f}")

def main(n_rette=5):
    rng = np.random.default_rng(42)
    open("trace_epochs.txt", "w").close()

    #TEST AIRLINE PASSENGER DATA
    #original_series = get_airline_passenger_data()
    # TEST RETTA GENERATA, da provare con normalization.RAW
    #original_series = np.random.uniform(0.5, 5) * np.arange(150, dtype=np.float64) + np.random.uniform(50, 150)
    #TEST RETTA, da provare con normalization.RAW
    #original_series = np.full(150, 0.55, dtype=np.float64)
    #TEST SINUSOIDE
    #original_series = 50.0 + 20.0 * np.sin(2 * np.pi * np.arange(150) / 12)

    for run_id in range(n_rette):
        print(f"Running test, run_id: {run_id}")
        a = rng.uniform(-2.0, 2.0)
        b = rng.uniform(-1.0, 1.0)
        series = b + a * np.linspace(0, 1, 500)
        run(series, f"Retta {run_id:03d}: y = {b:.4f} + {a:.4f} * x/150")

if __name__ == "__main__":
    main()
