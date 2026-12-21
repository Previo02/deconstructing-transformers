import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, Subset

from typing import Tuple
from enum import Enum
import matplotlib.pyplot as plt
import seaborn as sns

from src.model import TransformerLikeModel
from src.train import train_transformer_model
from src.plot_utils import (
    reconstruct_from_deltas,
    flatten_prediction_windows,
    #plot_forecast_window,
    plot_series_with_predictions,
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

def create_airline_datasets(sequence_length: int = 12, prediction_length: int = 4, normalization: Normalization = Normalization.MIN_MAX) -> Tuple[TensorDataset, np.ndarray]:
    """
        Create training and testing datasets from the airline passenger data.

        :param sequence_length: Length of the input sequences
        :param prediction_length: Length of the prediction sequences
        :param normalization: Normalization method to apply

        :return: A tuple containing the training/testing datasets and the original series
    """
    #TEST
    #original_series = get_airline_passenger_data()
    original_series = 10.0 * np.arange(150, dtype=np.float64)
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

def main():
    NUM_HEADS = 2
    EMBED_SIZE = 12
    ENCODER_SIZE = 1
    DECODER_SIZE = 1
    SEQUENCE_LENGTH = 12
    PREDICTION_LENGTH = 1
    EPOCHS = 400
    BATCH_SIZE = 16
    DROPOUT = 0.00
    TRAIN_PERCENTAGE = 0.916
    DELTA = False
    torch.manual_seed(42)

    datasets, original_series = create_airline_datasets(
        sequence_length=SEQUENCE_LENGTH,
        prediction_length=PREDICTION_LENGTH,
        normalization=Normalization.MIN_MAX
    )

    plt.rcParams.update({'font.size': 18})
    fig, axes = plt.subplots(1, 1, figsize=(12, 6))
    
    """
    years = np.arange(1949, 1961, 1/12)[:len(original_series)]
    axes[0].plot(years, original_series, 'b-', linewidth=2)
    axes[0].set_title('Original Data (1949-1960)')
    axes[0].set_ylabel('Passengers')
    axes[0].grid(True, alpha=0.3)
    """
    
    train_size = int(TRAIN_PERCENTAGE * len(datasets))
    print(f"Train size: {train_size}, Test size: {len(datasets) - train_size}")
    train_dataset = Subset(datasets, range(0, train_size))
    test_dataset = Subset(datasets, range(train_size, len(datasets)))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)

    torch.manual_seed(42)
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
    
    train_loss, test_loss = train_transformer_model(
        model=model, 
        epochs=EPOCHS, 
        teacher_forcing_ratio=0.75, 
        verbose=True,
        train_data_loader=train_loader, 
        test_data_loader=test_loader,
        pretrain_seca=True,
        delta=DELTA,
        weight_decay= 0.04349538388049385,
        gamma= 0.9461487353855267,
        step_size= 175
    )
    
    model.eval()
    with torch.no_grad():
        """
        X_plot, y_plot = next(iter(test_loader))
        pred_plot = model.forward(X_plot)
        
        X_np = X_plot[0].squeeze().numpy()
        y_np = y_plot[0].squeeze().numpy()
        pred_np = pred_plot[0].squeeze().cpu().numpy()

        plot_forecast_window(X_np, y_np, pred_np, delta=DELTA, ax=axes[1])
        axes[1].set_title('Forecast in Testing')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        axes.plot(range(len(original_series)), original_series, 'b-', label='Original Series', linewidth=2)
        train_size = int(TRAIN_PERCENTAGE * len(original_series))
        axes.plot(
            range(train_size, len(original_series)),
            original_series[train_size:],
            'g-', label='Test Series', linewidth=2
        )
        """

        model.eval()
        with torch.no_grad():
            predictions = []
            for i in range(0, len(original_series) - SEQUENCE_LENGTH, PREDICTION_LENGTH):
                input_seq = torch.tensor(original_series[i:i + SEQUENCE_LENGTH].reshape(-1, 1), dtype=torch.float32).unsqueeze(0)
                pred = model.forward(input_seq).squeeze().cpu().numpy()
                predictions.append(pred)

            if DELTA:
                prediction_series = reconstruct_from_deltas(predictions, original_series, SEQUENCE_LENGTH, PREDICTION_LENGTH)
            else:
                flat_preds = flatten_prediction_windows(predictions)
                prediction_series = np.full(len(original_series), np.nan)
                if flat_preds.size > 0:
                    prediction_series[SEQUENCE_LENGTH:SEQUENCE_LENGTH+len(flat_preds)] = flat_preds

            print("\n========== FORECAST RESULTS ==========")
            print(f"{'Index':>5} {'Original':>12} {'Predicted':>12} {'Split':>10}")
            train_size = int(TRAIN_PERCENTAGE * len(original_series))
            for i in range(SEQUENCE_LENGTH, len(original_series)):
                original = original_series[i]
                predicted = prediction_series[i]
                split = "TRAIN" if i < train_size else "TEST"
                if np.isnan(predicted):
                    print(f"{i:5d} {original:12.4f} {'---':>12} {split:>10}")
                else:
                    print(f"{i:5d} {original:12.4f} {predicted:12.4f} {split:>10}")

            plot_series_with_predictions(original_series, prediction_series, train_percentage=TRAIN_PERCENTAGE, ax=axes)
            axes.set_title('Original vs Predicted Series')
            axes.set_ylabel('Passengers')
        
    print(f"Train Loss = {train_loss:.6f}, Test Loss = {test_loss:.6f}")
    
    plt.tight_layout()
    plt.show()

    # model.save_model(path=f"checkpoints/airline_{test_loss:.6f}.pth")

if __name__ == "__main__":
    main()
