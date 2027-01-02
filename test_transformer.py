import torch
import numpy as np

from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple
from tracer import Tracer
from src.model import TransformerLikeModel
from src.train import train_transformer_model
from normalization import Normalization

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

def create_datasets(normalization: Normalization, series: np.ndarray, sequence_length: int = 12, prediction_length: int = 4) -> Tuple[TensorDataset, np.ndarray]:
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

def run(model, train_dataset, test_dataset, run_identifier):

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train size: {len(train_dataset)}, "f"Test size: {len(test_dataset)}")
    print("Number of trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    X, _ = train_dataset[:1]
    tracer = Tracer(run_identifier, epoca_iniziale=0, epoca_finale=EPOCHS)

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

    print(f"Train Loss = {train_loss:.6f}, " f"Test Loss = {test_loss:.6f}")
    return train_loss, test_loss

def main(n_rette=100, rette_len=240):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    open("trace_epochs.txt", "w").close()

    train_X = []
    train_y = []
    test_X = []
    test_y = []

    for run_id in range(n_rette):
        #156 rette
        #a = rng.uniform(-2.0, 2.0)
        #b = rng.uniform(-1.0, 1.0)
        #series = b + a * np.linspace(0, 1, rette_len)

        #240 sinusoidi
        ampiezza = rng.choice([10.0, 15.0])
        periodo = rng.choice([12, 24, 48])
        series = 50.0 + ampiezza * np.sin(2 * np.pi * np.arange(rette_len) / periodo)

        """datasets, _ = create_datasets(
            normalization=Normalization.RAW,
            series=series,
            sequence_length=SEQUENCE_LENGTH,
            prediction_length=PREDICTION_LENGTH
        )
        train_size = int(TRAIN_PERCENTAGE * len(datasets))
        train_subset = Subset(datasets, range(0, train_size))
        test_subset = Subset(datasets, range(train_size, len(datasets)))

        train_X.append(train_subset[:][0])
        train_y.append(train_subset[:][1])
        test_X.append(test_subset[:][0])
        test_y.append(test_subset[:][1])"""

         #Test divisione train/test, test solo su punti non nel training set.
        cut = int(TRAIN_PERCENTAGE * len(series))
        train_series = series[:cut]
        train_data, _ = create_datasets(
            Normalization.RAW,
            train_series,
            SEQUENCE_LENGTH,
            PREDICTION_LENGTH
        )

        test_series = series[cut - SEQUENCE_LENGTH:]
        test_data, _ = create_datasets(
            Normalization.RAW,
            test_series,
            SEQUENCE_LENGTH,
            PREDICTION_LENGTH
        )
        train_X.append(train_data.tensors[0])
        train_y.append(train_data.tensors[1])
        test_X.append(test_data.tensors[0])
        test_y.append(test_data.tensors[1])
        print(f"Retta {run_id:03d}: "f"Sinusoide, ampiezza {ampiezza}, periodo {periodo}")
   
    train_dataset = TensorDataset(torch.cat(train_X, dim=0), torch.cat(train_y, dim=0))
    test_dataset = TensorDataset(torch.cat(test_X, dim=0), torch.cat(test_y, dim=0))
    print("\n--- DATASET COMPLESSIVO ---")
    print("Training samples:", len(train_dataset))
    print("Test samples:", len(test_dataset))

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

    print("\n--- TRAINING TRANSFORMER ---")
    run(
        model=model,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        run_identifier=f"Training su {n_rette} rette"
    )

if __name__ == "__main__":
    main()