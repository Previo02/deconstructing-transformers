import optuna
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader

from ristoranti import RistorantiDataset
from src.model import TransformerLikeModel
from src.train import train_transformer_model

SEQUENCE_LENGTH = 7
PREDICTION_LENGTH = 7
ENCODER_SIZE = 1
DECODER_SIZE = 1
EMBED_SIZE = 4

# Hyperparameter search-space definitions
NUM_HEADS_CHOICES = [1, 2, 4]
BATCH_SIZES = [2, 4, 8, 16, 32]
EPOCHS = 400
DROPOUT_RANGE = (0.0, 0.30)
LR_RANGE = (1e-4, 1e-1)
DECAY_RANGE = (1e-6, 1e-1)
SCHEDULER_STEP_SIZE = [50, 200, 25]
SCHEDULER_GAMMA = [0.3, 1.0]
TEACHER_FORCING = [0.5, 1.0, 0.1]
FF_MULTIPLICATOR = [1, 2, 4]
TRAIN_PERCENTAGE = 0.75
SEED = 42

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
    df = pd.read_csv('ristorantiGTrend.csv')
    series = df.iloc[:, 1].values.astype(np.float32)
    series = series[:35]
    min_val = np.min(series)
    max_val = np.max(series)
    series = (series - min_val) / (max_val - min_val)
    dataset = RistorantiDataset(series, SEQUENCE_LENGTH, PREDICTION_LENGTH)

    torch.manual_seed(SEED)
    output_len = PREDICTION_LENGTH
    epochs = EPOCHS 

    split_idx = int(TRAIN_PERCENTAGE * len(dataset))
    train_set = torch.utils.data.Subset(dataset, range(split_idx))
    test_set = torch.utils.data.Subset(dataset, range(split_idx, len(dataset)))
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
        max_seq_length=120,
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
    study.optimize(objective, n_trials=50, n_jobs=1)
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