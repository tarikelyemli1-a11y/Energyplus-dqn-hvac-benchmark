
"""
train_dqn_v3.py

DQN V3 training script for the EnergyPlus-informed HVAC benchmark.

This script trains a discrete-action DQN controller using:
- occupancy-constrained V3 action space,
- 8-dimensional state vector,
- two hidden layers of 64 neurons,
- replay buffer,
- target network,
- epsilon-greedy exploration,
- Huber loss,
- Adam optimizer.

Important:
The reward uses a designed benchmark energy proxy. It is not physical HVAC electricity
and must not be interpreted as kWh savings.
"""

from pathlib import Path
from collections import deque
import argparse
import random
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# Paths and imports
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "dqn_v3_training"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Column detection utilities
# ============================================================

COLUMN_CANDIDATES = {
    "outdoor_temperature": [
        "outdoor_temperature",
        "outdoor_temp",
        "site_outdoor_air_drybulb_temperature",
        "site outdoor air drybulb temperature",
        "outdoor drybulb temperature",
        "drybulb",
        "t_out",
        "T_out",
    ],
    "indoor_temperature": [
        "indoor_temperature",
        "mean_indoor_temperature",
        "mean_zone_temperature",
        "zone_mean_air_temperature",
        "mean indoor temperature",
        "indoor temp",
        "t_int",
        "T_int",
    ],
    "occupancy": [
        "occupancy",
        "occupied",
        "occupancy_binary",
        "is_occupied",
        "people_count",
        "occupant_count",
        "people occupant count",
    ],
    "hour": [
        "hour",
        "hour_of_day",
        "Hour",
    ],
    "month": [
        "month",
        "month_of_year",
        "Month",
    ],
}


def normalize_colname(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(":", " ")
        .replace("/", " ")
        .replace("\\", " ")
        .replace("[", " ")
        .replace("]", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace("{", " ")
        .replace("}", " ")
        .replace("-", " ")
        .replace("_", " ")
    )


def detect_column(df: pd.DataFrame, key: str) -> str:
    candidates = COLUMN_CANDIDATES[key]
    normalized = {normalize_colname(c): c for c in df.columns}

    # Exact normalized match
    for cand in candidates:
        nc = normalize_colname(cand)
        if nc in normalized:
            return normalized[nc]

    # Substring match
    for col in df.columns:
        ncol = normalize_colname(col)
        for cand in candidates:
            nc = normalize_colname(cand)
            if nc in ncol or ncol in nc:
                return col

    raise ValueError(
        f"Could not detect column for '{key}'. Available columns are:\n"
        + "\n".join([f"- {c}" for c in df.columns])
    )


def load_canonical_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    outdoor_col = detect_column(df, "outdoor_temperature")
    indoor_col = detect_column(df, "indoor_temperature")
    occupancy_col = detect_column(df, "occupancy")

    try:
        hour_col = detect_column(df, "hour")
    except Exception:
        hour_col = None

    try:
        month_col = detect_column(df, "month")
    except Exception:
        month_col = None

    out = pd.DataFrame()
    out["outdoor_temperature"] = pd.to_numeric(df[outdoor_col], errors="coerce")
    out["indoor_temperature"] = pd.to_numeric(df[indoor_col], errors="coerce")

    occ_raw = pd.to_numeric(df[occupancy_col], errors="coerce").fillna(0)
    out["occupancy"] = (occ_raw > 0).astype(int)

    if hour_col is not None:
        out["hour"] = pd.to_numeric(df[hour_col], errors="coerce").fillna(0).astype(int) % 24
    else:
        out["hour"] = np.arange(len(out)) % 24

    if month_col is not None:
        month_raw = pd.to_numeric(df[month_col], errors="coerce").fillna(1).astype(int)
        out["month"] = month_raw.clip(1, 12)
    else:
        out["month"] = 1

    out = out.dropna().reset_index(drop=True)
    out["global_step"] = np.arange(len(out))

    return out


# ============================================================
# Selected-period exclusion
# ============================================================

def exclude_selected_periods(df: pd.DataFrame, selected_periods_path: Path | None) -> pd.DataFrame:
    """
    Exclude evaluation/calibration windows if a selected-periods file is available.

    Supported formats:
    - start_idx / end_idx
    - start_step / end_step
    - start / end
    - any pair of numeric columns containing start and end in their name

    If no usable format is detected, the function returns the original dataframe.
    """
    if selected_periods_path is None or not selected_periods_path.exists():
        return df.copy()

    periods = pd.read_csv(selected_periods_path)
    cols_norm = {normalize_colname(c): c for c in periods.columns}

    start_col = None
    end_col = None

    for c in periods.columns:
        nc = normalize_colname(c)
        if "start" in nc and start_col is None:
            start_col = c
        if "end" in nc and end_col is None:
            end_col = c

    if start_col is None or end_col is None:
        print("WARNING: selected periods file found, but start/end columns were not detected.")
        return df.copy()

    mask = np.ones(len(df), dtype=bool)

    for _, row in periods.iterrows():
        try:
            start = int(row[start_col])
            end = int(row[end_col])
        except Exception:
            continue

        if end < start:
            start, end = end, start

        mask &= ~((df["global_step"] >= start) & (df["global_step"] <= end))

    filtered = df.loc[mask].reset_index(drop=True)

    if len(filtered) < 100:
        print("WARNING: period exclusion removed too much data. Keeping original dataframe.")
        return df.copy()

    print(f"Excluded selected periods: {len(df) - len(filtered)} rows removed.")
    return filtered


# ============================================================
# Thermal environment and reward
# ============================================================

def passive_temperature(T_int: float, T_out: float, alpha: float = 0.005) -> float:
    return T_int + alpha * (T_out - T_int)


def cooling_strength(T_sp: float) -> float:
    return float(np.clip(2.0 - 0.4 * (T_sp - 24.0), 0.0, 2.0))


def step_temperature(
    T_int: float,
    T_out: float,
    T_sp: float,
    alpha: float = 0.005,
    deadband: float = 0.5,
):
    T_passive = passive_temperature(T_int, T_out, alpha)

    if T_passive > T_sp + deadband:
        C_t = min(T_passive - T_sp, cooling_strength(T_sp))
    else:
        C_t = 0.0

    T_next = T_passive - C_t
    return float(T_next), float(T_passive), float(C_t)


def valid_actions(occupied: bool):
    return [24, 25, 26, 27] if occupied else [26, 27, 28, 29, 30]


def action_to_index(setpoint: int) -> int:
    return int(setpoint - 24)


def index_to_action(index: int) -> int:
    return int(index + 24)


def valid_indices(occupied: bool):
    return [action_to_index(a) for a in valid_actions(occupied)]


def comfort_violation(T_next: float, occupied: bool) -> float:
    if occupied:
        if T_next < 25.0:
            return 25.0 - T_next
        if T_next > 27.0:
            return T_next - 27.0
        return 0.0

    return max(0.0, T_next - 30.0)


def energy_proxy(T_int: float, T_out: float, T_sp: float) -> float:
    f_sp = float(np.clip((31.0 - T_sp) / 7.0, 0.0, 1.0))
    return f_sp * max(0.0, T_out - T_sp) + 0.5 * max(0.0, T_int - T_sp)


def reward_v3(
    T_next: float,
    T_int: float,
    T_out: float,
    T_sp: float,
    T_sp_prev: float,
    occupied: bool,
    comfort_weight: float = 4.0,
    energy_weight: float = 0.35,
    switching_weight: float = 0.02,
):
    v = comfort_violation(T_next, occupied)
    e = energy_proxy(T_int, T_out, T_sp)
    sw = abs(T_sp - T_sp_prev)

    comfort_component = -comfort_weight * v**2
    energy_component = -energy_weight * e
    switching_component = -switching_weight * sw

    total_reward = comfort_component + energy_component + switching_component

    return float(total_reward), {
        "comfort_component": float(comfort_component),
        "energy_component": float(energy_component),
        "switching_component": float(switching_component),
        "violation": float(v),
        "energy_proxy": float(e),
        "switching": float(sw),
    }


# ============================================================
# State representation
# ============================================================

def build_state(
    T_int: float,
    T_out: float,
    occupancy: int,
    hour: int,
    month: int,
    previous_setpoint: float,
):
    """
    8-dimensional V3 state:
    [T_int, T_out, Occ, sin(hour), cos(hour), sin(month), cos(month), T_sp_prev]
    with simple scaling for temperature and setpoint values.
    """
    hour_angle = 2.0 * math.pi * (hour % 24) / 24.0
    month_angle = 2.0 * math.pi * ((month - 1) % 12) / 12.0

    return np.array(
        [
            T_int / 40.0,
            T_out / 45.0,
            float(occupancy),
            math.sin(hour_angle),
            math.cos(hour_angle),
            math.sin(month_angle),
            math.cos(month_angle),
            previous_setpoint / 35.0,
        ],
        dtype=np.float32,
    )


# ============================================================
# DQN
# ============================================================

class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 8, n_actions: int = 7, hidden_dim: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 20000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action_idx, reward, next_state, done):
        self.buffer.append((state, action_idx, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


def select_action(q_net, state, valid_action_indices, epsilon, device):
    if random.random() < epsilon:
        return random.choice(valid_action_indices)

    with torch.no_grad():
        state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        q_values = q_net(state_t).squeeze(0).cpu().numpy()

    masked_q = q_values.copy()
    invalid = [i for i in range(7) if i not in valid_action_indices]
    masked_q[invalid] = -1e9

    return int(np.argmax(masked_q))


def optimize_model(q_net, target_net, optimizer, replay, batch_size, gamma, device):
    if len(replay) < batch_size:
        return None

    states, actions, rewards, next_states, dones = replay.sample(batch_size)

    states = states.to(device)
    actions = actions.to(device)
    rewards = rewards.to(device)
    next_states = next_states.to(device)
    dones = dones.to(device)

    q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_values = target_net(next_states).max(1)[0]
        targets = rewards + gamma * next_q_values * (1.0 - dones)

    loss_fn = nn.SmoothL1Loss()
    loss = loss_fn(q_values, targets)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
    optimizer.step()

    return float(loss.item())


# ============================================================
# Training loop
# ============================================================

def train_one_seed(
    df_train: pd.DataFrame,
    seed: int,
    episodes: int,
    episode_length: int,
    gamma: float,
    lr: float,
    batch_size: int,
    replay_capacity: int,
    epsilon_start: float,
    epsilon_final: float,
    epsilon_decay: float,
    target_update: int,
    alpha: float,
    deadband: float,
    device,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    q_net = QNetwork().to(device)
    target_net = QNetwork().to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=replay_capacity)

    epsilon = epsilon_start

    logs = []

    max_start = max(0, len(df_train) - episode_length - 1)

    for ep in range(1, episodes + 1):
        if max_start <= 0:
            start_idx = 0
        else:
            start_idx = random.randint(0, max_start)

        row0 = df_train.iloc[start_idx]

        T_int = float(row0["indoor_temperature"])
        T_sp_prev = 26.0

        total_reward = 0.0
        comfort_sum = 0.0
        energy_sum = 0.0
        switching_sum = 0.0
        losses = []

        for t in range(episode_length):
            idx = min(start_idx + t, len(df_train) - 1)
            row = df_train.iloc[idx]

            T_out = float(row["outdoor_temperature"])
            occupancy = int(row["occupancy"])
            hour = int(row["hour"])
            month = int(row["month"])

            occupied_bool = bool(occupancy)

            state = build_state(
                T_int=T_int,
                T_out=T_out,
                occupancy=occupancy,
                hour=hour,
                month=month,
                previous_setpoint=T_sp_prev,
            )

            v_idx = valid_indices(occupied_bool)
            action_idx = select_action(q_net, state, v_idx, epsilon, device)
            T_sp = index_to_action(action_idx)

            T_next, T_passive, C_t = step_temperature(
                T_int=T_int,
                T_out=T_out,
                T_sp=T_sp,
                alpha=alpha,
                deadband=deadband,
            )

            reward, comps = reward_v3(
                T_next=T_next,
                T_int=T_int,
                T_out=T_out,
                T_sp=T_sp,
                T_sp_prev=T_sp_prev,
                occupied=occupied_bool,
            )

            next_hour = (hour + 1) % 24
            next_month = month

            next_state = build_state(
                T_int=T_next,
                T_out=T_out,
                occupancy=occupancy,
                hour=next_hour,
                month=next_month,
                previous_setpoint=T_sp,
            )

            done = float(t == episode_length - 1)

            replay.push(state, action_idx, reward, next_state, done)

            loss = optimize_model(
                q_net=q_net,
                target_net=target_net,
                optimizer=optimizer,
                replay=replay,
                batch_size=batch_size,
                gamma=gamma,
                device=device,
            )

            if loss is not None:
                losses.append(loss)

            total_reward += reward
            comfort_sum += comps["comfort_component"]
            energy_sum += comps["energy_component"]
            switching_sum += comps["switching_component"]

            T_int = T_next
            T_sp_prev = T_sp

        epsilon = max(epsilon_final, epsilon * epsilon_decay)

        if ep % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        logs.append(
            {
                "seed": seed,
                "episode": ep,
                "total_reward": total_reward,
                "mean_reward": total_reward / episode_length,
                "comfort_component": comfort_sum,
                "energy_component": energy_sum,
                "switching_component": switching_sum,
                "epsilon": epsilon,
                "loss": np.mean(losses) if losses else np.nan,
            }
        )

        if ep % 100 == 0 or ep == 1:
            print(
                f"Seed {seed} | episode {ep}/{episodes} | "
                f"mean reward={total_reward/episode_length:.3f} | epsilon={epsilon:.3f}"
            )

    model_path = RESULTS_DIR / f"dqn_v3_seed_{seed}.pt"
    torch.save(q_net.state_dict(), model_path)

    return pd.DataFrame(logs), model_path


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--data", type=str, default=str(DATA_DIR / "00_canonical_energyplus_hourly.csv"))
    parser.add_argument("--selected-periods", type=str, default=str(DATA_DIR / "01_selected_periods.csv"))

    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--episode-length", type=int, default=72)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])

    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-capacity", type=int, default=20000)

    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-final", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.992)

    parser.add_argument("--target-update", type=int, default=20)

    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--deadband", type=float, default=0.5)

    args = parser.parse_args()

    data_path = Path(args.data)
    selected_path = Path(args.selected_periods)

    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    print("Loading data:", data_path)
    df = load_canonical_data(data_path)

    print("Rows loaded:", len(df))
    print("Columns used:", list(df.columns))

    df_train = exclude_selected_periods(df, selected_path)

    print("Training rows:", len(df_train))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    all_logs = []
    model_paths = []

    for seed in args.seeds:
        logs, model_path = train_one_seed(
            df_train=df_train,
            seed=seed,
            episodes=args.episodes,
            episode_length=args.episode_length,
            gamma=args.gamma,
            lr=args.lr,
            batch_size=args.batch_size,
            replay_capacity=args.replay_capacity,
            epsilon_start=args.epsilon_start,
            epsilon_final=args.epsilon_final,
            epsilon_decay=args.epsilon_decay,
            target_update=args.target_update,
            alpha=args.alpha,
            deadband=args.deadband,
            device=device,
        )

        all_logs.append(logs)
        model_paths.append(str(model_path))

    logs_df = pd.concat(all_logs, ignore_index=True)

    logs_path = RESULTS_DIR / "dqn_v3_training_logs.csv"
    logs_df.to_csv(logs_path, index=False)

    summary = (
        logs_df.groupby("seed")
        .tail(100)
        .groupby("seed")
        .agg(
            final_100_mean_reward=("mean_reward", "mean"),
            final_100_std_reward=("mean_reward", "std"),
            final_epsilon=("epsilon", "last"),
        )
        .reset_index()
    )

    summary_path = RESULTS_DIR / "dqn_v3_seed_summary.csv"
    summary.to_csv(summary_path, index=False)

    metadata = {
        "data_file": str(data_path),
        "selected_periods_file": str(selected_path) if selected_path.exists() else None,
        "episodes": args.episodes,
        "episode_length": args.episode_length,
        "seeds": args.seeds,
        "gamma": args.gamma,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "replay_capacity": args.replay_capacity,
        "epsilon_start": args.epsilon_start,
        "epsilon_final": args.epsilon_final,
        "epsilon_decay": args.epsilon_decay,
        "target_update": args.target_update,
        "alpha": args.alpha,
        "deadband": args.deadband,
        "model_paths": model_paths,
        "reward_note": "Energy term is a designed proxy, not physical HVAC electricity.",
    }

    metadata_path = RESULTS_DIR / "dqn_v3_training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nTraining complete.")
    print("Logs:", logs_path)
    print("Summary:", summary_path)
    print("Metadata:", metadata_path)
    print("Models:")
    for p in model_paths:
        print(" -", p)


if __name__ == "__main__":
    main()
