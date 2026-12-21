from enum import IntEnum
import numpy as np
import torch
import keras
import tensorflow as tf


class Action(IntEnum):
    LEFT = 0
    STAY = 1
    RIGHT = 2


def compute_q_new_torch(
    q_table: torch.Tensor,
    state: int,
    action: Action,
    reward: float,
    next_state: int,
    done: bool,
    alpha: float = 0.1,
    gamma: float = 0.99,
) -> float:
    q_current = q_table[state, int(action)]
    max_next_q = (
        torch.tensor(0.0, dtype=q_table.dtype)
        if done
        else torch.max(q_table[next_state])
    )
    td_target = reward + gamma * max_next_q
    q_new = q_current + alpha * (td_target - q_current)
    return float(q_new.item())


def compute_q_new_keras(
    q_table: tf.Variable,
    state: int,
    action: Action,
    reward: float,
    next_state: int,
    done: bool,
    alpha: float = 0.1,
    gamma: float = 0.99,
) -> float:
    q_current = q_table[state, int(action)]
    max_next_q = (
        tf.constant(0.0, dtype=q_table.dtype)
        if done
        else tf.reduce_max(q_table[next_state])
    )
    td_target = tf.cast(reward, q_table.dtype) + gamma * max_next_q
    q_new = q_current + alpha * (td_target - q_current)
    return float(q_new.numpy())


def run_showcase() -> list[str]:
    alpha = 0.1
    gamma = 0.99
    num_states = 4

    transitions = [
        (0, Action.RIGHT, 1.0, 1, False),
        (1, Action.RIGHT, 2.0, 2, False),
        (2, Action.STAY, -0.5, 2, False),
        (2, Action.RIGHT, 10.0, 3, True),
    ]

    lines = []
    lines.append("=== Environment & Backend Check ===")
    lines.append(f"Actions: {[f'{a.name}={a.value}' for a in Action]}")
    lines.append(f"PyTorch version: {torch.__version__}")
    lines.append(f"TensorFlow version: {tf.__version__} | Keras backend: {keras.backend.backend()}")
    lines.append(f"Hyperparameters: alpha={alpha}, gamma={gamma}")
    lines.append("")

    # --- 1. PyTorch Q-Table Showcase ---
    q_torch = torch.zeros((num_states, len(Action)), dtype=torch.float32)
    q_torch[1, Action.LEFT] = 0.4
    q_torch[1, Action.STAY] = 0.8
    q_torch[1, Action.RIGHT] = 1.2
    q_torch[2, Action.RIGHT] = 3.5

    lines.append("=== PyTorch q_new Updates ===")
    for step, (s, a, r, s_next, done) in enumerate(transitions, start=1):
        old_val = float(q_torch[s, int(a)].item())
        q_new = compute_q_new_torch(q_torch, s, a, r, s_next, done, alpha, gamma)
        q_torch[s, int(a)] = q_new
        lines.append(
            f"Step {step} | s={s}, a={a.name}({a.value}), r={r:+.1f}, "
            f"s'={s_next}, done={str(done):5s} | Q_old={old_val:.4f} -> Q_new={q_new:.4f}"
        )

    lines.append("\nFinal PyTorch Q-Table:")
    lines.append(str(np.round(q_torch.numpy(), 4)))
    lines.append("")

    # --- 2. TensorFlow / Keras Q-Table Showcase ---
    q_tf = tf.Variable(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [0.4, 0.8, 1.2],
                [0.0, 0.0, 3.5],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
    )

    lines.append("=== TensorFlow / Keras q_new Updates ===")
    for step, (s, a, r, s_next, done) in enumerate(transitions, start=1):
        old_val = float(q_tf[s, int(a)].numpy())
        q_new = compute_q_new_keras(q_tf, s, a, r, s_next, done, alpha, gamma)
        q_tf[s, int(a)].assign(q_new)
        lines.append(
            f"Step {step} | s={s}, a={a.name}({a.value}), r={r:+.1f}, "
            f"s'={s_next}, done={str(done):5s} | Q_old={old_val:.4f} -> Q_new={q_new:.4f}"
        )

    lines.append("\nFinal TensorFlow/Keras Q-Table:")
    lines.append(str(np.round(q_tf.numpy(), 4)))

    output = "\n".join(lines)
    print(output)
    return lines


if __name__ == "__main__":
    run_showcase()
