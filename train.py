"""Train an Elman-style recurrent network to predict cyclic sequences."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SequenceRNN(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.recurrent = nn.RNN(3, hidden, nonlinearity="tanh", batch_first=True)
        self.classifier = nn.Linear(hidden, 3)

    def forward(self, tokens, return_hidden=False):
        vectors = nn.functional.one_hot(tokens, num_classes=3).float()
        hidden, _ = self.recurrent(vectors)
        logits = self.classifier(hidden)
        return (logits, hidden) if return_hidden else logits


def dataset(count, seed, length=9):
    generator = torch.Generator().manual_seed(seed)
    phase = torch.randint(0, 3, (count, 1), generator=generator)
    direction = 2 * torch.randint(0, 2, (count, 1), generator=generator) - 1
    sequence = (phase + direction * torch.arange(length).unsqueeze(0)) % 3
    return TensorDataset(sequence[:, :-1], sequence[:, 1:])


def next_step_accuracy(logits, targets):
    """Score only predictions made after observing at least two symbols."""
    predictions = logits[:, 1:].argmax(-1)
    return (predictions == targets[:, 1:]).float().mean().item()


def representative_examples(data):
    """Choose one observed sequence per start and direction, paired by start."""
    patterns = {}
    for tokens, targets in data:
        start, second = tokens[:2].tolist()
        # Modulo 3, +1 sorts before -1 (equivalent to +2).
        key = (start, (second - start) % 3)
        patterns.setdefault(key, (tokens, targets))
    return [patterns[key] for key in sorted(patterns)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = SequenceRNN()
    train, test = dataset(900, 1, length=9), dataset(180, 2, length=13)
    loader = DataLoader(
        train, batch_size=48, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for tokens, targets in loader:
            optimizer.zero_grad()
            logits = model(tokens)
            # The first symbol alone does not identify the sequence direction.
            loss = criterion(logits[:, 1:].reshape(-1, 3), targets[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(tokens)
        losses.append(round(total / len(train), 6))
        print(f"Epoch {epoch + 1}: loss={losses[-1]:.4f}", flush=True)
    model.eval()
    with torch.no_grad():
        logits = model(test.tensors[0])
        accuracy = next_step_accuracy(logits, test.tensors[1])
        examples = []
        for tokens, targets in representative_examples(test):
            output, hidden = model(tokens.unsqueeze(0), return_hidden=True)
            examples.append(
                {
                    "tokens": tokens.tolist(),
                    "target": targets.tolist(),
                    "prediction": output[0].argmax(-1).tolist(),
                    "hidden": hidden[0].tolist(),
                    "probabilities": output[0].softmax(-1).tolist(),
                }
            )
    results = {
        "model": "Elman RNN",
        "dataset": "synthetic cyclic sequences",
        "seed": 42,
        "train_samples": len(train),
        "test_samples": len(test),
        "train_steps": train.tensors[0].size(1),
        "test_steps": test.tensors[0].size(1),
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": losses,
        "accuracy": accuracy,
        "examples": examples,
    }
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy after first step: {accuracy:.2%}")


if __name__ == "__main__":
    main()
