"""Train an opt-in reasoning branch without modifying any existing model tensor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from medha_local_llm import train
from medha_local_llm.conversation_pointer import ConversationPointer
from medha_local_llm.model import load_checkpoint
from medha_local_llm.nivo_transfer import digest
from medha_local_llm.operation import read
from medha_local_llm.phase1 import DEPTH, LIMIT, MIN_PROBABILITY, PhasePointer, Reasoner
from medha_local_llm.phase1_data import Samples, conditions, fingerprint, primitives, reader_data
from medha_local_llm.train_recovery import fit as fit_reader


def batch(samples: Samples) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = zip(*samples, strict=True)
    return torch.tensor(x), torch.tensor(y)


@torch.no_grad()
def measure(net: Reasoner, groups: list[Samples]) -> dict:
    loss = 0.0
    correct = accepted = wrong = count = 0
    low = 1.0
    for samples in groups:
        for j in range(0, len(samples), 64):
            x, y = batch(samples[j : j + 64])
            scores = net(x)
            loss += float(F.cross_entropy(scores, y, reduction="sum"))
            prob, pred = scores.softmax(-1).max(1)
            low = min(low, float(prob.min()))
            correct += int((pred == y).sum())
            accepted += int((prob >= MIN_PROBABILITY).sum())
            wrong += int(((pred != y) & (prob >= MIN_PROBABILITY)).sum())
            count += len(y)
    return dict(
        total=count,
        correct=correct,
        accepted=accepted,
        accepted_errors=wrong,
        minimum_probability=low,
        loss=loss / count,
    )


def fit(net: Reasoner, steps: int, rate: float) -> dict:
    if steps < 4 or not 0 < rate < 1:
        raise ValueError("Use at least four updates and a learning rate between zero and one.")
    digits = primitives()
    groups = [conditions(i, "train") for i in range(1, LIMIT + 1)]
    validation = [conditions(i, "validation") for i in range(3, LIMIT + 1)]
    valid = {tuple(row) for g in validation for row, _ in g}
    if any(tuple(row) in valid for g in groups for row, _ in g):
        raise ValueError("Leaked validation input.")
    x, y = batch(digits)
    data = [batch(g) for g in groups]
    # Freeze dropout. Autograd remains enabled on all eight copied blocks.
    net.eval().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.1)
    before = measure(net, validation)
    history = []
    best = None
    for step in range(1, steps + 1):
        # Increase the maximum number of premises. Revisit earlier tasks
        # every stage and include digit multiplication on every update.
        stage = min(LIMIT, 1 + ((step - 1) * 6) // steps)
        width = stage if step % 3 else int(torch.randint(1, stage + 1, ()))
        a, b = data[width - 1]
        idx = torch.randint(len(a), (48,))
        keep = torch.randint(len(x), (48,))
        loss = F.cross_entropy(net(a[idx]), b[idx]) + F.cross_entropy(net(x[keep]), y[keep])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 50 == 0 or step == steps:
            metrics = measure(net, validation)
            table = measure(net, [digits])
            history.append(dict(step=step, validation=metrics, digits=table))
            print(
                step,
                metrics["correct"],
                metrics["total"],
                round(metrics["loss"], 5),
                table["correct"],
                round(table["minimum_probability"], 4),
                file=sys.stderr,
                flush=True,
            )
            # Reject steps that sacrifice the primitives used for composition.
            if (
                table["correct"] == len(digits)
                and table["minimum_probability"] >= MIN_PROBABILITY
                and metrics["loss"] < before["loss"]
            ):
                rank = (metrics["accepted"] - metrics["accepted_errors"], -metrics["loss"])
                if best is None or rank > best[0]:
                    best = (rank, step, {k: v.clone() for k, v in net.state_dict().items()})
    if best is None:
        raise RuntimeError("No update passed digit and validation checks. Parent retained.")
    net.load_state_dict(best[2])
    return dict(
        steps=steps,
        rate=rate,
        selected_step=best[1],
        history=history,
        before=before,
        training=[len(g) for g in groups],
        train_sha256=fingerprint(groups),
        validation_sha256=fingerprint(validation),
        digit_sha256=fingerprint(digits),
        parameter_count=sum(p.numel() for p in net.parameters()),
    )


def tune(source: Path, out: Path, steps: int = 650, rate: float = 0.0015) -> dict:
    if out.exists() or out.is_symlink() or source.resolve() == out.resolve():
        raise FileExistsError(out)
    parent = digest(source)
    net, tok = load_checkpoint(source, "cpu")
    if type(net.word_pointer) is not ConversationPointer or net.retained is None or len(net.blocks) != 100:
        raise ValueError("Use the retained 100-layer v6 parent.")
    net.eval().requires_grad_(False)
    prior = {k: v.clone() for k, v in net.state_dict().items()}
    torch.manual_seed(1701)
    new = PhasePointer(tok, net.blocks)
    # Only the new branch lacks a v6 counterpart. Check strict inheritance below.
    new.load_state_dict(net.word_pointer.state_dict(), strict=False)
    net.word_pointer = new.requires_grad_(False)
    reasoner = new.reasoner
    initial = {k: v.clone() for k, v in reasoner.state_dict().items()}
    report = fit(reasoner, steps, rate)
    torch.manual_seed(1702)
    reader_rows = []
    for text, label in reader_data():
        parsed = read(text)
        if parsed is None:
            raise ValueError("Invalid operation training example")
        reader_rows.append((parsed[0], label))
    report["reader"] = fit_reader(new.reader.requires_grad_(True), reader_rows, 240)
    report["reader"]["seed"] = 1702
    net.eval()
    state = net.state_dict()
    if any(not torch.equal(v, state[k]) for k, v in prior.items()) or digest(source) != parent:
        raise RuntimeError("Inherited weights changed.")
    changes = {
        k: float((v - initial[k]).norm()) for k, v in reasoner.state_dict().items() if not torch.equal(v, initial[k])
    }
    if any(
        not any(k.startswith(f"blocks.{i}.{part}.") for k in changes)
        for i in range(DEPTH)
        for part in ("attention", "feed_forward")
    ):
        raise RuntimeError("Incomplete attention or feed-forward update.")
    if any(not torch.isfinite(v).all() for v in state.values()):
        raise RuntimeError("Non-finite weights.")
    report.update(
        parent_sha256=parent,
        seed=1701,
        update_norms=changes,
        total_parameters=sum(p.numel() for p in net.parameters()),
        inherited_tensors=len(prior),
    )
    train._publish(out, net, tok, False, report)
    loaded, other = load_checkpoint(out, "cpu")
    if other.state() != tok.state() or any(not torch.equal(state[k], v) for k, v in loaded.state_dict().items()):
        raise RuntimeError("Reload verification failed.")
    return dict(training=report, sha256=digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=650)
    parser.add_argument("--rate", type=float, default=0.0015)
    options = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(tune(options.source, options.out, options.steps, options.rate), indent=2))
