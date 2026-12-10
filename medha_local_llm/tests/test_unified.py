from pathlib import Path
import json
import sys
import tempfile
import unittest

import torch

if __name__ == "test_unified":
    # Unittest discovery also runs from inside the model directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha_local_llm.model import MedhaTransformer, ModelConfig, save_checkpoint
from medha_local_llm.tokenizer import ByteBPETokenizer
from medha_local_llm.unified import EXPERTS, ContextLimit, assemble, describe, load_unified


class UnifiedModelTests(unittest.TestCase):
    def test_loader_rejects_non_tensor_pickle_objects(self):
        import pickle
        from medha_local_llm.unified import _read

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "unsupported.pt"
            torch.save({"metadata": unittest.TestCase}, path)
            with self.assertRaises(pickle.UnpicklingError):
                _read(path)

    def test_full_design_counts_actual_parameters(self):
        design = describe()
        self.assertEqual(list(design["experts"].values()), [100_682_496, 1_006_751_232, 1_001_103_584_256])
        self.assertEqual(design["unique_parameters"], sum(design["experts"].values()) + 3075)
        self.assertEqual(design["bf16_weights_only_bytes"], 2 * design["unique_parameters"])

    def test_three_different_native_models_become_one_routed_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths, references = {}, {}
            examples = ["label a sample", "fit a slope", "assess experiment design"]
            for index, name in enumerate(EXPERTS):
                vocab = ByteBPETokenizer([] if index == 0 else [(97, 97 + index)])
                config = ModelConfig(vocab_size=vocab.vocab_size, block_size=48 + 24 * index, n_embed=16 + 8 * index,
                                     n_heads=2, n_kv_heads=1, n_layers=1, dropout=0.)
                net = MedhaTransformer(config).eval()
                paths[name] = root / (name + ".pt")
                save_checkpoint(paths[name], net, vocab)
                references[name] = net, vocab
            calibration = root / "development.jsonl"
            calibration.write_text("\n".join(json.dumps({"prompt": q, "expert": n}) for q, n in zip(examples, EXPERTS)),
                                   encoding="utf-8")
            out = root / "single.pt"
            with self.assertRaisesRegex(ValueError, "actual 100M"):
                assemble(paths, calibration, out)
            report = assemble(paths, calibration, out, prototype=True)
            self.assertEqual(report["calibration_winners"], dict.fromkeys(EXPERTS, 1))
            unpaired = root / "unpaired.pt"
            torch.save({"checkpoint_sha256": "0" * 64}, unpaired)
            with self.assertRaisesRegex(ValueError, "must match"):
                assemble(paths, calibration, root / "invalid.pt", prototype=True, planner_path=unpaired)
            for path in paths.values():
                path.unlink()
            model, vocabs, profile = load_unified(out)
            self.assertEqual(profile, "local-prototype")
            for q, name in zip(examples, EXPERTS):
                prompt = [{"role": "user", "content": q}]
                selected, logits = model(prompt, vocabs)
                self.assertEqual(selected, name)
                old, old_vocab = references[name]
                ids = torch.tensor([old_vocab.encode_chat(prompt, add_assistant_prompt=True)])
                torch.testing.assert_close(logits, old(ids)[0])
                self.assertIs(model.experts[name].lm_head.weight, model.experts[name].token_embedding.weight)
                self.assertEqual(model.reply(prompt, vocabs, 2)[0], name)
            # If the preferred short-context decoder would drop an exchange,
            # route to a decoder that can keep the user's previous turn.
            history = [{"role": "user", "content": "x" * 20}, {"role": "assistant", "content": "y" * 20},
                       {"role": "user", "content": examples[0]}]
            self.assertEqual(model.route(examples[0]), "small")
            name, prompt = model.prompt_for(history, vocabs, 2)
            self.assertNotEqual(name, "small")
            self.assertEqual(prompt[0].tolist(), vocabs[name].encode_chat(history, add_assistant_prompt=True))
            with self.assertRaises(ContextLimit):
                model.reply([{"role": "user", "content": "x" * 400}], vocabs)
            with self.assertRaisesRegex(ValueError, "new output"):
                assemble(paths, calibration, out)
            del model, logits  # Release the memory-mapped combined checkpoint on Windows.
