import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import T5Config, T5ForConditionalGeneration

from src.paperbrief.train import restore, save


class Resume(unittest.TestCase):
    def test_small_t5(self):
        torch.set_num_threads(1)

        def new():
            torch.manual_seed(42)
            base = T5ForConditionalGeneration(
                T5Config(
                    vocab_size=32,
                    d_model=16,
                    d_ff=32,
                    num_layers=1,
                    num_heads=2,
                    d_kv=8,
                    decoder_start_token_id=0,
                )
            )
            model = get_peft_model(
                base,
                LoraConfig(task_type="SEQ_2_SEQ_LM", r=2, target_modules=["q", "v"]),
            )
            opt = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=0.001
            )
            scheduler = torch.optim.lr_scheduler.LinearLR(opt, total_iters=3)
            return model, opt, scheduler

        def update(m, o, s):
            o.zero_grad(set_to_none=True)
            loss = m(
                input_ids=torch.tensor([[2, 3, 1]]), labels=torch.tensor([[4, 5, 1]])
            ).loss
            loss.backward()
            o.step()
            s.step()
            return loss.item()

        with TemporaryDirectory() as d:
            run = Path(d)
            model, opt, lr = new()
            update(model, opt, lr)
            save(
                run,
                {
                    "key": "tiny",
                    "step": 1,
                    "weights": get_peft_model_state_dict(model),
                    "optimizer": opt.state_dict(),
                    "scheduler": lr.state_dict(),
                    "cpu": torch.get_rng_state(),
                },
            )
            expected = update(model, opt, lr)
            state = restore(run, "tiny")
            m, o, s = new()
            set_peft_model_state_dict(m, state["weights"])
            o.load_state_dict(state["optimizer"])
            s.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["cpu"])
            self.assertEqual(expected, update(m, o, s))
            for k, w in get_peft_model_state_dict(model).items():
                torch.testing.assert_close(
                    w, get_peft_model_state_dict(m)[k], rtol=0, atol=0
                )
