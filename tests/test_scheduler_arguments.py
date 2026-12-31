import unittest

import torch
from transformers import get_scheduler

from finetune.finetune import TrainingArguments


class SchedulerArgumentTest(unittest.TestCase):
    def final_rate(self, **kwargs):
        args = TrainingArguments(
            output_dir="unused",
            learning_rate=1e-5,
            use_cpu=True,
            report_to="none",
            **kwargs,
        )
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=args.learning_rate)
        scheduler = get_scheduler(
            args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=10,
            scheduler_specific_kwargs=args.lr_scheduler_kwargs,
        )
        for _ in range(10):
            optimizer.step()
            scheduler.step()
        return scheduler.get_last_lr()[0]

    def test_linear_default(self):
        self.assertEqual(self.final_rate(), 0.0)

    def test_cosine_floor(self):
        self.assertAlmostEqual(
            self.final_rate(lr_scheduler_type="cosine_with_min_lr", min_lr=1e-6),
            1e-6, places=12,
        )
        self.assertEqual(self.final_rate(lr_scheduler_type="cosine_with_min_lr"), 0.0)

    def test_scheduler_options_are_not_modified_in_place(self):
        options = {"num_cycles": 0.5}
        self.final_rate(
            lr_scheduler_type="cosine_with_min_lr",
            min_lr=1e-6,
            lr_scheduler_kwargs=options,
        )
        self.assertEqual(options, {"num_cycles": 0.5})

    def test_existing_scheduler_options(self):
        self.assertAlmostEqual(
            self.final_rate(
                lr_scheduler_type="cosine_with_min_lr",
                lr_scheduler_kwargs={"min_lr_rate": 0.3},
            ),
            3e-6, places=12,
        )
