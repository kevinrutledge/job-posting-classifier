import pytest

pytest.importorskip("mlx_lm")

from finetune.train import ACCUMULATE, BATCH, iterations, settings


def test_an_epoch_is_the_full_batches_mlx_lm_makes_and_the_run_trains_the_answer_alone(tmp_path):
    assert iterations(BATCH * 10 + 1, 2) == 20
    run = settings("model", tmp_path / "data", tmp_path / "adapters", 5)
    assert (run.mask_prompt, run.train, run.iters, run.batch_size * run.grad_accumulation_steps) == (
        True, True, 5, BATCH * ACCUMULATE)
    assert (run.val_batches, run.resume_adapter_file) == (-1, None)


def test_a_resumed_run_loads_the_saved_adapters(tmp_path):
    run = settings("model", tmp_path / "data", tmp_path / "adapters", 5, tmp_path / "0001400_adapters.safetensors")
    assert run.resume_adapter_file == str(tmp_path / "0001400_adapters.safetensors")
