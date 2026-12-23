import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from benerag.baselines import selfrag, skr


def test_selfrag_preserves_transformers_safety_checks():
    check = Mock()
    modeling = SimpleNamespace(check_torch_load_is_safe=check)
    imports = SimpleNamespace(check_torch_load_is_safe=check)
    utils = SimpleNamespace(import_utils=imports)
    model, tokenizer = Mock(), Mock()
    tokenizer.from_pretrained.return_value.convert_tokens_to_ids.return_value = 7
    hf = SimpleNamespace(AutoModelForCausalLM=model, AutoTokenizer=tokenizer, modeling_utils=modeling, utils=utils)
    with patch.dict(
        sys.modules,
        {
            "transformers": hf,
            "transformers.modeling_utils": modeling,
            "transformers.utils": utils,
            "transformers.utils.import_utils": imports,
        },
    ):
        selfrag.SelfRAGEngine("cpu", "aligned")

    tokenizer.from_pretrained.assert_called_once_with(selfrag.MODEL_NAME, revision=selfrag.MODEL_REVISION)
    model.from_pretrained.assert_called_once()
    args, options = model.from_pretrained.call_args
    assert args == (selfrag.MODEL_NAME,)
    assert options["revision"] == selfrag.MODEL_REVISION
    assert options["use_safetensors"] is False
    assert options["weights_only"] is True
    assert "device_map" not in options
    model.from_pretrained.return_value.to.assert_called_once_with(torch.device("cpu"))
    assert imports.check_torch_load_is_safe is modeling.check_torch_load_is_safe is check


def test_skr_resume_with_restricted_loading(tmp_path):
    path = tmp_path / "epoch.pt"
    with torch.random.fork_rng(devices=[]):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters())
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        skr.save_checkpoint(path, model, optimizer, epoch=3, elapsed=1.5, cuda=False)
        rng = torch.get_rng_state()

        restored = torch.nn.Linear(2, 1)
        resumed = torch.optim.AdamW(restored.parameters())
        with patch.object(torch, "load", wraps=torch.load) as load:
            assert skr.load_checkpoint(path, restored, resumed, cuda=False) == (3, 1.5)
        load.assert_called_once_with(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
        torch.testing.assert_close(resumed.state_dict(), optimizer.state_dict())
        assert torch.equal(torch.get_rng_state(), rng)
