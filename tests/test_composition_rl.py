import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import composition_rl as cr
from losses import grpo_advantages


def test_quota_only_changes_groups_with_too_few_draws():
    p = torch.tensor([1., 0., .5, .05])
    torch.manual_seed(50)
    iid = cr.allocate(p, 8, 0)
    torch.manual_seed(50)
    forced = cr.allocate(p, 8, 2)
    assert torch.equal(forced.sum(1), iid.sum(1).clamp(2, 6))
    assert iid.sum(1)[:2].tolist() == [0, 8]  # A=0
    assert (iid != forced).sum() == (iid.sum(1) - forced.sum(1)).abs().sum()
    with pytest.raises(ValueError):
        cr.allocate(p, 8, 5)


def test_plan_is_between_strategy_and_execution_within_strategy():
    r = torch.tensor([[1., 0, 0, 0], [1., 1, 0, 0], [0., 0, 0, 0], [1., 1, 1, 0]])
    choices = torch.tensor([[0, 0, 1, 1]] * 3 + [[0, 0, 0, 0]])
    p = torch.tensor([.6, .6, .6, .6])
    joint, rest = cr.credits(r, choices, p, split=False, quota=False)
    assert torch.allclose(joint, grpo_advantages(r)) and torch.equal(joint, rest)
    plan, exe = cr.credits(r, choices, p, split=True, quota=False)
    assert torch.allclose(plan + exe, joint, atol=1e-6)
    assert torch.allclose(plan[0], torch.tensor([1., 1., -1., -1.]) / 3**.5, atol=1e-5)
    assert not exe[1:].flatten()[:8].any()
    assert not plan[3].any() and exe[3].abs().sum() > 0
    assert not plan[2].any() and not exe[2].any()


def test_forced_plan_importance_correction_and_rare_execution_budget():
    r = torch.tensor([[1., 1, 0, 0], [1., 1, 1, 0]])
    c = torch.tensor([[0, 0, 1, 1]] * 2)
    p = torch.tensor([.9, .999], requires_grad=True)
    a, b = cr.credits(r, c, p, split=True, quota=True)
    assert not a.requires_grad and not b.requires_grad
    assert torch.allclose(a[0], torch.tensor([.36, .36, -.36, -.36]), atol=2e-6)
    assert not b[0].any() and b[1, 2] > 1 and b[1, 3] < -1
    with pytest.raises(ValueError):
        cr.credits(r, torch.zeros_like(c), p, split=True, quota=True)


def test_block_loss_ignores_prompts_padding_and_other_plan_logits():
    targets = torch.tensor([[7, 2, 1, 0, 0], [4, 7, 3, 1, 0]])
    mask = torch.tensor([[0, 1, 1, 0, 0], [0, 0, 1, 1, 1]])
    logits = torch.zeros((2, 5, 8), requires_grad=True)
    a = torch.tensor([1., -1.])
    b = torch.tensor([0., 2.])
    cr.block_loss(logits, targets, mask, (2, 3), a, b).backward()
    g = logits.grad
    assert not g[mask == 0].any()
    assert g[0, 1, 2] < 0 and g[0, 1, 3] > 0 and g[0, 1].count_nonzero() == 2
    assert not g[0, 2:].any()
    assert g[1, 2, 3] > 0 and g[1, 2, 2] < 0
    assert g[1, 3, 1] < 0 and g[1, 4, 0] < 0


def test_cpu_train_eval_on_tiny_checkpoint(tmp_path):
    from config import LLMConfig
    from model import Whetstone
    from train_utils import save_final_weights
    import composition_tasks as tasks
    data = tmp_path / 'tasks'
    tasks.build(data, sft=6, rl=8, dev=4, dev_hard=4, test=4, ood=4)
    cfg = LLMConfig(vocab_size=32768, n_layers=1, n_heads=2, n_kv_heads=1, dim=32, max_seq_len=128)
    path = str(tmp_path / 'init.pth')
    save_final_weights(path, Whetstone(cfg), cfg)
    common = ['--device', 'cpu', '--dtype', 'float32', '--policy_path', path, '--max_new_tokens', '3',
              '--max_rows', '4', '--batch_size', '2', '--group_size', '4', '--draws', '2',
              '--data_path', str(data/'rl.jsonl'), '--val_data_path', str(data/'dev.jsonl')]
    out = tmp_path/'run'
    cr.main([*common, '--save_dir', str(out), '--method', 'split_explore', '--rl_steps', '1'])
    rows = [json.loads(x) for x in (out/'dev_1.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and (out/'policy_final.pth').exists()
    for r in rows:
        assert set(r['samples']) == {'A','B','free'}
        for key, group in r['samples'].items():
            assert len(group) == 2
            for x in group:
                assert 1 < x['tokens'] <= 3 and not x['success']
                if key != 'free':
                    assert x['choice'] == key
    assert json.loads((out/'train.jsonl').read_text())['updates'] == 0
    with pytest.raises(FileExistsError):
        cr.main([*common, '--save_dir', str(out), '--rl_steps', '1'])


def test_batch_alignment_and_padding():
    rows = [{"prompt":[8, 9]}, {"prompt":[4, 5, 6]}]
    completions = [([2, 7, 1], {}), ([3, 1], {}), ([3, 1], {}), ([2, 7, 1], {})]
    x,y,mask = cr.training_batch(rows, completions, 2, 0)
    assert x.tolist() == [[8,9,2,7,1],[8,9,3,1,0],[4,5,6,3,1],[4,5,6,2,7]]
    assert mask.tolist() == [[0,1,1,1,0],[0,1,1,0,0],[0,0,1,1,0],[0,0,1,1,1]]
    for i, (tokens, _) in enumerate(completions):
        assert y[i, mask[i].bool()].tolist() == tokens


def test_optimizer_microbatch_matches_full_with_signal():
    from config import LLMConfig
    from contextlib import nullcontext
    import copy
    from model import Whetstone
    torch.manual_seed(11)
    cfg = LLMConfig(vocab_size=10, n_layers=1, n_heads=2, n_kv_heads=1, dim=16, max_seq_len=32)
    model = Whetstone(cfg)
    replica = copy.deepcopy(model)
    rows = [{"prompt":[8,9]}, {"prompt":[4,5,6]}]
    completions = [([2,7,1], {}), ([3,1], {}), ([3,1], {}), ([2,7,1], {})]
    z = torch.tensor([[1.,-1.], [0.,0.]])
    args = SimpleNamespace(micro_batch_size=4, device="cpu", grad_clip=1., group_size=2)
    def run(net, micro):
        args.micro_batch_size = micro
        opt = torch.optim.SGD(net.parameters(), lr=.1)
        return cr.update(net, opt, None, nullcontext(), args, rows, completions, (2,3), 0, z, z)
    assert run(model, 4) == pytest.approx(run(replica, 1), rel=1e-5)
    for a, b in zip(model.parameters(), replica.parameters()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_streams_are_paired_between_methods_but_distinct_between_seed_step_and_split():
    streams = [cr.stream_seed(s, phase, step) for s in (1, 2, 3)
               for phase in ('train', 'dev', 'hard') for step in range(301)]
    assert len(set(streams)) == len(streams)
    assert streams[1] == cr.stream_seed(1, 'train', 1)
    assert all(0 <= n < 2**32 for n in streams)


def test_fixed_denominator_removes_length_weighting_at_plan_token():
    targets = torch.tensor([[2,1,0],[2,3,1]])
    mask = torch.tensor([[1,1,0],[1,1,1]])
    logits = torch.zeros((2,3,4), requires_grad=True)
    cr.block_loss(logits, targets, mask, (2,3), torch.ones(2), torch.zeros(2), denominator=3).backward()
    assert torch.equal(logits.grad[0,0], logits.grad[1,0])
