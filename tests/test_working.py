"""Common working-state selection, construction, and owned revision history."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from cliste.core.tensors import content_digest
from cliste.core.working import WorkingState, Workspace, validate_history, working_state


def retained(row):
    vector = torch.zeros(8, dtype=torch.complex64)
    vector[row] = 1
    return WorkingState(vector, vector.clone(), torch.ones_like(vector), row)


def snapshot(state):
    return dict(
        content=state.content.clone(),
        context=state.context.clone(),
        origin=state.origin.clone(),
        episode=state.episode,
        provenance=deepcopy(state.provenance),
    )


def restore(state):
    return WorkingState(**deepcopy(state))


def construct(state, shift):
    return replace(
        state,
        content=state.content.roll(shift),
        provenance={"shift": shift},
    )


def test_selection_hold_and_released_observation():
    workspace = Workspace[torch.Tensor]()
    with pytest.raises(ValueError, match="cannot hold"):
        workspace.hold()
    first, second = retained(1), retained(2)
    workspace.observe(first)
    workspace.hold()
    workspace.observe(second)
    assert workspace.current is first and workspace.held
    workspace.select(second)
    assert workspace.current is second and workspace.held
    with pytest.raises(ValueError, match="invalid working hold"):
        workspace.select(None)
    assert workspace.current is second and workspace.held
    workspace.release()
    assert workspace.current is second
    workspace.observe(first)
    assert workspace.current is first and not workspace.held
    workspace.restore(None, False)
    assert workspace.current is None


def test_edit_journal_copies_before_chain_validates_and_undoes():
    workspace = Workspace[torch.Tensor]()
    initial = retained(0)
    workspace.select(initial)
    first = construct(initial, 1)
    workspace.commit(first, snapshot, history_limit=2, max_history_bytes=4096)
    original_first = workspace.current
    second = construct(workspace.require(), 2)
    workspace.commit(second, snapshot, history_limit=2, max_history_bytes=4096)
    current = workspace.require()
    assert workspace.held and len(current.history) == 2
    exported = working_state(current, snapshot)
    raw = {key: value for key, value in exported.items() if key != "history"}

    def transition(before, after):
        if not torch.equal(before.content.roll(after.provenance["shift"]), after.content):
            raise ValueError("invalid operation")

    restored = validate_history(restore(raw), exported["history"], snapshot, restore, transition)
    assert content_digest(working_state(restored, snapshot)) == content_digest(exported)
    exported["history"][0]["before"]["content"].zero_()
    with pytest.raises(ValueError, match="invalid operation"):
        validate_history(restore(raw), exported["history"], snapshot, restore, transition)
    assert torch.equal(restored.history[0]["before"]["content"], initial.content)

    for updated in (construct(current, 1), replace(current, episode=1)):
        with pytest.raises(ValueError, match="history limit|temporal anchor"):
            workspace.commit(updated, snapshot, history_limit=2, max_history_bytes=4096)
        assert workspace.current is current
    workspace.undo(restore)
    assert content_digest(working_state(workspace.current, snapshot)) == content_digest(
        working_state(original_first, snapshot)
    )
    workspace.undo(restore)
    assert workspace.held
    assert content_digest(working_state(workspace.current, snapshot)) == content_digest(
        working_state(initial, snapshot)
    )
    with pytest.raises(ValueError, match="no recorded"):
        workspace.undo(restore)


def test_failed_commit_and_undo_leave_current_and_hold_unchanged():
    workspace = Workspace[torch.Tensor]()
    first = retained(0)
    workspace.select(first)
    updated = construct(first, 1)
    with pytest.raises(ValueError, match="byte cap"):
        workspace.commit(updated, snapshot, history_limit=1, max_history_bytes=1)
    with pytest.raises(ValueError, match="temporal anchor"):
        workspace.commit(
            replace(updated, episode=1), snapshot, history_limit=1, max_history_bytes=4096
        )
    assert workspace.current is first and not workspace.held
    workspace.commit(updated, snapshot, history_limit=1, max_history_bytes=4096)
    current = workspace.current

    def fail(state):
        raise ValueError("unreadable before-state")

    with pytest.raises(ValueError, match="unreadable"):
        workspace.undo(fail)
    assert workspace.current is current and workspace.held
