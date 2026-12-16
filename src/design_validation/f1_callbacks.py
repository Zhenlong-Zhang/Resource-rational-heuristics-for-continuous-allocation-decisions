"""G adapters for an ideal successful one-question path."""
from fractions import Fraction as F
from src.design_validation.strategy_cards import (ask_each_g, ask_each_g_reference,
    common_cost_baselines, g_actor_reference, g_certificate)


def adapters(root):
    task = root['task']
    budget = task['total_millihours'] - task['cost_millihours']
    if (task['alpha'] != .5 or task['loss_multiplier'] != 2 or task['allocation_denominator'] != 1000 or
            type(budget) is not int or budget <= 0 or task['gpa_scale'] <= 0):
        raise ValueError('Supported positive one-fee task required')
    def evaluate(left, right):
        state = common_cost_baselines.evaluate_g({'id': root['id'], 'task': dict(task, total_millihours=budget),
                                                  'display': {'root': [left, right]}})
        actor, ledger, certificate = state['actor'], state['ledger'], state['certificate']
        g_actor_reference.verify([left, right], budget, task['loss_multiplier'], actor, ledger)
        index = actor['chosen'] if certificate['status'] == 'CERTIFIED_UNIQUE' else None
        if index is not None and not ask_each_g_reference._unique((left, right), budget, F(task['loss_multiplier']), index):
            index = None
        return {'index': index, 'actor': actor, 'ledger': ledger, 'certificate': certificate}
    def check(left, right, record):
        actor, ledger = record['actor'], record['ledger']
        g_actor_reference.verify([left, right], budget, task['loss_multiplier'], actor, ledger)
        cert = g_certificate.certify([left, right], budget, task['loss_multiplier'], actor)
        if cert != record['certificate']:
            raise ValueError('G certificate differs')
        index = actor['chosen'] if cert['status'] == 'CERTIFIED_UNIQUE' else None
        if index is not None and not ask_each_g_reference._unique((left, right), budget, F(task['loss_multiplier']), index):
            index = None
        if record['index'] != index:
            raise ValueError('G target differs')
        return record
    def payoff(slot, latent, index):
        lo, hi = ask_each_g._utility(index, latent, budget)
        base, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        return base + scale*lo, base + scale*hi
    def independent_payoff(slot, latent, index):
        lo, hi = ask_each_g_reference._utility(index, latent, budget)
        base, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        return base + scale*lo, base + scale*hi
    return evaluate, check, payoff, independent_payoff
