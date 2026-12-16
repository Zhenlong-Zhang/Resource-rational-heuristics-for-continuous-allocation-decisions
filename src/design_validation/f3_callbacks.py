"""Public G trace, certificate and payoff adapters for ideal F3."""
from fractions import Fraction as F
from .strategy_cards import ask_each_g, ask_each_g_reference, common_cost_baselines, g_actor_reference, g_certificate


def adapters(root):
    task = root['task']
    budget = task['total_millihours'] - 3 * task['cost_millihours']
    if (task['alpha'] != .5 or task['loss_multiplier'] != 2 or task['allocation_denominator'] != 1000 or
            type(budget) is not int or budget <= 0):
        raise ValueError('Supported positive three-fee task required')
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
        certificate = g_certificate.certify([left, right], budget, task['loss_multiplier'], actor)
        if certificate != record['certificate']:
            raise ValueError('G certificate differs')
        expected = actor['chosen'] if certificate['status'] == 'CERTIFIED_UNIQUE' else None
        if expected is not None and not ask_each_g_reference._unique((left, right), budget, F(task['loss_multiplier']), expected):
            expected = None
        if record['index'] != expected:
            raise ValueError('G selection differs')
        return record
    def payoff(slot, latent, index):
        lo, hi = ask_each_g._utility(index, latent, budget)
        baseline, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        if scale <= 0:
            raise ValueError('Positive GPA scale required')
        return baseline + scale*lo, baseline + scale*hi
    def reference_payoff(slot, latent, index):
        lo, hi = ask_each_g_reference._utility(index, latent, budget)
        baseline, scale = F(task['gpa_baseline']), F(task['gpa_scale'])
        if scale <= 0:
            raise ValueError('Positive GPA scale required')
        return baseline + scale*lo, baseline + scale*hi
    return evaluate, check, payoff, reference_payoff
