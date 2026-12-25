"""Synthetic acceptance/rejection cases; execute only on authorized Slurm."""
import copy
import unittest
from src.design_validation.timed_session import solve
from src.design_validation.timed_session_reference import verify


def fixture(actions, horizon=2, setup=0, overhead=0, bonus='0'):
    return {'tickSeconds':'1', 'sessionTicks':horizon, 'setupTicks':setup,
            'commonOverheadTicks':overhead, 'maxPolicies':100,
            'reward':{'scale':'1','baseline':'0','completionBonus':bonus,'unit':'synthetic points'},
            'contexts':[{'id':'A','actions':actions}], 'orderedSequence':['A'],
            'stationaryWeights':{'A':'1'}}


def action(name, *outcomes):
    return {'id':name,'outcomes':[{'probability':p,'durationTicks':t,'rawOutcome':v}
                                  for p,t,v in outcomes]}


class SessionAcceptance(unittest.TestCase):
    def checked(self, case):
        result = solve(case)
        verify(case, result)
        return result

    def test_deadline_setup_overhead_and_equality(self):
        data=fixture([action('x',('1',2,'4'))],horizon=4,setup=1,overhead=1)
        a=self.checked(data)
        self.assertEqual(a['orderedFinite']['expectedPoints'],'4')
        data['sessionTicks']=3
        self.assertEqual(self.checked(data)['orderedFinite']['expectedPoints'],'0')
        data['sessionTicks']=0
        b=self.checked(data)
        self.assertEqual(b['setupStatus'],'NOT_AVAILABLE_SETUP_INCOMPLETE')
        self.assertIsNone(b['orderedFinite']['firstActions'])
        self.assertIsNone(b['iidFinite']['firstActionsByContext'])
        data['sessionTicks']=1
        self.assertEqual(self.checked(data)['setupStatus'],'COMPLETE')

    def test_finite_and_long_run_can_disagree(self):
        a=self.checked(fixture([action('fast',('1',2,'1')),action('slow',('1',3,'10'))]))
        self.assertEqual(a['orderedFinite']['firstActions'],['fast'])
        self.assertEqual(a['iidLongRun']['bestContinuingPolicies'],[{'A':'slow'}])
        self.assertEqual(a['iidLongRun']['continuingRenewalPointsPerSecond'],'10/3')

    def test_completion_bonus_changes_rate(self):
        data=fixture([action('fast',('1',1,'1')),action('slow',('1',2,'3'))])
        self.assertEqual(self.checked(data)['iidLongRun']['bestContinuingPolicies'],[{'A':'slow'}])
        data['reward']['completionBonus']='2'
        self.assertEqual(self.checked(data)['iidLongRun']['bestContinuingPolicies'],[{'A':'fast'}])

    def test_joint_reward_time_and_rate_of_expectations(self):
        data=fixture([action('joint',('1/2',1,'2'),('1/2',3,'0'))],horizon=2)
        a=self.checked(data)
        self.assertEqual(a['iidFinite']['expectedPoints'],'3/2')
        self.assertEqual(a['iidLongRun']['continuingRenewalPointsPerSecond'],'1/2')

    def test_sequence_and_observed_iid_context(self):
        data=fixture([action('x',('1',1,'1'))],horizon=1)
        data['contexts'].append({'id':'B','actions':[action('x',('1',1,'5'))]})
        data['stationaryWeights']={'A':'1/2','B':'1/2'}
        data['orderedSequence']=['A','B']
        a=self.checked(data)
        self.assertEqual(a['orderedFinite']['expectedPoints'],'1')
        self.assertEqual(a['iidFinite']['expectedPoints'],'3')
        data['orderedSequence']=['B','A']
        self.assertEqual(self.checked(data)['orderedFinite']['expectedPoints'],'5')

    def test_observed_context_allows_distinct_actions(self):
        data=fixture([action('x',('1',1,'3')),action('y',('1',1,'0'))],horizon=1)
        data['contexts'].append({'id':'B','actions':[action('x',('1',1,'0')),action('y',('1',1,'3'))]})
        data['stationaryWeights']={'A':'1/2','B':'1/2'}
        result=self.checked(data)
        self.assertEqual(result['iidFinite']['expectedPoints'],'3')
        self.assertEqual(result['iidFinite']['firstActionsByContext'],{'A':['x'],'B':['y']})
        self.assertEqual(result['iidLongRun']['bestContinuingPolicies'],[{'A':'x','B':'y'}])
        # A prior commitment to x or y gives (3+0)/2 = 3/2, below 3.

    def test_manual_two_step_decision_tree(self):
        data=fixture([action('safe',('1',1,'1')),action('risky',('1/2',1,'4'),('1/2',2,'0'))],horizon=2)
        data['orderedSequence']=['A','A']
        result=self.checked(data)
        # At one tick risky gives 2 vs safe 1. At two ticks safe gives
        # 1+2=3, while risky gives 1/2*(4+2)+1/2*0=3.
        self.assertEqual(result['orderedFinite']['expectedPoints'],'3')
        self.assertEqual(result['orderedFinite']['firstActions'],['risky','safe'])
        self.assertEqual(result['iidFinite']['expectedPoints'],'3')

    def test_ties_negative_reward_and_stopping(self):
        data=fixture([action('x',('1',1,'-1')),action('y',('1',1,'-1'))],horizon=1)
        a=self.checked(data)
        self.assertEqual(a['orderedFinite']['firstActions'],['__stop__'])
        self.assertEqual(a['iidLongRun']['continuingRenewalPointsPerSecond'],'-1')
        self.assertEqual(a['iidLongRun']['optionalStopValuePerSecond'],'0')
        self.assertTrue(a['iidLongRun']['stoppingIsOptimal'])
        self.assertEqual(len(a['iidLongRun']['bestContinuingPolicies']),2)
        data['contexts'][0]['actions']=[action('x',('1',1,'0'))]
        a=self.checked(data)
        self.assertEqual(a['orderedFinite']['firstActions'],['__stop__','x'])
        self.assertTrue(a['iidLongRun']['stoppingIsOptimal'])

    def test_reject_invalid_probability_and_duration(self):
        data=fixture([action('x',('1',1,'2'))])
        cases=[]
        x=copy.deepcopy(data);x['contexts'][0]['actions'][0]['outcomes'][0]['probability']='1/2';cases.append(x)
        x=copy.deepcopy(data);x['contexts'][0]['actions'][0]['outcomes'][0]['probability']='-1';cases.append(x)
        x=copy.deepcopy(data);x['contexts'][0]['actions'][0]['outcomes'][0]['durationTicks']=0;cases.append(x)
        x=copy.deepcopy(data);x['contexts'][0]['actions'][0]['outcomes'][0]['durationTicks']=True;cases.append(x)
        x=copy.deepcopy(data);x['stationaryWeights']['A']='0';cases.append(x)
        x=copy.deepcopy(data);x['tickSeconds']='0';cases.append(x)
        x=copy.deepcopy(data);x['reward']['scale']='-1';cases.append(x)
        x=copy.deepcopy(data);x['contexts'][0]['actions'].append(copy.deepcopy(x['contexts'][0]['actions'][0]));cases.append(x)
        x=copy.deepcopy(data);x['contexts'][0]['actions'].append(action('y',('1',1,'2')));x['maxPolicies']=1;cases.append(x)
        for case in cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):solve(case)

    def test_reader_rejects_tampered_candidate(self):
        data=fixture([action('x',('1',1,'1'))]);result=solve(data)
        result['iidLongRun']['continuingRenewalPointsPerSecond']='2'
        with self.assertRaisesRegex(ValueError,'independent session mismatch'):verify(data,result)

class MeanRateAcceptance(unittest.TestCase):
    def test_signed_corners_strict_unknown_and_singleton(self):
        from src.design_validation.timed_interval_rate import bounds
        from src.design_validation.timed_interval_reference import verify
        item=lambda outcome,time:{'status':'COMPLETE_CONDITIONAL','meanRawOutcome':outcome,'meanDurationSeconds':time}
        data={'reward':{'scale':'1','baseline':'0','completionBonus':'0','unit':'points'},
              'commonOverheadSeconds':'0','procedures':['negative','positive'],
              'contexts':[{'id':'A','weight':'1','procedures':{
                  'negative':item(['-3','-1'],['1','2']),
                  'positive':item(['1','3'],['1','2'])}}]}
        result=bounds(data);verify(data,result)
        self.assertEqual(result['procedures']['negative']['pointsPerSecond'],['-3','-1/2'])
        self.assertEqual(result['procedures']['positive']['pointsPerSecond'],['1/2','3'])
        self.assertEqual(result['strictContinuingWinner'],'positive')
        self.assertEqual(result['finiteDeadline'],'UNKNOWN_JOINT_LAW_REQUIRED')
        data['contexts'][0]['procedures']['negative']['meanDurationSeconds']=['0','2']
        result=bounds(data);verify(data,result)
        self.assertEqual(result['procedures']['negative']['status'],'UNKNOWN_POSITIVE_DURATION_NOT_ESTABLISHED')
        self.assertIsNone(result['strictContinuingWinner'])
        data['procedures']=['positive']
        result=bounds(data);verify(data,result)
        self.assertEqual(result['winnerStatus'],'INSUFFICIENT_PROCEDURES')


    def test_missing_and_touching_bounds_do_not_win(self):
        from src.design_validation.timed_interval_rate import bounds
        from src.design_validation.timed_interval_reference import verify
        item=lambda lo,hi:{'status':'COMPLETE_CONDITIONAL','meanRawOutcome':[lo,hi], 'meanDurationSeconds':['1','1']}
        data={'reward':{'scale':'1','baseline':'0','completionBonus':'0','unit':'points'},
              'commonOverheadSeconds':'0','procedures':['a','b'],
              'contexts':[{'id':'A','weight':'1','procedures':{'a':item('1','2'),'b':item('2','3')}}]}
        result=bounds(data);verify(data,result)
        self.assertEqual(result['winnerStatus'],'UNKNOWN_OR_TIE')
        data['contexts'][0]['procedures']['b']={'status':'UNKNOWN_UNBOUNDED'}
        result=bounds(data);verify(data,result)
        self.assertEqual(result['procedures']['b']['status'],'UNKNOWN')
        self.assertEqual(result['winnerStatus'],'UNKNOWN_OR_TIE')
        data['contexts'][0]['procedures']['b']=None
        result=bounds(data);verify(data,result)
        self.assertEqual(result['procedures']['b']['status'],'UNKNOWN')


if __name__=='__main__':
    unittest.main()
